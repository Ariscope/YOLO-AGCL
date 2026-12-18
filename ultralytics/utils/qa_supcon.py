"""Quality-Aware Supervised Contrastive Learning (QA-SupCon)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class QASupConLoss(nn.Module):
    """Quality-aware supervised contrastive loss with a cross-batch memory queue."""

    def __init__(
        self,
        temperature=0.07,
        base_temperature=0.07,
        use_xbm=True,
        memory_size=1280,
        feature_dim=128,
        use_hnm=True,
        hard_k=20,
        use_prototype=False,
        proto_weight=0.5,
        bg_label=80,
        pair_quality_weighting=True,
        queue_quality_filter=True,
        queue_max_per_class=16,
    ):
        super().__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature
        self.feature_dim = feature_dim
        self.use_xbm = use_xbm
        self.use_hnm = use_hnm
        self.use_prototype = use_prototype
        self.proto_weight = proto_weight
        self.bg_label = bg_label
        self.memory_size = memory_size
        self.hard_k = hard_k
        self.pair_quality_weighting = pair_quality_weighting
        self.queue_quality_filter = queue_quality_filter
        self.queue_max_per_class = queue_max_per_class

        if self.use_xbm:
            self.register_buffer("memory_queue", F.normalize(torch.randn(memory_size, feature_dim), p=2, dim=1))
            self.register_buffer("memory_labels", torch.full((memory_size,), -1, dtype=torch.long))
            self.register_buffer("memory_scores", torch.zeros(memory_size))
            self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys, labels, quality_scores=None):
        if keys.shape[0] == 0:
            return
        if quality_scores is None:
            quality_scores = self.memory_scores.new_ones(labels.shape)
        elif self.queue_quality_filter:
            keep = quality_scores >= quality_scores.mean()
            keys, labels, quality_scores = keys[keep], labels[keep], quality_scores[keep]
        if labels.numel() == 0:
            return

        if self.queue_max_per_class is not None:
            balanced = []
            for label in labels.unique():
                indices = (labels == label).nonzero(as_tuple=True)[0]
                if indices.numel() > self.queue_max_per_class:
                    order = torch.randperm(indices.numel(), device=indices.device)
                    indices = indices[order[:self.queue_max_per_class]]
                balanced.append(indices)
            keep = torch.cat(balanced)
            keys, labels, quality_scores = keys[keep], labels[keep], quality_scores[keep]

        batch_size = keys.shape[0]
        if batch_size > self.memory_size:
            keys = keys[-self.memory_size :]
            labels = labels[-self.memory_size :]
            quality_scores = quality_scores[-self.memory_size :]
            batch_size = self.memory_size

        ptr = int(self.queue_ptr)
        if ptr + batch_size > self.memory_size:
            overflow = ptr + batch_size - self.memory_size
            first = batch_size - overflow
            self.memory_queue[ptr:] = keys[:first]
            self.memory_labels[ptr:] = labels[:first]
            self.memory_scores[ptr:] = quality_scores[:first]
            self.memory_queue[:overflow] = keys[first:]
            self.memory_labels[:overflow] = labels[first:]
            self.memory_scores[:overflow] = quality_scores[first:]
        else:
            self.memory_queue[ptr : ptr + batch_size] = keys
            self.memory_labels[ptr : ptr + batch_size] = labels
            self.memory_scores[ptr : ptr + batch_size] = quality_scores
        self.queue_ptr[0] = (ptr + batch_size) % self.memory_size

    def forward(self, features, labels=None, mask=None, quality_scores=None, return_details=False):
        """Compute the QA-SupCon loss.

        Args:
            features: Tensor with shape [B, V, D] or [B, D].
            labels: Optional class labels with shape [B].
            mask: Optional contrastive mask.
            quality_scores: Optional sample quality scores with shape [B].
            return_details: Return total, InfoNCE and prototype losses separately.
        """
        device = features.device
        batch_size = features.shape[0]

        if labels is not None and mask is not None:
            raise ValueError("Only one of labels and mask may be provided")
        if labels is None and mask is None:
            mask = torch.eye(batch_size, dtype=torch.float32, device=device)
        elif labels is not None:
            labels = labels.contiguous().view(-1, 1)
            if labels.shape[0] != batch_size:
                raise ValueError("Number of labels does not match number of features")
            mask = torch.eq(labels, labels.T).float().to(device)
        else:
            mask = mask.float().to(device)

        contrast_feature = features[:, 0, :] if features.dim() == 3 else features

        use_queue = self.use_xbm and labels is not None
        all_features = contrast_feature
        all_labels = labels.view(-1) if labels is not None else None
        all_mask = mask
        past_scores = None
        if use_queue:
            valid = self.memory_labels >= 0
            all_features = torch.cat([contrast_feature, self.memory_queue[valid]], dim=0)
            all_labels = torch.cat([all_labels, self.memory_labels[valid]], dim=0)
            all_mask = labels.eq(all_labels.view(1, -1)).float()
            past_scores = self.memory_scores[valid]

        logits = torch.matmul(contrast_feature, all_features.T) / self.temperature
        logits = logits - logits.max(dim=1, keepdim=True).values.detach()

        logits_mask = torch.scatter(
            torch.ones_like(all_mask),
            1,
            torch.arange(batch_size, device=device).view(-1, 1),
            0,
        )
        all_mask = all_mask * logits_mask
        exp_logits = torch.exp(logits) * logits_mask

        if self.use_hnm:
            negative_logits = exp_logits * (logits_mask - all_mask)
            topk_neg_logits, _ = torch.topk(
                negative_logits, min(self.hard_k, negative_logits.shape[1]), dim=1
            )
            denominator = (exp_logits * all_mask).sum(1, keepdim=True) + topk_neg_logits.sum(1, keepdim=True)
        else:
            denominator = exp_logits.sum(1, keepdim=True)
        log_prob = logits - torch.log(denominator + 1e-9)

        scores = None
        if quality_scores is not None:
            scores = quality_scores.detach().reshape(-1).to(device=device, dtype=torch.float32)
        if scores is not None and self.pair_quality_weighting:
            pool_scores = torch.cat([scores, past_scores]) if past_scores is not None else scores
            positive_weights = all_mask * torch.sqrt(scores[:, None] * pool_scores[None, :])
        else:
            positive_weights = all_mask
        positive_weights = positive_weights / positive_weights.sum(1, keepdim=True).clamp_min(1e-6)
        mean_log_prob_pos = (positive_weights * log_prob).sum(1)
        if scores is not None and not self.pair_quality_weighting:
            mean_log_prob_pos = scores * mean_log_prob_pos
        info_loss = -(self.temperature / self.base_temperature) * mean_log_prob_pos.mean()

        proto_loss = torch.tensor(0.0, device=device)
        if self.use_prototype and labels is not None:
            valid_classes = 0
            current_labels = labels.view(-1)
            for class_id in torch.unique(labels):
                if class_id == self.bg_label:
                    continue
                global_features = all_features[all_labels == class_id]
                current_features = contrast_feature[current_labels == class_id]
                if global_features.dim() == 1 or global_features.shape[0] < 3:
                    continue
                if current_features.shape[0] == 0:
                    continue
                prototype = global_features.mean(dim=0, keepdim=True).detach()
                proto_loss = proto_loss + F.mse_loss(current_features, prototype.expand_as(current_features))
                valid_classes += 1
            if valid_classes > 0:
                proto_loss = proto_loss / valid_classes

        total_loss = info_loss + self.proto_weight * proto_loss

        if use_queue:
            self._dequeue_and_enqueue(contrast_feature.detach(), labels.flatten(), scores)

        if return_details:
            return total_loss, info_loss, self.proto_weight * proto_loss if self.use_prototype else torch.zeros((), device=device)
        return total_loss

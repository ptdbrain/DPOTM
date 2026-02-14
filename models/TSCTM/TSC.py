import torch
import torch.nn as nn


class TSC(nn.Module):
    """
    Topic-Semantic Contrastive loss used by TSCTM.
    """

    def __init__(self, temperature=0.07, weight_contrast=1.0, use_aug=False):
        super().__init__()
        self.use_aug = use_aug
        self.temperature = temperature
        self.weight_contrast = weight_contrast

    def forward(
        self,
        features,
        quant_idx=None,
        positive_mask=None,
        weight_same_quant=None,
    ):
        device = features.device
        batch_size = features.shape[0]

        mask = torch.eye(batch_size, dtype=torch.float32).to(device)
        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        anchor_feature = contrast_feature
        anchor_count = contrast_count

        anchor_dot_contrast = torch.div(
            torch.matmul(anchor_feature, contrast_feature.T),
            self.temperature,
        )
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        mask = mask.repeat(anchor_count, contrast_count)
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(batch_size * anchor_count).view(-1, 1).to(device),
            0,
        )
        mask = mask * logits_mask

        if positive_mask is None:
            if quant_idx is None:
                raise ValueError("Either quant_idx or positive_mask must be provided")
            t_quant_idx = quant_idx.contiguous().view(-1, 1)
            pair_pos_mask = torch.eq(t_quant_idx, t_quant_idx.T).float()
        else:
            pair_pos_mask = positive_mask.float().to(device)
            if pair_pos_mask.shape != (batch_size, batch_size):
                raise ValueError("positive_mask must have shape [batch, batch]")
        pair_pos_mask = pair_pos_mask.repeat(anchor_count, contrast_count)

        exp_logits = torch.exp(logits) * (1 - pair_pos_mask)
        sum_exp_logits = exp_logits.sum(1, keepdim=True)

        if not self.use_aug:
            log_prob = logits * logits_mask - torch.log(sum_exp_logits + 1e-10)
            pos_count = pair_pos_mask.sum(1).clamp_min(1.0)
            mean_log_prob_pos = (pair_pos_mask * log_prob).sum(1) / pos_count
        else:
            log_prob = logits - torch.log(sum_exp_logits + 1e-10)
            mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1)

            same_quant_mask = pair_pos_mask * logits_mask
            same_quant_mean_log_prob_pos = (same_quant_mask * log_prob).sum(1) / (
                same_quant_mask.sum(1) + 1e-10
            )
            mean_log_prob_pos += weight_same_quant * same_quant_mean_log_prob_pos

        loss = -self.weight_contrast * mean_log_prob_pos
        loss = loss.view(anchor_count, batch_size).sum(axis=0).mean()
        return loss

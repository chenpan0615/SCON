"""Instance-level mask loss for SCON.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _ensure_4d(mask: torch.Tensor, name: str) -> torch.Tensor:
    if mask.dim() == 3:
        return mask.unsqueeze(1)
    if mask.dim() != 4:
        raise ValueError(f"{name} must have shape (B,H,W) or (B,1,H,W), got {tuple(mask.shape)}")
    return mask


def _masked_dice_loss(
    prob: torch.Tensor,
    target: torch.Tensor,
    ignore_index: int = -1,
    eps: float = 1e-5,
) -> torch.Tensor:
    valid = target != ignore_index
    if valid.sum() == 0:
        return prob.new_zeros(())

    prob = prob[valid]
    target = target[valid].float()
    intersection = (prob * target).sum()
    return 1.0 - (2.0 * intersection + eps) / (prob.sum() + target.sum() + eps)


def _masked_bce_loss(
    prob: torch.Tensor,
    target: torch.Tensor,
    ignore_index: int = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    valid = target != ignore_index
    if valid.sum() == 0:
        return prob.new_zeros(())

    prob = prob[valid].clamp(min=eps, max=1.0 - eps)
    target = target[valid].float()
    return F.binary_cross_entropy(prob, target, reduction="mean")


class InstanceMaskLoss(nn.Module):
    """Instance-level auxiliary loss used by SCON-style InstCD training.

    Args:
        num_classes: Number of output channels/classes in ``pred``. Use ``1`` for
            binary logits. If larger than 1, channel 1 after softmax is used as
            the changed foreground probability.
        ignore_index: Pixels with this value are ignored in Dice/BCE terms.
        max_instance_area: Instances larger than this pixel area are ignored in
            the instance Dice term. Set to ``None`` to keep all instances.
        instance_weight: Global weight for the per-instance Dice term.
        background_weight: Weight for the outside-bbox foreground suppression
            term.

    Inputs to ``forward``:
        pred: Tensor of shape ``(B,C,H,W)``. Raw model logits.
        instance_mask: Tensor of shape ``(B,1,H,W)`` or ``(B,H,W)``. ``0`` is
            background; instance ids start from ``1``.
        binary_mask: Tensor of shape ``(B,1,H,W)`` or ``(B,H,W)``. Binary change
            mask where changed pixels are ``1``.
        bbox_masks: Tensor of shape ``(B,K,H,W)``. Channel ``k`` is the bounding
            box mask for instance id ``k+1``.

    Returns:
        A scalar loss tensor on the same device as ``pred``.
    """

    def __init__(
        self,
        num_classes: int = 1,
        ignore_index: int = -1,
        max_instance_area: Optional[int] = -1,
        instance_weight: float = 0.1,
        background_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.max_instance_area = max_instance_area
        self.instance_weight = float(instance_weight)
        self.background_weight = float(background_weight)

    def _foreground_prob(self, pred: torch.Tensor) -> torch.Tensor:
        if self.num_classes == 1:
            return torch.sigmoid(pred)[:, 0]
        return torch.softmax(pred, dim=1)[:, 1]

    def forward(
        self,
        pred: torch.Tensor,
        instance_mask: torch.Tensor,
        binary_mask: torch.Tensor,
        bbox_masks: torch.Tensor,
    ) -> torch.Tensor:
        instance_mask = _ensure_4d(instance_mask, "instance_mask")
        binary_mask = _ensure_4d(binary_mask, "binary_mask")

        if instance_mask.shape[-2:] != pred.shape[-2:]:
            instance_mask = F.interpolate(instance_mask.float(), size=pred.shape[-2:], mode="nearest")
        if binary_mask.shape[-2:] != pred.shape[-2:]:
            binary_mask = F.interpolate(binary_mask.float(), size=pred.shape[-2:], mode="nearest")
        if bbox_masks.shape[-2:] != pred.shape[-2:]:
            bbox_masks = F.interpolate(bbox_masks.float(), size=pred.shape[-2:], mode="nearest")

        instance_mask = instance_mask.long()
        binary_mask = binary_mask.float()
        bbox_masks = bbox_masks.float()

        if instance_mask.max() == 0:
            return pred.new_zeros(())

        pos_prob = self._foreground_prob(pred)
        loss = pred.new_zeros(())

        instance_onehot = F.one_hot(instance_mask[:, 0].long()).permute(0, 3, 1, 2).float()[:, 1:]
        num_instances = min(instance_onehot.shape[1], bbox_masks.shape[1])
        bbox_ignore = bbox_masks - 1.0

        if self.max_instance_area is None:
            large_instance = torch.zeros(
                instance_onehot.shape[:2], dtype=torch.bool, device=instance_onehot.device
            )
        else:
            large_instance = instance_onehot.flatten(2).sum(-1) > float(self.max_instance_area)

        valid_instance_count = pred.new_zeros(())
        for idx in range(num_instances):
            if instance_onehot[:, idx].max() == 0:
                continue

            inst_mask = instance_onehot[:, idx] - binary_mask[:, 0] + bbox_ignore[:, idx]
            inst_mask = inst_mask.masked_fill(inst_mask == -2, self.ignore_index)
            inst_target = instance_onehot[:, idx] + inst_mask
            inst_target[large_instance[:, idx]] = self.ignore_index

            loss = loss + _masked_dice_loss(pos_prob, inst_target, self.ignore_index)
            valid_instance_count = valid_instance_count + (inst_target.flatten(1).max(1).values == 1).sum()

        if valid_instance_count > 0:
            loss = self.instance_weight * loss / valid_instance_count.clamp_min(1.0)

        outside_bbox_target = bbox_masks.sum(1)
        outside_bbox_target = outside_bbox_target.masked_fill(outside_bbox_target != 0, self.ignore_index)
        loss = loss + self.background_weight * _masked_bce_loss(
            pos_prob, outside_bbox_target, self.ignore_index
        )
        return loss

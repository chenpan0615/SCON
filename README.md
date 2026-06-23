SCON: ASmall-Change Optimization Network with Spectral-Compensated Fusion and Positional Constraint-based Instance-level Loss for Remote Sensing Change Detection

# SCON


# Instance-Level Loss

The instance-level auxiliary loss has been decoupled into `losses/instance_loss.py`.
It only depends on PyTorch and can be used independently from the original
training framework. By default, it follows the active small-instance setting
from the original code and ignores instances larger than `3000` pixels in the
instance Dice term.

Inputs:

- `pred`: model logits with shape `(B, C, H, W)`. For binary change detection,
  use `C=1`; otherwise channel `1` after softmax is treated as the changed
  foreground probability.
- `instance_mask`: instance id map with shape `(B, 1, H, W)` or `(B, H, W)`.
  Background is `0`; instance ids start from `1`.
- `binary_mask`: binary change mask with shape `(B, 1, H, W)` or `(B, H, W)`.
  Changed pixels are `1`.
- `bbox_masks`: instance bounding-box masks with shape `(B, K, H, W)`. Channel
  `k` corresponds to the bounding box of instance id `k+1`.

# Lijiang Dataset

- Dataset: [Google Drive](https://drive.google.com/file/d/1U9YFeM8JtZm7YguMPc8F-bA60GIE3n6a/view?usp=drive_link)

"""Patching layer splitting a series into overlapping patches."""

import torch
import torch.nn.functional as F
from torch import nn


class Patchify(nn.Module):
    """Split a 1-D series batch into patches following PatchTST padding rules."""

    def __init__(self, patch_len: int, stride: int) -> None:
        """Initialize the patching layer.

        Args:
            patch_len (int): Number of time steps per patch.
            stride (int): Step size between consecutive patches.
        """
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride

    def padding_length(self, seq_len: int) -> int:
        """Return trailing padding needed for the unfold operation.

        Args:
            seq_len (int): Input series length.

        Returns:
            int: Number of padded steps appended at the end.
        """
        if seq_len % self.stride == 0:
            return self.stride
        return self.stride - (seq_len % self.stride)

    def num_patches(self, seq_len: int) -> int:
        """Compute the number of patches produced for a given series length.

        Args:
            seq_len (int): Input series length.

        Returns:
            int: Number of output patches.
        """
        padded_len = seq_len + self.padding_length(seq_len)
        return (padded_len - self.patch_len) // self.stride + 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Patch a batch of series into patches.

        Args:
            x (torch.Tensor): Series tensor of shape ``[Batch, Length]``.

        Returns:
            torch.Tensor: Patches of shape ``[Batch, NumPatches, PatchLen]``.
        """
        padding_len = self.padding_length(x.shape[-1])
        x = x.unsqueeze(1)  # [Batch, Length] -> [Batch, 1, Length]
        x = F.pad(x, (0, padding_len), mode="replicate")  # [Batch, 1, Length + Pad]
        patches = x.unfold(
            dimension=-1, size=self.patch_len, step=self.stride
        )  # [Batch, 1, NumPatches, PatchLen]
        return patches.squeeze(1)  # [Batch, NumPatches, PatchLen]

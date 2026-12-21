"""Multimodal sample and batch contracts."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import torch
from torch import Tensor
from torch.utils.data import default_collate

from src.data.specs import ModalityKind


def _move_modalities(
    modalities: Mapping[ModalityKind, Mapping[str, Tensor]],
    device: torch.device | str,
    non_blocking: bool,
) -> dict[ModalityKind, dict[str, Tensor]]:
    """Move nested modality tensors to ``device``.

    Args:
        modalities (Mapping[str, Mapping[str, Tensor]]): Modality to field tensors.
        device (torch.device | str): Target device.
        non_blocking (bool): Whether to use non-blocking transfers.

    Returns:
        dict[str, dict[str, Tensor]]: Moved modality tensors.
    """
    return {
        modality: {
            field_name: tensor.to(device, non_blocking=non_blocking)
            for field_name, tensor in fields.items()
        }
        for modality, fields in modalities.items()
    }


@dataclass(frozen=True)
class ModalitySample:
    """One sample containing named modal input and target tensors.

    Attributes:
        inputs (Mapping[str, Mapping[str, Tensor]]): Modality name to input
            field tensors (without batch dimension).
        targets (Mapping[str, Mapping[str, Tensor]]): Modality name to target
            field tensors (without batch dimension).
        sample_id (str | None): Optional identifier for multimodal alignment.
    """

    inputs: Mapping[ModalityKind, Mapping[str, Tensor]]
    targets: Mapping[ModalityKind, Mapping[str, Tensor]] = field(default_factory=dict)
    sample_id: str | None = None


@dataclass(frozen=True)
class MultimodalBatch:
    """A collated batch containing named modal input and target tensors.

    Attributes:
        inputs (Mapping[ModalityKind, Mapping[str, Tensor]]): Modality kind to
            batched input field tensors.
        targets (Mapping[ModalityKind, Mapping[str, Tensor]]): Modality kind to
            batched target field tensors.
        batch_size (int): Number of samples in the batch.
        sample_ids (tuple[str, ...] | None): Optional sample identifiers.
    """

    inputs: Mapping[ModalityKind, Mapping[str, Tensor]]
    targets: Mapping[ModalityKind, Mapping[str, Tensor]] = field(default_factory=dict)
    batch_size: int = 0
    sample_ids: tuple[str, ...] | None = None

    def to(
        self,
        device: torch.device | str,
        non_blocking: bool = False,
    ) -> "MultimodalBatch":
        """Return a copy with all tensors moved to ``device``.

        Args:
            device (torch.device | str): Target device.
            non_blocking (bool): Whether to use non-blocking transfers.

        Returns:
            MultimodalBatch: Batch with tensors on ``device``.
        """
        return MultimodalBatch(
            inputs=_move_modalities(self.inputs, device, non_blocking),
            targets=_move_modalities(self.targets, device, non_blocking),
            batch_size=self.batch_size,
            sample_ids=self.sample_ids,
        )


def collate_samples(samples: Sequence[ModalitySample]) -> MultimodalBatch:
    """Stack a sequence of ``ModalitySample`` objects into a batch.

    Args:
        samples (Sequence[ModalitySample]): Samples yielded by a dataset.

    Returns:
        MultimodalBatch: Collated batch.

    Raises:
        ValueError: If ``samples`` is empty or sample ids are mixed.
    """
    if not samples:
        raise ValueError("Cannot collate an empty sample sequence")
    inputs = default_collate([sample.inputs for sample in samples])
    targets = default_collate([sample.targets for sample in samples])
    present_ids = [sample.sample_id for sample in samples if sample.sample_id is not None]
    if not present_ids:
        collated_ids: tuple[str, ...] | None = None
    elif len(present_ids) != len(samples):
        raise ValueError("Samples mix missing and present sample_id values")
    else:
        collated_ids = tuple(present_ids)
    return MultimodalBatch(
        inputs=inputs,
        targets=targets,
        batch_size=len(samples),
        sample_ids=collated_ids,
    )

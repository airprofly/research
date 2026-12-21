"""Multimodal dataset composition aligned by sample index or sample id."""

from collections.abc import Mapping, Sequence, Sized

from torch import Tensor
from torch.utils.data import Dataset

from src.data.samples import ModalitySample
from src.data.specs import ModalityKind


class FusionDataset(Dataset[ModalitySample]):
    """Combine multiple modality datasets into fused samples."""

    def __init__(
        self,
        modalities: Mapping[str, Dataset[ModalitySample]],
        *,
        sample_ids: Sequence[str] | None = None,
    ) -> None:
        """Validate aligned modality datasets.

        Args:
            modalities (Mapping[str, Dataset[ModalitySample]]): Modality name
                to dataset mapping.
            sample_ids (Sequence[str] | None): Optional explicit sample ids.

        Raises:
            ValueError: If datasets are empty, lengths differ, or sample ids
                have a different length.
        """
        # Validate modality datasets and their aligned lengths
        if not modalities:
            raise ValueError("FusionDataset requires at least one modality dataset")
        lengths: dict[str, int] = {}
        for name, dataset in modalities.items():
            if not isinstance(dataset, Sized):
                raise TypeError(f"FusionDataset modality {name!r} dataset has no length")
            lengths[name] = len(dataset)
        unique_lengths = set(lengths.values())
        if len(unique_lengths) != 1:
            raise ValueError(f"Modality datasets must have equal lengths; got {lengths}")
        # Store aligned datasets and optional explicit sample ids
        self.modalities = dict(modalities)
        self._length = next(iter(unique_lengths))
        if sample_ids is not None and len(sample_ids) != self._length:
            raise ValueError(
                f"sample_ids length {len(sample_ids)} != dataset length {self._length}"
            )
        self._sample_ids = tuple(sample_ids) if sample_ids is not None else None

    def __len__(self) -> int:
        """Return the fused dataset length.

        Returns:
            int: Number of aligned samples.
        """
        return self._length

    def __getitem__(self, idx: int) -> ModalitySample:
        """Return one fused sample across all modalities.

        Args:
            idx (int): Sample index.

        Returns:
            ModalitySample: Merged inputs and targets from all modalities.

        Raises:
            ValueError: If two modality datasets emit the same modality key or
                have inconsistent sample ids.
        """
        # Merge sample fields from every modality, rejecting duplicate keys
        inputs: dict[ModalityKind, Mapping[str, Tensor]] = {}
        targets: dict[ModalityKind, Mapping[str, Tensor]] = {}
        observed_ids: list[str | None] = []
        for dataset in self.modalities.values():
            sample = dataset[idx]
            observed_ids.append(sample.sample_id)
            for modality, fields in sample.inputs.items():
                if modality in inputs:
                    raise ValueError(f"Duplicate modality {modality!r} in FusionDataset inputs")
                inputs[modality] = fields
            for modality, fields in sample.targets.items():
                if modality in targets:
                    raise ValueError(f"Duplicate modality {modality!r} in FusionDataset targets")
                targets[modality] = fields
        # Resolve the fused sample id from explicit ids or modality samples
        if self._sample_ids is not None:
            sample_id: str | None = self._sample_ids[idx]
        elif all(item is None for item in observed_ids):
            sample_id = None
        elif all(item is not None for item in observed_ids) and len(set(observed_ids)) == 1:
            sample_id = observed_ids[0]
        else:
            raise ValueError(
                f"Inconsistent sample ids across modalities at index {idx}: " + f"{observed_ids}"
            )
        return ModalitySample(
            inputs=inputs,
            targets=targets,
            sample_id=sample_id,
        )

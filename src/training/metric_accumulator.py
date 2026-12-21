"""Sample-weighted metric accumulation with distributed reduction."""

from collections.abc import Iterable, Mapping

import torch
from accelerate import Accelerator


class MetricAccumulator:
    """Accumulate per-batch metrics into sample-weighted epoch averages.

    Scalar tensors are accumulated on device as float64 tensors; host
    synchronization happens only when the epoch result is reduced.

    Attributes:
        totals (dict[str, torch.Tensor]): Running weighted sums keyed by metric name.
        count (int): Number of samples accumulated so far.
    """

    def __init__(
        self,
        metric_names: Iterable[str],
        *,
        include_loss: bool = True,
        device: torch.device | str = "cpu",
    ) -> None:
        """Initialize an accumulator with fixed metric keys.

        Args:
            metric_names (Iterable[str]): Metric names to track across batches.
            include_loss (bool): Whether to include the loss accumulator, default True.
            device (torch.device | str): Device storing the accumulators, default ``cpu``.
        """
        keys = ["loss"] if include_loss else []
        for name in metric_names:
            if name not in keys:
                keys.append(name)
        self.device = torch.device(device)
        # MPS has no float64 support; CUDA/CPU use float64 for stable long sums
        self._dtype = torch.float32 if self.device.type == "mps" else torch.float64
        self.totals: dict[str, torch.Tensor] = {
            key: torch.zeros((), dtype=self._dtype, device=self.device) for key in keys
        }
        self.count = 0

    def update(
        self,
        batch_size: int,
        *,
        loss: torch.Tensor | float | None = None,
        metrics: Mapping[str, torch.Tensor | float] | None = None,
    ) -> None:
        """Accumulate one batch of loss and metrics without host synchronization.

        Args:
            batch_size (int): Number of samples in the batch.
            loss (torch.Tensor | float | None): Scalar loss value or tensor.
            metrics (Mapping[str, torch.Tensor | float] | None): Scalar metric
                values or tensors by name.
        """
        if loss is not None and "loss" in self.totals:
            self.totals["loss"] += self._as_float64(loss) * batch_size
        if metrics is not None:
            for key, value in metrics.items():
                if key not in self.totals:
                    self.totals[key] = torch.zeros((), dtype=self._dtype, device=self.device)
                self.totals[key] += self._as_float64(value) * batch_size
        self.count += batch_size

    def reduce(self, accelerator: Accelerator) -> dict[str, float]:
        """Aggregate weighted sums across processes and return sample-weighted averages.

        Args:
            accelerator (Accelerator): Accelerate instance controlling device and processes.

        Returns:
            dict[str, float]: Global sample-weighted average metrics.
        """
        keys = list(self.totals.keys())
        if accelerator.num_processes == 1:
            divisor = max(self.count, 1)
            return {key: float((self.totals[key] / divisor).item()) for key in keys}
        values = torch.stack(
            [
                *(
                    self.totals[key].detach().to(device=self.device, dtype=torch.float64)
                    for key in keys
                ),
                torch.tensor(float(self.count), dtype=torch.float64, device=self.device),
            ]
        )
        reduced = accelerator.reduce(values, reduction="sum")
        total_count = float(reduced[-1].item())
        divisor = max(total_count, 1.0)
        return {key: float(reduced[index].item()) / divisor for index, key in enumerate(keys)}

    def _as_float64(self, value: torch.Tensor | float) -> torch.Tensor:
        """Convert a scalar value or tensor to a device float64 tensor.

        Args:
            value (torch.Tensor | float): Scalar tensor or Python float.

        Returns:
            torch.Tensor: Scalar float64 tensor on the accumulator device.
        """
        if isinstance(value, torch.Tensor):
            return value.detach().to(device=self.device, dtype=self._dtype)
        return torch.tensor(float(value), dtype=self._dtype, device=self.device)

"""Resumable shuffling for the training DataLoader.

A resumed run must see the batches an uninterrupted run would have seen. The
stock ``shuffle=True`` sampler cannot do that: its permutation depends on a
generator's hidden state, so a fresh process restarts the epoch at batch 0 and
every interruption replays the head of the corpus.

:class:`EpochSampler` makes the order a pure function of ``(seed, epoch)``:

    permutation(epoch) = randperm(n, generator=seed + epoch)

so the position after ``step`` optimizer steps is recoverable from the step
alone (``epoch = step // batches_per_epoch``, offset = the remainder) without
storing any extra state in the checkpoint.
"""

from collections.abc import Iterator

import torch


class EpochSampler(torch.utils.data.Sampler[int]):
    """Deterministic per-epoch permutation of ``range(n)`` that can start mid-epoch.

    Args:
        n: number of dataset items.
        seed: base seed; epoch ``e`` uses ``seed + e``.
    """

    def __init__(self, n: int, seed: int):
        if n <= 0:
            raise ValueError(f"EpochSampler needs a non-empty dataset, got n={n}")
        self.n = n
        self.seed = int(seed)
        self.epoch = 0
        self.start = 0

    def set_position(self, epoch: int, start: int) -> None:
        """Next iteration yields epoch ``epoch``'s permutation from item ``start``."""
        if not 0 <= start <= self.n:
            raise ValueError(f"start must be in [0, {self.n}], got {start}")
        self.epoch = int(epoch)
        self.start = int(start)

    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        order = torch.randperm(self.n, generator=generator)[self.start:]
        return iter(order.tolist())

    def __len__(self) -> int:
        return self.n - self.start

from torch.utils.data import DataLoader
import torch

from config import (
    SEED,
    BATCH,
    WORKERS,
)
from environment import DEVICE


def loader(ds, epoch, shuffle):
    """Build a DataLoader for one epoch with reproducible shuffling.

    The shuffling order is seeded with ``SEED + epoch``, so every epoch gets a
    different order, but re-running the script reproduces the same sequence.
    Pinned memory is enabled only when training on a GPU.

    Args:
        ds: The dataset to iterate over, for example a ``Tiles`` instance.
        epoch: Current epoch number. Added to ``SEED`` to seed the shuffling.
        shuffle: Whether to shuffle the samples. Use True for training and
            False for validation.

    Returns:
        torch.utils.data.DataLoader: A loader yielding batches of ``BATCH``
        image/mask pairs, as ``(image, mask)`` tensors.
    """

    return DataLoader(
        ds,
        batch_size=BATCH,
        shuffle=shuffle,
        num_workers=WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
        generator=torch.Generator().manual_seed(SEED + epoch),
    )

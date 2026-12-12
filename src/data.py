import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

from config import COUNTS, MEAN, STD

MEAN_ARR = np.array(MEAN, np.float32)[:, None, None]
STD_ARR = np.array(STD, np.float32)[:, None, None]


class Tiles(Dataset):
    """Dataset of 5-band aerial tiles (R, G, B, NIR, E) with binary masks.

    Each sample is an image tile (``<id>_rgbie.tif``) paired with its mask
    (``<id>_mask.tif``). Images are normalised per channel with the dataset
    mean and std from ``config.py``.

    Args:
        split: Split name, ``"train"`` or ``"validation"``. Used to look up
            the expected tile count in ``COUNTS``.
        directory: Folder containing the extracted ``*_rgbie.tif`` and
            ``*_mask.tif`` files.
        augment: If True, apply random 90-degree rotations and random
            horizontal flips to image and mask together. Use for training only.
    """

    def __init__(self, split, directory, augment=False):
        """Collect the tile paths and verify the split is complete.

        Raises:
            AssertionError: If the number of images differs from the expected
                count for this split, or if the image and mask file names do
                not pair up one-to-one.
        """
        self.paths = sorted(directory.glob("*_rgbie.tif"))
        self.augment = augment
        assert len(self.paths) == COUNTS[split]
        assert {x.name.replace("_rgbie.tif", "_mask.tif") for x in self.paths} == {
            x.name for x in directory.glob("*_mask.tif")
        }

    def __len__(self):
        """Return the number of tiles in this split."""
        return len(self.paths)

    def __getitem__(self, i):
        """Load, optionally augment, and normalise one image/mask pair.

        Args:
            i: Index of the tile in the sorted list of image paths.

        Returns:
            tuple[torch.Tensor, torch.Tensor]:
                - image: float32 tensor of shape ``(5, 512, 512)``, normalised
                  per channel.
                - mask: int64 tensor of shape ``(512, 512)`` with values
                  0, 1, or 255 (ignore).

        Raises:
            AssertionError: If the image or mask has an unexpected shape, or
                the mask contains values other than 0, 1, or 255.
        """
        path = self.paths[i]
        with rasterio.open(path) as d:
            x = d.read()
        with rasterio.open(
            path.with_name(path.name.replace("_rgbie.tif", "_mask.tif"))
        ) as d:
            y = d.read(1)
        assert (
            x.shape == (5, 512, 512)
            and y.shape == (512, 512)
            and np.isin(y, [0, 1, 255]).all()
        )
        if self.augment:
            k = np.random.randint(4)
            x = np.rot90(x, k, axes=(1, 2))
            y = np.rot90(y, k)
            if np.random.rand() < 0.5:
                x = x[:, :, ::-1]
                y = y[:, ::-1]
        x = (x.astype(np.float32) - MEAN_ARR) / STD_ARR
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(
            np.ascontiguousarray(y, dtype=np.int64)
        )

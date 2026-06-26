from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass
class ColorData:
    """Raw color frequency data extracted from an image.

    Attributes
    ----------
    colors : np.ndarray
        Shape (N, 3) array of unique RGB colors, dtype uint8.
    counts : np.ndarray
        Shape (N,) array of pixel counts per color, dtype int64.
    total_pixels : int
        Total number of pixels in the source image (or sampled subset).
    """

    colors: np.ndarray
    counts: np.ndarray
    total_pixels: int

    @property
    def frequencies(self) -> np.ndarray:
        """Per-color pixel frequencies as a fraction of total_pixels.

        Returns
        -------
        np.ndarray
            Shape (N,) float64 array; each value is ``counts[i] / total_pixels``.
        """
        return self.counts / self.total_pixels

    def top_n(self, n: int) -> "ColorData":
        """Return a new ColorData with only the N most frequent colors.

        Parameters
        ----------
        n : int
            Maximum number of colors to keep.

        Returns
        -------
        ColorData
            Subset sorted by descending count, containing at most ``n`` entries.
        """
        idx = np.argsort(self.counts)[::-1][:n]
        return ColorData(
            colors=self.colors[idx],
            counts=self.counts[idx],
            total_pixels=self.total_pixels,
        )

    def split_gray(self, threshold: int) -> tuple["ColorData", "ColorData"]:
        """Split colors into chromatic and gray subsets.

        A color is classified as gray when its max minus min RGB channel value
        is at or below ``threshold``.

        Parameters
        ----------
        threshold : int
            Maximum RGB channel spread for a color to be classified as gray.
            0 captures only exact grays (R == G == B); 15 captures near-grays.

        Returns
        -------
        chromatic : ColorData
            Colors whose channel spread exceeds ``threshold``.
        gray : ColorData
            Colors whose channel spread is at most ``threshold``.
        """
        spread = self.colors.max(axis=1).astype(np.int16) - self.colors.min(
            axis=1
        ).astype(np.int16)
        gray_mask = spread <= threshold

        def _subset(mask: np.ndarray) -> "ColorData":
            return ColorData(
                colors=self.colors[mask],
                counts=self.counts[mask],
                total_pixels=self.total_pixels,
            )

        return _subset(~gray_mask), _subset(gray_mask)

    @classmethod
    def merge(cls, data_list: list["ColorData"]) -> "ColorData":
        """Combine multiple ColorData objects by summing counts for identical colors.

        Parameters
        ----------
        data_list : list of ColorData
            Objects to merge. The resulting ``total_pixels`` is the sum of all inputs.

        Returns
        -------
        ColorData
            Union of all input palettes with counts summed for matching colors.
        """
        all_colors = np.concatenate([d.colors for d in data_list])
        all_counts = np.concatenate([d.counts for d in data_list])
        total_pixels = sum(d.total_pixels for d in data_list)

        packed = (
            all_colors[:, 0].astype(np.uint32) << 16
            | all_colors[:, 1].astype(np.uint32) << 8
            | all_colors[:, 2].astype(np.uint32)
        )
        unique_packed, inverse = np.unique(packed, return_inverse=True)
        merged_counts = np.zeros(len(unique_packed), dtype=np.int64)
        np.add.at(merged_counts, inverse, all_counts)

        colors = np.column_stack(
            [
                (unique_packed >> 16) & 0xFF,
                (unique_packed >> 8) & 0xFF,
                unique_packed & 0xFF,
            ]
        ).astype(np.uint8)

        return cls(colors=colors, counts=merged_counts, total_pixels=total_pixels)


class ImageAnalyzer:
    """Extract color frequency data from a PIL Image.

    Parameters
    ----------
    sample_step : int, optional
        Pixel sampling stride. 1 (default) samples every pixel; larger values
        skip pixels for speed at the cost of accuracy.
    """

    def __init__(self, sample_step: int = 1):
        self.sample_step = sample_step

    def analyze(self, image: Image.Image) -> ColorData:
        """Count unique colors and their pixel frequencies in an image.

        Parameters
        ----------
        image : PIL.Image.Image
            Input image in any PIL-compatible mode; converted to RGB internally.

        Returns
        -------
        ColorData
            Color frequency data for all unique colors found after sampling.
        """
        img = image.convert("RGB")
        pixels = np.asarray(img)

        if self.sample_step > 1:
            pixels = pixels[:: self.sample_step, :: self.sample_step]

        flat = pixels.reshape(-1, 3).astype(np.uint8)
        total_pixels = len(flat)

        # Pack each (R,G,B) triple into a single uint32 for fast uniqueness check
        packed = (
            flat[:, 0].astype(np.uint32) << 16
            | flat[:, 1].astype(np.uint32) << 8
            | flat[:, 2].astype(np.uint32)
        )
        unique_packed, counts = np.unique(packed, return_counts=True)

        colors = np.column_stack(
            [
                (unique_packed >> 16) & 0xFF,
                (unique_packed >> 8) & 0xFF,
                unique_packed & 0xFF,
            ]
        ).astype(np.uint8)

        return ColorData(colors=colors, counts=counts, total_pixels=total_pixels)

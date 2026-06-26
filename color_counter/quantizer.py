"""
Color reduction strategies.

Each quantizer takes a ColorData and returns a reduced ColorData where colors
have been grouped into at most `n_colors` representative clusters.
"""

from abc import ABC, abstractmethod

import numpy as np
from sklearn.cluster import KMeans, MiniBatchKMeans

from .analyzer import ColorData


class BaseQuantizer(ABC):
    """Abstract base class for color palette reduction strategies.

    Subclasses must implement :meth:`quantize` to reduce a :class:`.ColorData`
    to at most ``n_colors`` representative entries.
    """

    @abstractmethod
    def quantize(self, color_data: ColorData, n_colors: int) -> ColorData:
        """Reduce color_data to at most n_colors representative colors.

        Parameters
        ----------
        color_data : ColorData
            Input color frequency data to reduce.
        n_colors : int
            Maximum number of representative colors in the output.

        Returns
        -------
        ColorData
            Reduced palette with at most ``n_colors`` entries.
        """


class ExactQuantizer(BaseQuantizer):
    """Keep the top-N most frequent exact colors. No clustering."""

    def quantize(self, color_data: ColorData, n_colors: int) -> ColorData:
        """Return the top-N most frequent colors without any clustering.

        Parameters
        ----------
        color_data : ColorData
            Input color frequency data.
        n_colors : int
            Maximum number of colors to return.

        Returns
        -------
        ColorData
            The ``n_colors`` most frequent exact colors, sorted by descending count.
        """
        return color_data.top_n(n_colors)


class KMeansQuantizer(BaseQuantizer):
    """Cluster all colors into n_colors groups using k-means in RGB space.

    Pixel counts are used as sample weights so rare colors don't skew centroids.
    Uses MiniBatchKMeans for large palettes (>10k unique colors) for speed.

    Parameters
    ----------
    random_state : int, optional
        Random seed for k-means reproducibility. Default is 42.
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state

    def quantize(self, color_data: ColorData, n_colors: int) -> ColorData:
        """Cluster colors into n_colors groups using k-means in RGB space.

        Switches to MiniBatchKMeans automatically when the unique-color count
        exceeds 10 000.

        Parameters
        ----------
        color_data : ColorData
            Input color frequency data.
        n_colors : int
            Number of cluster centroids to produce.

        Returns
        -------
        ColorData
            Quantized palette where each color is a cluster centroid and each
            count is the total pixels assigned to that cluster, sorted by
            descending count.
        """
        if len(color_data.colors) <= n_colors:
            return color_data

        colors_f = color_data.colors.astype(np.float32)
        weights = color_data.counts.astype(np.float64)

        n_unique = len(colors_f)
        if n_unique > 10_000:
            km = MiniBatchKMeans(
                n_clusters=n_colors, random_state=self.random_state, n_init=3
            )
        else:
            km = KMeans(n_clusters=n_colors, random_state=self.random_state, n_init=10)

        labels = km.fit_predict(colors_f, sample_weight=weights)

        # Aggregate counts per cluster
        cluster_counts = np.zeros(n_colors, dtype=np.int64)
        np.add.at(cluster_counts, labels, color_data.counts)

        centroids = np.clip(km.cluster_centers_, 0, 255).astype(np.uint8)

        # Sort by descending count
        order = np.argsort(cluster_counts)[::-1]
        return ColorData(
            colors=centroids[order],
            counts=cluster_counts[order],
            total_pixels=color_data.total_pixels,
        )


class LabKMeansQuantizer(BaseQuantizer):
    """Cluster colors using k-means in CIE LAB space (perceptually uniform).

    More accurate grouping of visually similar colors than RGB k-means.
    Requires scikit-image for the RGB→LAB conversion.

    Parameters
    ----------
    random_state : int, optional
        Random seed for k-means reproducibility. Default is 42.
    """

    def __init__(self, random_state: int = 42):
        self.random_state = random_state

    def quantize(self, color_data: ColorData, n_colors: int) -> ColorData:
        """Cluster colors into n_colors groups using k-means in CIE LAB space.

        Converts RGB to LAB before clustering and converts centroids back to RGB
        for output. Uses pixel counts as sample weights.

        Parameters
        ----------
        color_data : ColorData
            Input color frequency data.
        n_colors : int
            Number of cluster centroids to produce.

        Returns
        -------
        ColorData
            Quantized palette with centroids expressed in RGB, sorted by
            descending count.

        Raises
        ------
        ImportError
            If ``scikit-image`` is not installed.
        """
        try:
            from skimage.color import lab2rgb, rgb2lab
        except ImportError as e:
            raise ImportError("Install scikit-image to use LabKMeansQuantizer") from e

        if len(color_data.colors) <= n_colors:
            return color_data

        # rgb2lab expects float [0,1] input with shape (..., 3)
        colors_f = color_data.colors.astype(np.float32) / 255.0
        lab = rgb2lab(colors_f[np.newaxis, :, :])[0]  # shape (N, 3)

        weights = color_data.counts.astype(np.float64)
        n_unique = len(lab)
        if n_unique > 10_000:
            km = MiniBatchKMeans(
                n_clusters=n_colors, random_state=self.random_state, n_init=3
            )
        else:
            km = KMeans(n_clusters=n_colors, random_state=self.random_state, n_init=10)

        labels = km.fit_predict(lab, sample_weight=weights)

        cluster_counts = np.zeros(n_colors, dtype=np.int64)
        np.add.at(cluster_counts, labels, color_data.counts)

        # Convert centroids back to RGB
        centroids_lab = km.cluster_centers_[np.newaxis, :, :]  # (1, K, 3)
        centroids_rgb = np.clip(lab2rgb(centroids_lab)[0] * 255, 0, 255).astype(
            np.uint8
        )

        order = np.argsort(cluster_counts)[::-1]
        return ColorData(
            colors=centroids_rgb[order],
            counts=cluster_counts[order],
            total_pixels=color_data.total_pixels,
        )

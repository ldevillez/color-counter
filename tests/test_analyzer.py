import numpy as np
import pytest
from PIL import Image

from color_counter.analyzer import ColorData, ImageAnalyzer
from color_counter.quantizer import ExactQuantizer, KMeansQuantizer


def _solid_image(r: int, g: int, b: int, size: tuple[int, int] = (10, 10)) -> Image.Image:
    img = Image.new("RGB", size, (r, g, b))
    return img


def _two_color_image() -> Image.Image:
    img = Image.new("RGB", (10, 10), (255, 0, 0))
    # Paint the right half blue
    for x in range(5, 10):
        for y in range(10):
            img.putpixel((x, y), (0, 0, 255))
    return img


class TestImageAnalyzer:
    def test_solid_color_gives_one_unique(self):
        analyzer = ImageAnalyzer()
        data = analyzer.analyze(_solid_image(255, 0, 0))
        assert len(data.colors) == 1
        assert data.total_pixels == 100

    def test_correct_color_returned(self):
        analyzer = ImageAnalyzer()
        data = analyzer.analyze(_solid_image(10, 20, 30))
        np.testing.assert_array_equal(data.colors[0], [10, 20, 30])

    def test_two_colors_frequencies(self):
        analyzer = ImageAnalyzer()
        data = analyzer.analyze(_two_color_image())
        assert len(data.colors) == 2
        np.testing.assert_allclose(data.frequencies.sum(), 1.0, atol=1e-6)

    def test_sample_step_reduces_pixels(self):
        analyzer_full = ImageAnalyzer(sample_step=1)
        analyzer_sampled = ImageAnalyzer(sample_step=2)
        img = _solid_image(100, 100, 100, size=(20, 20))
        full = analyzer_full.analyze(img)
        sampled = analyzer_sampled.analyze(img)
        assert sampled.total_pixels < full.total_pixels

    def test_top_n(self):
        analyzer = ImageAnalyzer()
        data = analyzer.analyze(_two_color_image())
        top1 = data.top_n(1)
        assert len(top1.colors) == 1


class TestSplitGray:
    def test_pure_gray_goes_to_gray(self):
        data = ColorData(
            colors=np.array([[128, 128, 128]], dtype=np.uint8),
            counts=np.array([100]),
            total_pixels=100,
        )
        chromatic, gray = data.split_gray(0)
        assert len(chromatic.colors) == 0
        assert len(gray.colors) == 1

    def test_chromatic_stays_chromatic(self):
        data = ColorData(
            colors=np.array([[255, 0, 0]], dtype=np.uint8),
            counts=np.array([100]),
            total_pixels=100,
        )
        chromatic, gray = data.split_gray(15)
        assert len(chromatic.colors) == 1
        assert len(gray.colors) == 0

    def test_threshold_boundary(self):
        # (100, 110, 100) has spread 10
        data = ColorData(
            colors=np.array([[100, 110, 100], [100, 200, 100]], dtype=np.uint8),
            counts=np.array([50, 50]),
            total_pixels=100,
        )
        chromatic, gray = data.split_gray(10)
        assert len(gray.colors) == 1
        assert len(chromatic.colors) == 1

    def test_pixel_totals_preserved(self):
        data = ColorData(
            colors=np.array([[128, 128, 128], [255, 0, 0]], dtype=np.uint8),
            counts=np.array([60, 40]),
            total_pixels=100,
        )
        chromatic, gray = data.split_gray(0)
        assert chromatic.total_pixels == 100
        assert gray.total_pixels == 100
        assert chromatic.counts.sum() + gray.counts.sum() == 100


class TestExactQuantizer:
    def test_reduces_to_n(self):
        analyzer = ImageAnalyzer()
        data = analyzer.analyze(_two_color_image())
        q = ExactQuantizer()
        reduced = q.quantize(data, 1)
        assert len(reduced.colors) == 1

    def test_passthrough_when_fewer_colors(self):
        analyzer = ImageAnalyzer()
        data = analyzer.analyze(_solid_image(1, 2, 3))
        q = ExactQuantizer()
        reduced = q.quantize(data, 10)
        assert len(reduced.colors) == len(data.colors)


class TestKMeansQuantizer:
    def test_reduces_to_n_clusters(self):
        analyzer = ImageAnalyzer()
        # Create image with 4 distinct colors
        img = Image.new("RGB", (20, 20))
        for x in range(20):
            for y in range(20):
                if x < 10 and y < 10:
                    img.putpixel((x, y), (255, 0, 0))
                elif x >= 10 and y < 10:
                    img.putpixel((x, y), (0, 255, 0))
                elif x < 10 and y >= 10:
                    img.putpixel((x, y), (0, 0, 255))
                else:
                    img.putpixel((x, y), (255, 255, 0))
        data = analyzer.analyze(img)
        q = KMeansQuantizer(random_state=0)
        reduced = q.quantize(data, 2)
        assert len(reduced.colors) == 2
        assert reduced.counts.sum() == data.counts.sum()

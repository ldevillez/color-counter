from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF
from PIL import Image


@dataclass
class RasterizedPage:
    """A single PDF page rasterized to a PIL Image.

    Attributes
    ----------
    page_number : int
        1-based page index.
    image : PIL.Image.Image
        RGB image of the page at the configured DPI.
    width_pt : float
        Page width in PDF points (1 pt = 1/72 inch).
    height_pt : float
        Page height in PDF points (1 pt = 1/72 inch).
    """

    page_number: int
    image: Image.Image
    width_pt: float
    height_pt: float


class PDFRasterizer:
    """Rasterize PDF pages to PIL Images.

    Parameters
    ----------
    dpi : int, optional
        Output resolution in dots per inch. Default is 150.
    """

    def __init__(self, dpi: int = 150):
        self.dpi = dpi

    def rasterize(self, pdf_path: Path) -> Iterator[RasterizedPage]:
        """Yield rasterized pages from a PDF file in document order.

        Parameters
        ----------
        pdf_path : pathlib.Path
            Path to the PDF file to rasterize.

        Yields
        ------
        RasterizedPage
            One object per page, in document order.
        """
        scale = self.dpi / 72.0
        matrix = fitz.Matrix(scale, scale)

        with fitz.open(str(pdf_path)) as doc:
            for page in doc:
                pix = page.get_pixmap(matrix=matrix, colorspace=fitz.csRGB, alpha=False)
                image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                yield RasterizedPage(
                    page_number=page.number + 1,
                    image=image,
                    width_pt=page.rect.width,
                    height_pt=page.rect.height,
                )

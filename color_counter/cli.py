from pathlib import Path

import click
from rich.console import Console
from rich.progress import track

from .analyzer import ColorData, ImageAnalyzer
from .quantizer import ExactQuantizer, KMeansQuantizer, LabKMeansQuantizer
from .rasterizer import PDFRasterizer
from .reporter import PageResult, Reporter

QUANTIZERS = {
    "exact": ExactQuantizer,
    "kmeans": KMeansQuantizer,
    "lab": LabKMeansQuantizer,
}


@click.command()
@click.argument("pdf_path", type=click.Path(exists=True, path_type=Path))
@click.option("--dpi", default=150, show_default=True, help="Rasterization resolution.")
@click.option(
    "--top", default=10, show_default=True, help="Top N colors to display per page."
)
@click.option(
    "--reduce",
    default=None,
    type=int,
    help="Reduce palette to this many colors before reporting.",
)
@click.option(
    "--method",
    default="kmeans",
    show_default=True,
    type=click.Choice(list(QUANTIZERS)),
    help="Color reduction method (only used with --reduce). "
    "'exact' keeps the N most frequent raw colors; "
    "'kmeans'/'lab' cluster similar colors together (recommended with --reduce).",
)
@click.option(
    "--sample-step",
    default=1,
    show_default=True,
    help="Pixel sampling stride (>1 for speed).",
)
@click.option(
    "--color-system",
    default="auto",
    show_default=True,
    type=click.Choice(["auto", "truecolor", "256", "standard", "none"]),
    help="Terminal color system for swatches. Use 'truecolor' if swatches all look the same.",
)
@click.option("--pages", default=None, help="Page range to analyze, e.g. '1-3' or '2'.")
@click.option(
    "--summary/--no-summary",
    default=True,
    show_default=True,
    help="Print aggregated total across all pages.",
)
@click.option(
    "--per-page/--no-per-page",
    default=False,
    show_default=True,
    help="Print per-page color tables.",
)
@click.option(
    "--gray-threshold",
    default=None,
    type=click.IntRange(0, 255),
    metavar="N",
    help="If set, separate gray colors (max RGB channel spread ≤ N) into their own table. "
    "0 = only exact grays (R=G=B); 15 is a reasonable default for near-grays.",
)
def main(
    pdf_path: Path,
    dpi: int,
    top: int,
    reduce: int | None,
    method: str,
    sample_step: int,
    color_system: str,
    pages: str | None,
    summary: bool,
    per_page: bool,
    gray_threshold: int | None,
) -> None:
    """Count and analyze colors in a PDF file."""
    console = Console(color_system=None if color_system == "none" else color_system)
    rasterizer = PDFRasterizer(dpi=dpi)
    analyzer = ImageAnalyzer(sample_step=sample_step)
    reporter = Reporter(console=console)

    quantizer = None
    if reduce is not None:
        quantizer = QUANTIZERS[method]()

    page_range = _parse_pages(pages)

    results: list[PageResult] = []
    pages_iter = list(rasterizer.rasterize(pdf_path))

    if page_range:
        pages_iter = [p for p in pages_iter if p.page_number in page_range]

    # Keep unquantized data for merging so the total reflects raw pixel counts.
    raw_results: list[PageResult] = []

    raw_gray_results: list[PageResult] = []

    for rpage in track(pages_iter, description="Analyzing pages…", console=console):
        raw_data = analyzer.analyze(rpage.image)

        if gray_threshold is not None:
            raw_chromatic, raw_gray = raw_data.split_gray(gray_threshold)
        else:
            raw_chromatic, raw_gray = raw_data, None

        display_chromatic = (
            quantizer.quantize(raw_chromatic, reduce)
            if quantizer is not None and reduce is not None
            else raw_chromatic
        )
        raw_results.append(
            PageResult(page_number=rpage.page_number, color_data=raw_chromatic)
        )
        results.append(
            PageResult(page_number=rpage.page_number, color_data=display_chromatic)
        )
        if per_page:
            reporter.print_page(results[-1], top_n=top)

        if raw_gray is not None:
            display_gray = (
                quantizer.quantize(raw_gray, reduce)
                if quantizer is not None and reduce is not None
                else raw_gray
            )
            gray_page = PageResult(
                page_number=rpage.page_number, color_data=display_gray
            )
            raw_gray_results.append(
                PageResult(page_number=rpage.page_number, color_data=raw_gray)
            )
            if per_page:
                reporter.print_gray_page(gray_page, top_n=top)

    if summary and len(results) > 0:
        merged = ColorData.merge([r.color_data for r in raw_results])
        if quantizer is not None and reduce is not None:
            merged = quantizer.quantize(merged, reduce)
        reporter.print_total(merged, n_pages=len(results), top_n=top)

        if gray_threshold is not None and raw_gray_results:
            merged_gray = ColorData.merge([r.color_data for r in raw_gray_results])
            if quantizer is not None and reduce is not None:
                merged_gray = quantizer.quantize(merged_gray, reduce)
            reporter.print_gray_total(merged_gray, n_pages=len(results), top_n=top)


def _parse_pages(spec: str | None) -> set[int] | None:
    """Parse a page range specification string into a set of page numbers.

    Parameters
    ----------
    spec : str or None
        Comma-separated page numbers or ranges, e.g. ``'1,3-5'``.
        Pass ``None`` to indicate all pages.

    Returns
    -------
    set of int or None
        Set of 1-based page numbers to include, or ``None`` if ``spec`` is ``None``.
    """
    if spec is None:
        return None
    pages: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-", 1)
            pages.update(range(int(a), int(b) + 1))
        else:
            pages.add(int(part))
    return pages


if __name__ == "__main__":
    main()

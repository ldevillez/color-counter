from dataclasses import dataclass

from rich.console import Console
from rich.table import Table
from rich.text import Text

from .analyzer import ColorData


@dataclass
class PageResult:
    """Color analysis result for a single PDF page.

    Attributes
    ----------
    page_number : int
        1-based page index.
    color_data : ColorData
        Color frequency data for this page.
    """

    page_number: int
    color_data: ColorData


class Reporter:
    """Format and display color analysis results using Rich.

    Parameters
    ----------
    console : rich.console.Console, optional
        Console instance to write output to. A default Console is created if
        not provided.
    """

    def __init__(self, console: Console | None = None):
        self.console = console or Console()

    def print_page(self, result: PageResult, top_n: int = 10) -> None:
        """Print a Rich table of the most frequent chromatic colors for one page.

        Parameters
        ----------
        result : PageResult
            Analysis result for the page to display.
        top_n : int, optional
            Number of top colors to include in the table. Default is 10.
        """
        top = result.color_data.top_n(top_n)
        table = Table(
            title=f"Page {result.page_number} — top {len(top.colors)} colors "
            f"({result.color_data.total_pixels:,} pixels, "
            f"{len(result.color_data.colors):,} unique)",
            show_header=True,
        )
        table.add_column("Swatch", justify="center", width=7)
        table.add_column("Hex", style="bold")
        table.add_column("RGB", justify="right")
        table.add_column("Pixels", justify="right")
        table.add_column("Coverage", justify="right")

        for color, count, freq in zip(top.colors, top.counts, top.frequencies):
            r, g, b = int(color[0]), int(color[1]), int(color[2])
            hex_str = f"#{r:02X}{g:02X}{b:02X}"
            swatch = Text("██████")
            swatch.stylize(f"#{r:02X}{g:02X}{b:02X}")
            table.add_row(
                swatch,
                hex_str,
                f"({r}, {g}, {b})",
                f"{count:,}",
                f"{freq:.1%}",
            )

        self.console.print(table)
        self.console.print()

    def print_gray_page(self, result: PageResult, top_n: int = 10) -> None:
        """Print a Rich table of the most frequent gray colors for one page.

        Does nothing if ``result.color_data`` contains no colors.

        Parameters
        ----------
        result : PageResult
            Analysis result containing gray color data for the page.
        top_n : int, optional
            Number of top colors to include in the table. Default is 10.
        """
        top = result.color_data.top_n(top_n)
        if len(top.colors) == 0:
            return
        table = Table(
            title=f"Page {result.page_number} — gray colors (top {len(top.colors)})",
            show_header=True,
            header_style="dim",
            border_style="dim",
        )
        table.add_column("Swatch", justify="center", width=7)
        table.add_column("Hex", style="dim bold")
        table.add_column("RGB", justify="right")
        table.add_column("Pixels", justify="right")
        table.add_column("Coverage", justify="right")

        for color, count, freq in zip(top.colors, top.counts, top.frequencies):
            r, g, b = int(color[0]), int(color[1]), int(color[2])
            hex_str = f"#{r:02X}{g:02X}{b:02X}"
            swatch = Text("██████")
            swatch.stylize(f"#{r:02X}{g:02X}{b:02X}")
            table.add_row(
                swatch, hex_str, f"({r}, {g}, {b})", f"{count:,}", f"{freq:.1%}"
            )

        self.console.print(table)
        self.console.print()

    def print_total(self, color_data: ColorData, n_pages: int, top_n: int = 10) -> None:
        """Print a Rich summary table of the top chromatic colors across all pages.

        Parameters
        ----------
        color_data : ColorData
            Merged color data aggregated from all pages.
        n_pages : int
            Number of pages included in the aggregation (shown in the title).
        top_n : int, optional
            Number of top colors to include in the table. Default is 10.
        """
        total_px = color_data.total_pixels
        top = color_data.top_n(top_n)
        table = Table(
            title=f"Total — top {len(top.colors)} colors across {n_pages} page(s) "
            f"({total_px:,} pixels, {len(color_data.colors):,} unique)",
            show_header=True,
            title_style="bold",
            border_style="bright_white",
        )
        table.add_column("Swatch", justify="center", width=7)
        table.add_column("Hex", style="bold")
        table.add_column("RGB", justify="right")
        table.add_column("Pixels", justify="right")
        table.add_column("Coverage", justify="right")

        for color, count, freq in zip(top.colors, top.counts, top.frequencies):
            r, g, b = int(color[0]), int(color[1]), int(color[2])
            hex_str = f"#{r:02X}{g:02X}{b:02X}"
            swatch = Text("██████")
            swatch.stylize(f"#{r:02X}{g:02X}{b:02X}")
            table.add_row(
                swatch,
                hex_str,
                f"({r}, {g}, {b})",
                f"{count:,}",
                f"{freq:.1%}",
            )

        self.console.rule("[bold]Total Summary")
        self.console.print(table)
        self.console.print()

    def print_gray_total(
        self, color_data: ColorData, n_pages: int, top_n: int = 10
    ) -> None:
        """Print a Rich summary table of the top gray colors across all pages.

        Does nothing if ``color_data`` contains no colors.

        Parameters
        ----------
        color_data : ColorData
            Merged gray color data aggregated from all pages.
        n_pages : int
            Number of pages included in the aggregation (shown in the title).
        top_n : int, optional
            Number of top colors to include in the table. Default is 10.
        """
        if len(color_data.colors) == 0:
            return
        total_px = color_data.total_pixels
        top = color_data.top_n(top_n)
        table = Table(
            title=f"Gray total — top {len(top.colors)} across {n_pages} page(s) "
            f"({total_px:,} pixels, {len(color_data.colors):,} unique)",
            show_header=True,
            header_style="dim",
            border_style="dim",
        )
        table.add_column("Swatch", justify="center", width=7)
        table.add_column("Hex", style="dim bold")
        table.add_column("RGB", justify="right")
        table.add_column("Pixels", justify="right")
        table.add_column("Coverage", justify="right")

        for color, count, freq in zip(top.colors, top.counts, top.frequencies):
            r, g, b = int(color[0]), int(color[1]), int(color[2])
            hex_str = f"#{r:02X}{g:02X}{b:02X}"
            swatch = Text("██████")
            swatch.stylize(f"#{r:02X}{g:02X}{b:02X}")
            table.add_row(
                swatch, hex_str, f"({r}, {g}, {b})", f"{count:,}", f"{freq:.1%}"
            )

        self.console.rule("[dim]Gray Summary")
        self.console.print(table)
        self.console.print()

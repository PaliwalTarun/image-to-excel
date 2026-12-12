"""Generate synthetic table images for evaluating img2table in Phase 0."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont


def _load_font(size: int) -> ImageFont.ImageFont:
    for candidate in ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def make_bordered_table(output_path: Path) -> None:
    """Create a clean bordered table PNG."""
    width, height = 960, 420
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    font_header = _load_font(22)
    font_cell = _load_font(20)

    rows = [
        ["Item", "Category", "Qty", "Unit Price", "Total"],
        ["USB-C Cable", "Hardware", "3", "$12.00", "$36.00"],
        ["Notebook A4", "Stationery", "5", "$4.50", "$22.50"],
        ["Wireless Mouse", "Hardware", "2", "$25.00", "$50.00"],
        ["Desk Lamp", "Office", "1", "$38.00", "$38.00"],
    ]

    col_x = [40, 260, 460, 580, 740, 910]
    row_h = 64
    top = 45

    for r_idx, row in enumerate(rows):
        y0 = top + r_idx * row_h
        y1 = y0 + row_h
        if r_idx == 0:
            draw.rectangle([col_x[0], y0, col_x[-1], y1], fill="#EAEFF5")
        for c_idx, cell in enumerate(row):
            x0, x1 = col_x[c_idx], col_x[c_idx + 1]
            draw.rectangle([x0, y0, x1, y1], outline="#222222", width=2)
            font = font_header if r_idx == 0 else font_cell
            draw.text((x0 + 14, y0 + 18), cell, fill="#111111", font=font)

    img.save(output_path)


def make_borderless_table(output_path: Path) -> None:
    """Create a table with no visible grid lines (whitespace separated)."""
    width, height = 960, 400
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    font_header = _load_font(22)
    font_cell = _load_font(20)

    rows = [
        ["Date", "Description", "Department", "Amount"],
        ["2026-01-05", "Cloud Storage", "Engineering", "$120.00"],
        ["2026-01-12", "Team Lunch", "Operations", "$84.50"],
        ["2026-01-19", "Domain Renewal", "Infra", "$18.00"],
        ["2026-01-27", "Printer Ink", "Admin", "$42.00"],
    ]

    col_x = [60, 250, 510, 750]
    row_h = 62
    top = 45

    for r_idx, row in enumerate(rows):
        y = top + r_idx * row_h
        font = font_header if r_idx == 0 else font_cell
        for c_idx, cell in enumerate(row):
            draw.text((col_x[c_idx], y), cell, fill="#111111", font=font)

    img.save(output_path)


def make_tilted_noisy_table(output_path: Path) -> None:
    """Create a slightly tilted and softly blurred bordered table."""
    temp = output_path.with_name("_tmp_bordered.png")
    make_bordered_table(temp)
    with Image.open(temp) as base:
        rotated = base.rotate(1.8, expand=True, fillcolor="white")
        blurred = rotated.filter(ImageFilter.GaussianBlur(radius=0.6))
        blurred.save(output_path)
    temp.unlink(missing_ok=True)


def main() -> None:
    samples_dir = Path(__file__).resolve().parent / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    make_bordered_table(samples_dir / "sample_bordered.png")
    make_borderless_table(samples_dir / "sample_borderless.png")
    make_tilted_noisy_table(samples_dir / "sample_tilted_noisy.png")
    print(f"Generated 3 sample images in {samples_dir}")


if __name__ == "__main__":
    main()

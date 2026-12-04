from __future__ import annotations

import argparse
import math
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import mpmath as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin


WIDTH = 3600
HEIGHT = 2400
DPI = 300
DPS = 50

BG = "#F5F7FA"
PANEL_BG = "#FFFFFF"
INK = "#172033"
MUTED = "#596579"
GRID = "#D9E0EA"
AXIS = "#68758A"
ZETA_COLOR = "#1769AA"
DERIV_COLOR = "#D65F24"
ASYMPTOTE_COLOR = "#14866D"
POLE_COLOR = "#B43A4A"
POINT_FILL = "#FFFFFF"

F_TITLE = ImageFont.load_default(size=76)
F_SUBTITLE = ImageFont.load_default(size=36)
F_PANEL = ImageFont.load_default(size=52)
F_AXIS = ImageFont.load_default(size=34)
F_TICK = ImageFont.load_default(size=30)
F_NOTE = ImageFont.load_default(size=30)
F_SMALL = ImageFont.load_default(size=26)


def text_size(draw: ImageDraw.ImageDraw, text: str, used_font: ImageFont.FreeTypeFont) -> tuple[int, int]:
    box = draw.textbbox((0, 0), text, font=used_font)
    return box[2] - box[0], box[3] - box[1]


def draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    fill: str,
    width: int,
    dash: int = 28,
    gap: int = 18,
) -> None:
    x1, y1 = start
    x2, y2 = end
    length = math.hypot(x2 - x1, y2 - y1)
    if length == 0:
        return
    ux = (x2 - x1) / length
    uy = (y2 - y1) / length
    cursor = 0.0
    while cursor < length:
        seg_end = min(cursor + dash, length)
        draw.line(
            (
                x1 + ux * cursor,
                y1 + uy * cursor,
                x1 + ux * seg_end,
                y1 + uy * seg_end,
            ),
            fill=fill,
            width=width,
        )
        cursor += dash + gap


def format_tick(value: float) -> str:
    if abs(value) >= 1000 and float(value).is_integer():
        return f"{value:,.0f}".replace(",", " ")
    if value == 0:
        return "0"
    return bound_text(value)


def bound_text(value: float) -> str:
    return str(float(value)).removesuffix(".0")


def endpoint_label(function_name: str, x: float, y: float) -> str:
    return f"{function_name}({bound_text(x)}) ~= {y:.8g}"


def linear_transform(v: float, vmin: float, vmax: float) -> float:
    span = vmax - vmin
    if math.isinf(span):
        return (v / 2 - vmin / 2) / (vmax / 2 - vmin / 2)
    return (v - vmin) / span


def symlog_transform(v: float, linthresh: float) -> float:
    if not (math.isfinite(linthresh) and linthresh > 0):
        raise ValueError("Use a positive finite linear threshold.")
    av = abs(v)
    if av <= linthresh:
        transformed = av / linthresh
    else:
        transformed = 1.0 + (math.log10(av) - math.log10(linthresh))
    return math.copysign(transformed, v)


def map_point(
    x: float,
    y: float,
    plot_box: tuple[int, int, int, int],
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    y_transform,
) -> tuple[float, float]:
    left, top, right, bottom = plot_box
    tx = linear_transform(x, xlim[0], xlim[1])
    ty_min = y_transform(ylim[0])
    ty_max = y_transform(ylim[1])
    ty = linear_transform(y_transform(y), ty_min, ty_max)
    return left + tx * (right - left), bottom - ty * (bottom - top)


def draw_label_box(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    *,
    used_font: ImageFont.FreeTypeFont,
    foreground: str,
    background: str = "#FFFFFF",
    anchor: str = "la",
) -> None:
    x, y = xy
    tw, th = text_size(draw, text, used_font)
    pad_x, pad_y = 18, 10
    if anchor == "ra":
        box = (x - tw - 2 * pad_x, y - th // 2 - pad_y, x, y + th // 2 + pad_y)
        text_xy = (x - pad_x, y)
        text_anchor = "rm"
    else:
        box = (x, y - th // 2 - pad_y, x + tw + 2 * pad_x, y + th // 2 + pad_y)
        text_xy = (x + pad_x, y)
        text_anchor = "lm"
    draw.rounded_rectangle(box, radius=14, fill=background, outline="#D7DEE8", width=2)
    draw.text(text_xy, text, font=used_font, fill=foreground, anchor=text_anchor)


def draw_panel(
    draw: ImageDraw.ImageDraw,
    *,
    panel_box: tuple[int, int, int, int],
    panel_title: str,
    panel_caption: str,
    xs: np.ndarray,
    ys: np.ndarray,
    curve_color: str,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    xticks: list[float],
    yticks: list[float],
    horizontal_asymptote: float,
    horizontal_label: str,
    function_name: str,
    y_transform=lambda value: value,
    y_scale_note: str | None = None,
) -> None:
    if xs.ndim != 1 or xs.shape != ys.shape or xs.size < 2:
        raise ValueError("A panel needs at least two matching x and y samples.")
    if not (xs[0] > 1 and np.all(xs[1:] > xs[:-1])):
        raise ValueError("Sample positions must increase strictly to the right of s = 1.")
    if not all(math.isfinite(v) for v in (*xlim, *ylim)) or not (xlim[0] < xlim[1] and ylim[0] < ylim[1]):
        raise ValueError("Axis limits must be finite and increasing.")
    if not (xlim[0] <= 1 <= xlim[1] and ylim[0] <= horizontal_asymptote <= ylim[1]):
        raise ValueError("Axis limits must include the pole and the horizontal asymptote.")
    if not (xlim[0] <= xs[0] and xs[-1] <= xlim[1] and ylim[0] <= ys.min() <= ys.max() <= ylim[1]):
        raise ValueError(f"Adjust the axis limits to include all samples of {function_name}(s).")
    px1, py1, px2, py2 = panel_box
    draw.rounded_rectangle(panel_box, radius=24, fill=PANEL_BG, outline="#D7DEE8", width=3)

    title_y = py1 + 54
    draw.text((px1 + 54, title_y), panel_title, font=F_PANEL, fill=INK, anchor="lm")
    title_width, _ = text_size(draw, panel_title, F_PANEL)
    draw.text((px1 + 74 + title_width, title_y + 2), panel_caption, font=F_NOTE, fill=MUTED, anchor="lm")
    if y_scale_note:
        note_w, _ = text_size(draw, y_scale_note, F_SMALL)
        draw.rounded_rectangle(
            (px2 - note_w - 82, py1 + 29, px2 - 34, py1 + 81),
            radius=18,
            fill="#EEF3F8",
        )
        draw.text((px2 - 58, title_y), y_scale_note, font=F_SMALL, fill=MUTED, anchor="rm")

    plot_box = (px1 + 230, py1 + 145, px2 - 90, py2 - 135)
    left, top, right, bottom = plot_box

    for tick in xticks:
        if not xlim[0] <= tick <= xlim[1]:
            continue
        x, _ = map_point(tick, ylim[0], plot_box, xlim, ylim, y_transform)
        draw.line((x, top, x, bottom), fill=GRID, width=2)
        draw.line((x, bottom, x, bottom + 14), fill=AXIS, width=4)
        draw.text((x, bottom + 28), format_tick(tick), font=F_TICK, fill=MUTED, anchor="ma")

    for tick in yticks:
        if not ylim[0] <= tick <= ylim[1]:
            continue
        _, y = map_point(xlim[0], tick, plot_box, xlim, ylim, y_transform)
        draw.line((left, y, right, y), fill=GRID, width=2)
        draw.line((left - 14, y, left, y), fill=AXIS, width=4)
        draw.text((left - 28, y), format_tick(tick), font=F_TICK, fill=MUTED, anchor="rm")

    draw.line((left, bottom, right, bottom), fill=AXIS, width=4)
    draw.line((left, top, left, bottom), fill=AXIS, width=4)
    draw.text(((left + right) / 2, py2 - 44), "Real argument s", font=F_AXIS, fill=INK, anchor="mm")
    draw.text((px1 + 56, top - 30), "Value", font=F_AXIS, fill=INK, anchor="lm")

    pole_x, _ = map_point(1.0, ylim[0], plot_box, xlim, ylim, y_transform)
    draw_dashed_line(
        draw,
        (pole_x, top),
        (pole_x, bottom),
        fill=POLE_COLOR,
        width=6,
        dash=30,
        gap=20,
    )

    _, asym_y = map_point(xlim[0], horizontal_asymptote, plot_box, xlim, ylim, y_transform)
    draw_dashed_line(
        draw,
        (left, asym_y),
        (right, asym_y),
        fill=ASYMPTOTE_COLOR,
        width=6,
        dash=30,
        gap=20,
    )

    points = [
        map_point(float(x), float(y), plot_box, xlim, ylim, y_transform)
        for x, y in zip(xs, ys)
    ]
    draw.line(points, fill=curve_color, width=10, joint="curve")

    for x, y in (points[0], points[-1]):
        draw.ellipse((x - 10, y - 10, x + 10, y + 10), fill=POINT_FILL, outline=curve_color, width=6)

    curve_key_x = right - 520
    curve_key_y = top + 54
    draw.line((curve_key_x, curve_key_y, curve_key_x + 100, curve_key_y), fill=curve_color, width=10)
    draw.text((curve_key_x + 120, curve_key_y), f"{function_name}(s)", font=F_NOTE, fill=INK, anchor="lm")

    draw_label_box(
        draw,
        (int(pole_x), top - 34),
        "s = 1  (pole)",
        used_font=F_SMALL,
        foreground=POLE_COLOR,
    )
    asym_label_y = asym_y + 66 if asym_y < (top + bottom) / 2 else asym_y - 66
    draw_label_box(
        draw,
        (int(left + 0.74 * (right - left)), int(asym_label_y)),
        horizontal_label,
        used_font=F_SMALL,
        foreground=ASYMPTOTE_COLOR,
        anchor="ra",
    )

    first_x, first_y = points[0]
    last_x, last_y = points[-1]
    first_label = (int(first_x + 48), int(max(top + 32, min(bottom - 32, first_y))))
    last_offset = 68 if last_y < (top + bottom) / 2 else -68
    last_label = (int(last_x - 42), int(last_y + last_offset))
    draw.line([(first_x + 10, first_y), first_label], fill=curve_color, width=2)
    draw.line([(last_x - 8, last_y + math.copysign(8, last_offset)), last_label], fill=curve_color, width=2)
    draw_label_box(
        draw,
        first_label,
        endpoint_label(function_name, xs[0], ys[0]),
        used_font=F_SMALL,
        foreground=curve_color,
    )
    draw_label_box(
        draw,
        last_label,
        endpoint_label(function_name, xs[-1], ys[-1]),
        used_font=F_SMALL,
        foreground=curve_color,
        anchor="ra",
    )


def make_grid(start: float, end: float, linear_count: int = 1800, geometric_count: int = 1800) -> np.ndarray:
    if not (1 < start < end and math.isfinite(end)):
        raise ValueError("Use finite sampling bounds with 1 < start < end.")
    linear = np.linspace(start, end, linear_count)
    geometric = 1.0 + np.geomspace(start - 1.0, end - 1.0, geometric_count)
    samples = np.concatenate([linear, geometric, [start, end]])
    return np.unique(np.clip(samples, start, end))


def evaluate(xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xs = np.asarray(xs)
    if xs.ndim != 1 or np.iscomplexobj(xs):
        raise ValueError("Use a one-dimensional sequence of real samples.")
    zeta_values: list[float] = []
    derivative_values: list[float] = []
    with mp.workdps(DPS):
        for x in xs:
            sample = float(x)
            if not (math.isfinite(sample) and sample > 1):
                raise ValueError("Use finite real samples greater than 1.")
            xx = mp.mpf(sample)
            zeta_values.append(float(mp.zeta(xx)))
            derivative_values.append(float(mp.zeta(xx, derivative=1)))
    return np.asarray(zeta_values), np.asarray(derivative_values)


def render(
    *,
    output_dir: Path,
    view: str,
    title: str,
    scale_caption: str,
    xs: np.ndarray,
    zeta_values: np.ndarray,
    derivative_values: np.ndarray,
    xlim: tuple[float, float],
    xticks: list[float],
    zeta_ylim: tuple[float, float],
    zeta_yticks: list[float],
    derivative_ylim: tuple[float, float],
    derivative_yticks: list[float],
    derivative_transform=lambda value: value,
    derivative_scale_note: str | None = None,
) -> Path:
    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(image)

    draw_panel(
        draw,
        panel_box=(120, 300, WIDTH - 120, 1260),
        panel_title="zeta(s)",
        panel_caption="Zeta function",
        xs=xs,
        ys=zeta_values,
        curve_color=ZETA_COLOR,
        xlim=xlim,
        ylim=zeta_ylim,
        xticks=xticks,
        yticks=zeta_yticks,
        horizontal_asymptote=1.0,
        horizontal_label="y = 1  (horizontal asymptote)",
        function_name="zeta",
    )

    draw_panel(
        draw,
        panel_box=(120, 1320, WIDTH - 120, 2280),
        panel_title="zeta'(s)",
        panel_caption="First derivative",
        xs=xs,
        ys=derivative_values,
        curve_color=DERIV_COLOR,
        xlim=xlim,
        ylim=derivative_ylim,
        xticks=xticks,
        yticks=derivative_yticks,
        horizontal_asymptote=0.0,
        horizontal_label="y = 0  (horizontal asymptote)",
        function_name="zeta'",
        y_transform=derivative_transform,
        y_scale_note=derivative_scale_note,
    )

    start, end = bound_text(xs[0]), bound_text(xs[-1])
    domain = f"{start} <= s <= {end}"
    subtitle = f"{domain}    |    {DPS} decimal digits    |    {scale_caption}"
    draw.text((180, 112), title, font=F_TITLE, fill=INK, anchor="lm")
    draw.text((180, 202), subtitle, font=F_SUBTITLE, fill=MUTED, anchor="lm")

    output_path = output_dir / f"zeta-{view}-s-{start}-to-{end}.png"
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("Title", title)
    metadata.add_text(
        "Numerical method",
        f"mpmath {mp.__version__}, mp.dps={DPS}, zeta(s)=mp.zeta(s), zeta'(s)=mp.zeta(s, derivative=1)",
    )
    metadata.add_text("Curve domain", f"{domain}, real s")
    image.save(output_path, "PNG", dpi=(DPI, DPI), pnginfo=metadata, compress_level=7)
    return output_path


@mp.workdps(DPS)
def draw_views(output_dir: Path, staging_dir: Path) -> None:
    assert abs(mp.zeta(2) - mp.pi**2 / 6) < mp.mpf("1e-48")
    known_zeta_prime_2 = mp.mpf("-0.9375482543158437537025740945678649778979")
    assert abs(mp.zeta(2, derivative=1) - known_zeta_prime_2) < mp.mpf("1e-40")

    main_xs = make_grid(1.02, 10.0)
    main_zeta, main_derivative = evaluate(main_xs)
    zoom_xs = make_grid(1.1, 5.0)
    zoom_zeta, zoom_derivative = evaluate(zoom_xs)

    main_path = render(
        output_dir=staging_dir,
        view="main",
        title="The zeta function and its real derivative",
        scale_caption="Both vertical axes are linear",
        xs=main_xs,
        zeta_values=main_zeta,
        derivative_values=main_derivative,
        xlim=(0.96, main_xs[-1]),
        xticks=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        zeta_ylim=(0.45, 52.5),
        zeta_yticks=[1, 10, 20, 30, 40, 50],
        derivative_ylim=(-2600.0, 100.0),
        derivative_yticks=[-2500, -2000, -1500, -1000, -500, 0],
    )

    linthresh = 0.01
    zoom_path = render(
        output_dir=staging_dir,
        view="zoom",
        title="A closer look at the zeta function",
        scale_caption="Linear zeta axis and symmetric log derivative axis",
        xs=zoom_xs,
        zeta_values=zoom_zeta,
        derivative_values=zoom_derivative,
        xlim=(0.96, zoom_xs[-1]),
        xticks=[1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5],
        zeta_ylim=(0.72, 11.1),
        zeta_yticks=[1, 2, 4, 6, 8, 10],
        derivative_ylim=(-110.0, 0.003),
        derivative_yticks=[-100, -10, -1, -0.1, -0.01, 0],
        derivative_transform=lambda value: symlog_transform(value, linthresh),
        derivative_scale_note=f"Symmetric log axis (linear threshold {linthresh:g})",
    )

    main_target = output_dir / main_path.name
    zoom_target = output_dir / zoom_path.name
    for destination in (main_target, zoom_target):
        if destination.exists() and not destination.is_symlink() and not destination.is_file():
            raise OSError(f"Cannot replace non-file destination: {destination}")

    backup = staging_dir / "previous-main"
    had_main = main_target.is_symlink() or main_target.exists()
    if had_main:
        shutil.copy2(main_target, backup, follow_symlinks=False)
    new_main = main_path.stat()
    main_path.replace(main_target)
    try:
        zoom_path.replace(zoom_target)
    except OSError:
        # Restore only the file this run installed.
        if main_target.exists() and os.path.samestat(new_main, main_target.lstat()):
            if had_main:
                backup.replace(main_target)
            else:
                main_target.unlink()
        raise

    for destination in (main_target, zoom_target):
        print(f"Created: {destination}")
    print(f"Main points: {len(main_xs)}; zoom points: {len(zoom_xs)}")
    print(f"ζ(2) = {mp.nstr(mp.zeta(2), 25)}")
    print(f"ζ′(2) = {mp.nstr(mp.zeta(2, derivative=1), 25)}")
    print(f"ζ(10) = {mp.nstr(mp.zeta(10), 25)}")
    print(f"ζ′(10) = {mp.nstr(mp.zeta(10, derivative=1), 25)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Draw two real-axis views of the zeta function and its derivative.")
    parser.add_argument("--output-dir", default="outputs", help="PNG destination (default: ./outputs)")
    args = parser.parse_args()
    if not args.output_dir:
        parser.error("--output-dir requires a nonempty path")
    output_dir = Path(args.output_dir)
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output_dir) as staging_dir:
            draw_views(output_dir, Path(staging_dir))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="backslashreplace")
    main()

"""Render the privacy-blurred demo video (MP4, or GIF fallback).

Frames are streamed straight into the encoder: no image history is kept, and
every preview frame is Gaussian-blurred before it is drawn.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any, Iterable

import cv2
import matplotlib

matplotlib.use("Agg")  # headless rendering
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import animation  # noqa: E402

from config import BLUR_SIGMA, FOCUS_THRESHOLD, OUTPUT_FPS, PLOT_WINDOW_SEC  # noqa: E402

_FOCUS_COLOR = "#2e9e4f"
_IDLE_COLOR = "#c0392b"
_DPI = 100


def _make_writer(path: Path, fps: int) -> tuple[Path, animation.AbstractMovieWriter]:
    """Pick FFmpeg for .mp4 when available; otherwise fall back to a Pillow GIF."""
    if path.suffix.lower() == ".gif":
        return path, animation.PillowWriter(fps=fps)
    if animation.writers.is_available("ffmpeg"):
        if path.suffix.lower() != ".mp4":
            path = path.with_suffix(".mp4")
        writer = animation.FFMpegWriter(
            fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p"]
        )
        return path, writer
    fallback = path.with_suffix(".gif")
    print(f"[visualize] ffmpeg not found; falling back to GIF: {fallback}")
    return fallback, animation.PillowWriter(fps=fps)


def _fmt_time(t: float) -> str:
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


def render_demo(
    records: Iterable[dict[str, Any]],
    output_path: str | Path,
    fps: int = OUTPUT_FPS,
) -> Path:
    """Render the 2-panel demo and return the path actually written.

    Each record needs: ``timestamp`` (s), ``preview_frame`` (RGB uint8),
    ``raw_prob`` and ``smoothed_prob`` (floats in [0, 1]).
    """
    it = iter(records)
    try:
        first = next(it)  # pulled before any file is created
    except StopIteration:
        raise ValueError("No frames to render (video empty or unreadable).") from None

    out_path, writer = _make_writer(Path(output_path), fps)

    fig, (ax_img, ax_plot) = plt.subplots(
        2, 1, figsize=(8, 9), gridspec_kw={"height_ratios": [3, 2]}
    )
    completed = False
    try:
        # Top panel: blurred frame + overlays.
        blurred0 = cv2.GaussianBlur(first["preview_frame"], (0, 0), BLUR_SIGMA)
        im = ax_img.imshow(blurred0)
        ax_img.axis("off")
        time_txt = ax_img.text(
            0.02, 0.97, "", transform=ax_img.transAxes, va="top", ha="left",
            color="white", fontsize=12, family="monospace",
            bbox=dict(facecolor="black", alpha=0.6, boxstyle="round,pad=0.3"),
        )
        badge = ax_img.text(
            0.98, 0.97, "", transform=ax_img.transAxes, va="top", ha="right",
            color="white", fontsize=13, fontweight="bold",
        )

        # Bottom panel: scrolling probabilities.
        (line_raw,) = ax_plot.plot([], [], linestyle="--", color="gray",
                                   label="Raw emission P(focused | x)")
        (line_smooth,) = ax_plot.plot([], [], linestyle="-", color=_FOCUS_COLOR,
                                      linewidth=2, label="HMM-smoothed P(Focused)")
        ax_plot.axhline(FOCUS_THRESHOLD, color="black", alpha=0.15, linewidth=1)
        ax_plot.set_ylim(0.0, 1.0)
        ax_plot.set_xlim(0.0, PLOT_WINDOW_SEC)
        ax_plot.set_xlabel("Time (s)")
        ax_plot.set_ylabel("Probability")
        ax_plot.grid(alpha=0.25)
        ax_plot.legend(loc="upper left", fontsize=9)
        fig.tight_layout()

        ts: deque[float] = deque()
        raw: deque[float] = deque()
        smooth: deque[float] = deque()

        def draw(rec: dict[str, Any]) -> None:
            t = float(rec["timestamp"])
            im.set_data(cv2.GaussianBlur(rec["preview_frame"], (0, 0), BLUR_SIGMA))
            time_txt.set_text(_fmt_time(t))

            focused = rec["smoothed_prob"] >= FOCUS_THRESHOLD
            badge.set_text("FOCUS" if focused else "IDLE")
            badge.set_bbox(dict(
                facecolor=_FOCUS_COLOR if focused else _IDLE_COLOR,
                alpha=0.9, boxstyle="round,pad=0.4", edgecolor="none",
            ))

            ts.append(t)
            raw.append(float(rec["raw_prob"]))
            smooth.append(float(rec["smoothed_prob"]))
            while ts and ts[0] < t - PLOT_WINDOW_SEC:
                ts.popleft(); raw.popleft(); smooth.popleft()

            line_raw.set_data(list(ts), list(raw))
            line_smooth.set_data(list(ts), list(smooth))
            if t <= PLOT_WINDOW_SEC:
                ax_plot.set_xlim(0.0, PLOT_WINDOW_SEC)
            else:
                ax_plot.set_xlim(t - PLOT_WINDOW_SEC, t)

        with writer.saving(fig, str(out_path), dpi=_DPI):
            draw(first)
            writer.grab_frame()
            for rec in it:
                draw(rec)
                writer.grab_frame()
        completed = True
        return out_path
    finally:
        plt.close(fig)
        if not completed:
            try:  # don't leave a truncated/corrupt file behind
                out_path.unlink(missing_ok=True)
            except OSError:
                pass

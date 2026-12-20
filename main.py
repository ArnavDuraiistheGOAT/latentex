"""CLI entry point for the Active Focus Classifier prototype.

  python main.py --mock
  python main.py --video study.mp4 --output output_demo.mp4
"""
from __future__ import annotations

import argparse
import sys
from contextlib import closing
from typing import Any, Callable, Iterator, NamedTuple

import cv2
import numpy as np

from config import (
    ABSENT_FOCUS_PROB,
    DEFAULT_BIAS,
    DEFAULT_WEIGHTS,
    FOCUS_THRESHOLD,
    HMM_INITIAL_BELIEF,
    HMM_TRANSITION_MATRIX,
    MOCK_FRAME_HEIGHT,
    MOCK_FRAME_WIDTH,
    MOCK_SEED,
    SAMPLE_INTERVAL_SEC,
)
from extractors import build_desk_roi_mask
from visualize import render_demo


# --------------------------------------------------------------------------------
# Math backend selection
# --------------------------------------------------------------------------------
class MathBackend(NamedTuple):
    motion_energy: Callable[..., float]
    head_pose_angle: Callable[..., float]
    emission: Callable[..., float]
    hmm_step: Callable[..., np.ndarray]


class MathNotImplemented(RuntimeError):
    """Raised when a math_core stub is hit; carries the function name."""

    def __init__(self, func_name: str) -> None:
        super().__init__(func_name)
        self.func_name = func_name


def _call(name: str, fn: Callable[..., Any], *args: Any) -> Any:
    try:
        return fn(*args)
    except NotImplementedError as exc:
        raise MathNotImplemented(name) from exc


# --- Safe placeholder math, used ONLY by --mock (math_core.py is never touched) ------
def _mock_motion_energy(flow_vectors: np.ndarray, roi_mask: np.ndarray) -> float:
    mags = np.linalg.norm(flow_vectors[roi_mask], axis=-1)
    return float(mags.mean()) if mags.size else 0.0


def _mock_head_pose_angle(nose: np.ndarray, left_shoulder: np.ndarray,
                          right_shoulder: np.ndarray) -> float:
    mid = (left_shoulder[:2] + right_shoulder[:2]) / 2.0
    return float(np.arctan2(nose[0] - mid[0], mid[1] - nose[1]))


def _mock_emission(features: np.ndarray, weights: np.ndarray, bias: float) -> float:
    z = float(np.clip(np.dot(features, weights) + bias, -50.0, 50.0))
    return float(1.0 / (1.0 + np.exp(-z)))


def _mock_hmm_step(prev_belief: np.ndarray, transition_matrix: np.ndarray,
                   emission_probs: np.ndarray) -> np.ndarray:
    predicted = prev_belief @ transition_matrix
    posterior = predicted * emission_probs
    total = posterior.sum()
    return posterior / total if total > 0 else predicted / predicted.sum()


def build_backend(mock: bool) -> MathBackend:
    if mock:
        return MathBackend(_mock_motion_energy, _mock_head_pose_angle,
                           _mock_emission, _mock_hmm_step)
    import math_core  # your implementations

    return MathBackend(
        math_core.compute_motion_energy,
        math_core.compute_head_pose_angle,
        math_core.emission_probability,
        math_core.hmm_forward_step,
    )


# --------------------------------------------------------------------------------
# Synthetic data for --mock
# --------------------------------------------------------------------------------
_MOCK_SCHEDULE = (("focused", 30), ("idle", 15), ("focused", 25), ("idle", 20))


def _synthetic_preview(h: int, w: int, nose: np.ndarray | None, t: float) -> np.ndarray:
    """Tiny fake scene (RGB uint8) so the blur/overlay is visible in the demo."""
    ys = np.linspace(200, 120, h, dtype=np.uint8)[:, None, None]
    img = np.repeat(np.repeat(ys, w, axis=1), 3, axis=2).copy()
    img[..., 2] = np.clip(img[..., 2].astype(int) + 30, 0, 255).astype(np.uint8)
    cv2.rectangle(img, (0, h // 2), (w, h), (120, 85, 50), -1)  # desk
    if nose is not None:
        cx, cy = int(nose[0] * w), int(nose[1] * h)
        cv2.rectangle(img, (int(w * 0.30), int(h * 0.70)), (int(w * 0.70), h),
                      (60, 90, 160), -1)                          # torso
        cv2.circle(img, (cx, cy), int(h * 0.12), (230, 190, 160), -1)  # head
    cv2.circle(img, (int(w * (0.1 + 0.8 * ((t * 0.03) % 1.0))), int(h * 0.15)),
               int(h * 0.05), (255, 240, 150), -1)                # drifting "sun"
    return img


def mock_frames() -> Iterator[dict[str, Any]]:
    """Synthetic per-frame dicts with the same schema as extractors.iter_frame_features."""
    rng = np.random.default_rng(MOCK_SEED)
    h, w = MOCK_FRAME_HEIGHT, MOCK_FRAME_WIDTH
    roi = build_desk_roi_mask(h, w)
    n_roi = int(roi.sum())
    i = 0
    for state, count in _MOCK_SCHEDULE:
        focused = state == "focused"
        for _ in range(count):
            t = i * SAMPLE_INTERVAL_SEC
            flow = rng.normal(0.0, 0.15, (h, w, 2)).astype(np.float32)
            flow[roi] = rng.normal(0.0, 1.1 if focused else 0.2, (n_roi, 2))

            present = focused or bool(rng.random() > 0.35)  # idle: sometimes leaves
            if present:
                if focused:
                    nx, ny = 0.5 + rng.normal(0, 0.02), 0.45 + rng.normal(0, 0.02)
                else:
                    side = rng.choice([-1.0, 1.0])
                    nx, ny = 0.5 + side * rng.uniform(0.10, 0.20), 0.40 + rng.normal(0, 0.02)
                nose = np.array([nx, ny, 0.95], dtype=np.float32)
                l_sh = np.array([0.62, 0.70, 0.90], dtype=np.float32)  # subject's left = image right
                r_sh = np.array([0.38, 0.70, 0.90], dtype=np.float32)
            else:
                nose = l_sh = r_sh = None

            yield {
                "timestamp": t,
                "flow_vectors": flow,
                "desk_roi_mask": roi,
                "nose": nose,
                "left_shoulder": l_sh,
                "right_shoulder": r_sh,
                "person_present": present,
                "preview_frame": _synthetic_preview(h, w, nose, t),
            }
            i += 1


# --------------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------------
def run_pipeline(frames: Iterator[dict[str, Any]], backend: MathBackend) -> Iterator[dict[str, Any]]:
    """Per frame: motion -> head pose -> emission -> HMM forward step."""
    belief = HMM_INITIAL_BELIEF.copy()
    for rec in frames:
        motion = _call("compute_motion_energy", backend.motion_energy,
                       rec["flow_vectors"], rec["desk_roi_mask"])

        if rec["person_present"]:
            angle = _call("compute_head_pose_angle", backend.head_pose_angle,
                          rec["nose"], rec["left_shoulder"], rec["right_shoulder"])
            features = np.array([motion, abs(angle)], dtype=np.float64)
            raw_p = float(_call("emission_probability", backend.emission,
                                features, DEFAULT_WEIGHTS, DEFAULT_BIAS))
        else:
            raw_p = ABSENT_FOCUS_PROB  # graceful handling of missing detections

        # [P(x|Focused), P(x|Idle)] approximated as [p, 1-p] (equal priors).
        emission_probs = np.array([raw_p, 1.0 - raw_p], dtype=np.float64)
        belief = np.asarray(_call("hmm_forward_step", backend.hmm_step,
                                  belief, HMM_TRANSITION_MATRIX, emission_probs))

        yield {
            "timestamp": rec["timestamp"],
            "preview_frame": rec["preview_frame"],
            "raw_prob": raw_p,
            "smoothed_prob": float(belief[0]),
        }


def _tally(records: Iterator[dict[str, Any]], stats: dict[str, int]) -> Iterator[dict[str, Any]]:
    for r in records:
        stats["frames"] += 1
        stats["focused"] += int(r["smoothed_prob"] >= FOCUS_THRESHOLD)
        yield r


# --------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Latent Active Focus Classifier prototype")
    p.add_argument("--video", type=str, help="Path to input video (required unless --mock)")
    p.add_argument("--mock", action="store_true",
                   help="Use synthetic frames and placeholder math from main.py")
    p.add_argument("--output", type=str, default="output_demo.mp4",
                   help="Output path (.mp4; falls back to .gif without ffmpeg)")
    args = p.parse_args(argv)
    if not args.mock and not args.video:
        p.error("--video is required unless --mock is given")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    backend = build_backend(args.mock)

    if args.mock:
        frames = mock_frames()
        print("[main] MOCK mode: synthetic frames + placeholder math (math_core.py untouched).")
    else:
        from extractors import iter_frame_features
        frames = iter_frame_features(args.video, include_preview=True)
        print(f"[main] Processing {args.video} with math_core.py ...")

    stats = {"frames": 0, "focused": 0}
    try:
        with closing(frames):
            records = _tally(run_pipeline(frames, backend), stats)
            out_path = render_demo(records, args.output)
    except MathNotImplemented as exc:
        print(
            f"\n[main] Next step: implement `{exc.func_name}` in math_core.py "
            f"(it still raises NotImplementedError).\n"
            f"       Or run `python main.py --mock` to verify the pipeline first.",
            file=sys.stderr,
        )
        return 2
    except (FileNotFoundError, ValueError) as exc:
        print(f"[main] Error: {exc}", file=sys.stderr)
        return 1

    pct = 100.0 * stats["focused"] / max(1, stats["frames"])
    print(f"[main] Done: {stats['frames']} frames, {pct:.0f}% classified Focus.")
    print(f"[main] Saved demo to {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

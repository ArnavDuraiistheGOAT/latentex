"""Video reader + per-frame feature extraction.

Privacy: raw frames are never written to disk. Only the previous *grayscale*
sampled frame is retained (required for optical flow); everything else is
discarded each iteration.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

from config import (
    DEFAULT_ROI,
    FALLBACK_FPS,
    FARNEBACK_PARAMS,
    FRAME_WIDTH,
    POSE_MIN_DETECTION_CONFIDENCE,
    POSE_MODEL_COMPLEXITY,
    SAMPLE_INTERVAL_SEC,
)


def build_desk_roi_mask(
    height: int,
    width: int,
    roi: tuple[float, float, float, float] = DEFAULT_ROI,
) -> np.ndarray:
    """Return a boolean ``(H, W)`` mask; ``roi`` is (x0, y0, x1, y1) as fractions."""
    x0, y0, x1, y1 = roi
    mask = np.zeros((height, width), dtype=bool)
    mask[int(round(y0 * height)):int(round(y1 * height)),
         int(round(x0 * width)):int(round(x1 * width))] = True
    return mask


def _resize_to_width(frame: np.ndarray, width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    new_h = max(1, int(round(h * width / w)))
    return cv2.resize(frame, (width, new_h), interpolation=cv2.INTER_AREA)


def _landmark_to_array(landmark: Any) -> np.ndarray:
    return np.array([landmark.x, landmark.y, landmark.visibility], dtype=np.float32)


def iter_frame_features(
    video_path: str | Path,
    sample_interval_sec: float = SAMPLE_INTERVAL_SEC,
    frame_width: int = FRAME_WIDTH,
    include_preview: bool = False,
) -> Iterator[dict[str, Any]]:
    """Yield one feature dict per sampled frame.

    Keys: ``timestamp`` (float, sec), ``flow_vectors`` (H, W, 2) float32,
    ``desk_roi_mask`` (H, W) bool, ``nose`` / ``left_shoulder`` /
    ``right_shoulder`` ((3,) float32 or None), ``person_present`` (bool).
    If ``include_preview`` is True, also ``preview_frame``: the *current*
    resized RGB uint8 frame (ephemeral; callers must blur it before display
    and must not retain it).

    The first sampled frame has no predecessor, so its flow is all zeros.
    """
    import mediapipe as mp  # lazy: lets --mock run even without a working mediapipe

    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video not found: {path}")

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"OpenCV could not open video: {path}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or not math.isfinite(fps) or fps <= 0:
            fps = FALLBACK_FPS
        step = max(1, int(round(fps * sample_interval_sec)))

        mp_pose = mp.solutions.pose
        pose_idx = mp_pose.PoseLandmark

        with mp_pose.Pose(
            static_image_mode=True,  # samples are seconds apart; tracking is unreliable
            model_complexity=POSE_MODEL_COMPLEXITY,
            enable_segmentation=False,
            min_detection_confidence=POSE_MIN_DETECTION_CONFIDENCE,
        ) as pose:
            prev_gray: np.ndarray | None = None
            roi_mask: np.ndarray | None = None
            frame_idx = 0

            while True:
                if not cap.grab():
                    break
                if frame_idx % step == 0:
                    ok, frame_bgr = cap.retrieve()
                    if ok and frame_bgr is not None:
                        frame_bgr = _resize_to_width(frame_bgr, frame_width)
                        h, w = frame_bgr.shape[:2]
                        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
                        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

                        if roi_mask is None or roi_mask.shape != (h, w):
                            roi_mask = build_desk_roi_mask(h, w)

                        if prev_gray is None or prev_gray.shape != gray.shape:
                            flow = np.zeros((h, w, 2), dtype=np.float32)
                        else:
                            flow = cv2.calcOpticalFlowFarneback(
                                prev_gray, gray, None, **FARNEBACK_PARAMS
                            ).astype(np.float32, copy=False)

                        results = pose.process(rgb)
                        if results.pose_landmarks is not None:
                            lms = results.pose_landmarks.landmark
                            nose = _landmark_to_array(lms[pose_idx.NOSE])
                            l_sh = _landmark_to_array(lms[pose_idx.LEFT_SHOULDER])
                            r_sh = _landmark_to_array(lms[pose_idx.RIGHT_SHOULDER])
                            present = True
                        else:
                            nose = l_sh = r_sh = None
                            present = False

                        record: dict[str, Any] = {
                            "timestamp": frame_idx / fps,
                            "flow_vectors": flow,
                            "desk_roi_mask": roi_mask,
                            "nose": nose,
                            "left_shoulder": l_sh,
                            "right_shoulder": r_sh,
                            "person_present": present,
                        }
                        if include_preview:
                            record["preview_frame"] = rgb

                        prev_gray = gray
                        yield record
                frame_idx += 1
    finally:
        cap.release()

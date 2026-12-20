"""Central constants for the Latent Active Focus Classifier prototype."""
from __future__ import annotations

import numpy as np

# --- Sampling / preprocessing -------------------------------------------------
SAMPLE_INTERVAL_SEC: float = 1.0      # take 1 frame every N seconds of video
FRAME_WIDTH: int = 640                # resize width (aspect ratio preserved)
FALLBACK_FPS: float = 30.0            # used if the container reports no FPS

# Region of interest as fractions of the frame: (x0, y0, x1, y1).
# Default = lower 50% of the frame (the "desk").
DEFAULT_ROI: tuple[float, float, float, float] = (0.0, 0.5, 1.0, 1.0)

# --- Optical flow (cv2.calcOpticalFlowFarneback) --------------------------------
FARNEBACK_PARAMS: dict = dict(
    pyr_scale=0.5,
    levels=3,
    winsize=15,
    iterations=3,
    poly_n=5,
    poly_sigma=1.2,
    flags=0,
)

# --- MediaPipe Pose --------------------------------------------------------------
POSE_MODEL_COMPLEXITY: int = 0              # 0 = fastest, best for on-device
POSE_MIN_DETECTION_CONFIDENCE: float = 0.5

# --- HMM -------------------------------------------------------------------------
# State order everywhere: index 0 = Focused, index 1 = Idle.
# T[i, j] = P(state_j at t+1 | state_i at t); each row sums to 1.
HMM_TRANSITION_MATRIX: np.ndarray = np.array(
    [[0.95, 0.05],
     [0.10, 0.90]],
    dtype=np.float64,
)
HMM_INITIAL_BELIEF: np.ndarray = np.array([0.5, 0.5], dtype=np.float64)

# --- Emission model (dummy logistic-regression parameters) ---------------------------
# Feature order: [motion_energy, abs(head_pose_angle)]
DEFAULT_WEIGHTS: np.ndarray = np.array([2.0, -4.0], dtype=np.float64)
DEFAULT_BIAS: float = -1.0

# P(focused | features) used when no person is detected in a frame.
ABSENT_FOCUS_PROB: float = 0.05

# --- Visualization ----------------------------------------------------------------
OUTPUT_FPS: int = 4              # one sampled frame -> one video frame
BLUR_SIGMA: float = 25.0         # heavy Gaussian blur for privacy
PLOT_WINDOW_SEC: float = 60.0    # width of the scrolling plot window
FOCUS_THRESHOLD: float = 0.5     # P(Focused) >= threshold -> "Focus" badge

# --- Mock mode ---------------------------------------------------------------------
MOCK_FRAME_WIDTH: int = 320
MOCK_FRAME_HEIGHT: int = 180
MOCK_SEED: int = 7


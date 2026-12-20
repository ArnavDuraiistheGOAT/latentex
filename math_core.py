"""Math core for the Active Focus Classifier.

``main.py`` (non --mock mode) calls these in this order:
motion energy -> head pose angle -> emission probability -> HMM forward step.
"""
from __future__ import annotations

import numpy as np

# Keeps probabilities strictly inside (0, 1) so downstream products never hit 0.
_PROB_EPS = 1e-6
# exp() overflows near |z| ~ 709; clipping far below that loses nothing useful.
_LOGIT_CLIP = 50.0


def compute_motion_energy(flow_vectors: np.ndarray, roi_mask: np.ndarray) -> float:
    """Average optical-flow magnitude inside the region of interest.

    Parameters
    ----------
    flow_vectors : np.ndarray
        Dense optical flow, shape ``(H, W, 2)``, dtype ``float32``. Channel 0 is
        horizontal displacement (dx) and channel 1 is vertical displacement (dy),
        in pixels, between two sampled frames.
    roi_mask : np.ndarray
        Boolean mask, shape ``(H, W)``; ``True`` marks pixels inside the ROI
        (by default the lower 50% of the frame, i.e. the desk).

    Returns
    -------
    float
        Scalar >= 0: mean motion magnitude over ROI pixels (pixels per sample
        interval). Must return 0.0 if the mask selects no pixels.
    """
    mask = np.asarray(roi_mask, dtype=bool)
    if mask.shape != flow_vectors.shape[:2]:
        raise ValueError(
            f"roi_mask shape {mask.shape} does not match flow shape {flow_vectors.shape[:2]}"
        )
    if not mask.any():
        return 0.0

    vectors = flow_vectors[mask].astype(np.float64)       # (N, 2)
    magnitudes = np.linalg.norm(vectors, axis=-1)         # sqrt(dx^2 + dy^2) per pixel
    magnitudes = magnitudes[np.isfinite(magnitudes)]      # ignore any NaN/inf pixels
    if magnitudes.size == 0:
        return 0.0
    return float(magnitudes.mean())


def compute_head_pose_angle(
    nose: np.ndarray,
    left_shoulder: np.ndarray,
    right_shoulder: np.ndarray,
) -> float:
    """Head tilt / offset angle relative to the shoulder line.

    Parameters
    ----------
    nose, left_shoulder, right_shoulder : np.ndarray
        Each shape ``(3,)`` as ``(x, y, visibility)``. ``x`` and ``y`` are
        normalized to ``[0, 1]`` (origin top-left, y grows downward);
        ``visibility`` is in ``[0, 1]``.

    Returns
    -------
    float
        Signed angle in radians describing the head's offset/tilt. The exact
        definition (and sign convention) is yours to choose. ``main.py``
        takes ``abs()`` of this value when it builds the feature vector.

    Notes
    -----
    Definition used here: the angle of the shoulder-midpoint -> nose vector,
    measured from straight up. 0 means the nose is directly above the midpoint;
    positive means it is shifted toward larger x (image right); values past
    pi/2 mean the nose has dropped below the shoulder line (slumped / head down).
    Because it is an angle (a ratio of offsets), it does not depend on how far
    the person sits from the camera. ``visibility`` is not used.
    """
    nose_xy = np.asarray(nose, dtype=np.float64)[:2]
    mid_xy = (np.asarray(left_shoulder, dtype=np.float64)[:2]
              + np.asarray(right_shoulder, dtype=np.float64)[:2]) / 2.0

    dx = nose_xy[0] - mid_xy[0]
    dy_up = mid_xy[1] - nose_xy[1]   # image y grows downward, so flip it: up is positive
    return float(np.arctan2(dx, dy_up))


def emission_probability(features: np.ndarray, weights: np.ndarray, bias: float) -> float:
    """Probability of being focused given the feature vector, P(focused | features).

    Parameters
    ----------
    features : np.ndarray
        Shape ``(D,)``. In the default pipeline ``D = 2`` and the order is
        ``[motion_energy, abs(head_pose_angle)]``.
    weights : np.ndarray
        Shape ``(D,)``, model weights.
    bias : float
        Scalar model bias.

    Returns
    -------
    float
        Probability strictly inside ``(0.0, 1.0)``.
    """
    x = np.asarray(features, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if x.shape != w.shape:
        raise ValueError(f"features {x.shape} and weights {w.shape} must have the same shape")

    z = float(np.dot(w, x) + bias)                       # linear score (logit)
    z = float(np.clip(z, -_LOGIT_CLIP, _LOGIT_CLIP))     # avoid exp overflow
    p = 1.0 / (1.0 + np.exp(-z))                         # logistic sigmoid
    return float(np.clip(p, _PROB_EPS, 1.0 - _PROB_EPS))


def hmm_forward_step(
    prev_belief: np.ndarray,
    transition_matrix: np.ndarray,
    emission_probs: np.ndarray,
) -> np.ndarray:
    """One forward-algorithm (filtering) update for the 2-state HMM.

    Parameters
    ----------
    prev_belief : np.ndarray
        Shape ``(2,)``: ``[P(Focused), P(Idle)]`` at the previous step; sums to 1.0.
    transition_matrix : np.ndarray
        Shape ``(2, 2)`` with ``T[i, j] = P(state_j at t | state_i at t-1)``.
        Each row sums to 1.0.
    emission_probs : np.ndarray
        Shape ``(2,)``: ``[P(x | Focused), P(x | Idle)]`` for the current
        observation ``x``.

    Returns
    -------
    np.ndarray
        Shape ``(2,)``: updated, normalized belief ``[P(Focused), P(Idle)]``
        summing to 1.0.
    """
    belief = np.asarray(prev_belief, dtype=np.float64)
    T = np.asarray(transition_matrix, dtype=np.float64)
    emit = np.asarray(emission_probs, dtype=np.float64)

    # Predict: row vector @ T gives predicted[j] = sum_i belief[i] * T[i, j].
    predicted = belief @ T
    # Correct: weight each state by how well it explains the observation.
    posterior = predicted * emit

    total = posterior.sum()
    if not np.isfinite(total) or total <= 0.0:
        # Observation was impossible under both states; fall back to the prediction.
        return predicted / predicted.sum()
    return posterior / total

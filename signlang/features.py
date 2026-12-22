"""Landmark feature extraction shared by training and live inference.

One feature vector per video frame, produced by MediaPipe (hand + pose tasks).
The same function is used when extracting training data from video files and
when serving a live webcam stream, so the model never sees a feature
distribution it was not trained on.

Layout of the 156-dim vector (see FEATURE_LAYOUT):
    0:22    upper body pose in shoulder frame (7 points x 3) + present flag
    22:86   left hand, wrist-relative, hand-scaled (21 x 3) + present flag
    86:150  right hand, same encoding (21 x 3) + present flag
    150:156 left wrist + right wrist in shoulder frame (2 x 3)
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

FEATURE_DIM = 156
FEATURE_VERSION = 1

# MediaPipe pose landmark indices kept as body context.
_POSE_IDX = (0, 11, 12, 13, 14, 15, 16)  # nose, shoulders, elbows, wrists
_POSE_L_WRIST, _POSE_R_WRIST = 15, 16

# Silence MediaPipe's verbose C++ logging before importing it.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("GRPC_VERBOSITY", "ERROR")

_HAND_TIP = 9  # middle finger MCP, used as the hand-size reference


def _norm_hand(points: np.ndarray) -> np.ndarray:
    """Wrist-relative, scale-normalised 21x3 hand landmarks."""
    pts = points.astype(np.float32).reshape(21, 3)
    wrist = pts[0]
    centred = pts - wrist
    scale = float(np.linalg.norm(centred[_HAND_TIP]))
    if not np.isfinite(scale) or scale < 1e-4:
        scale = 1e-4
    return centred / scale


def _norm_body(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Body-frame coordinates: origin at shoulder midpoint, unit = shoulder width."""
    pts = points.astype(np.float32).reshape(-1, 3)
    mid = (pts[1] + pts[2]) / 2.0  # indices 11 and 12 inside _POSE_IDX
    scale = float(np.linalg.norm(pts[1] - pts[2]))
    if not np.isfinite(scale) or scale < 1e-4:
        scale = 1e-4
    return (pts - mid) / scale, mid, scale


@dataclass
class FrameLandmarks:
    """Raw landmark arrays for a single frame (None when not detected)."""

    left: np.ndarray | None = None
    right: np.ndarray | None = None
    pose: np.ndarray | None = None


def build_feature_vector(lm: FrameLandmarks) -> np.ndarray:
    vec = np.zeros(FEATURE_DIM, dtype=np.float32)
    if lm.pose is not None and len(lm.pose) >= 17:
        body, mid, scale = _norm_body(np.asarray(lm.pose)[list(_POSE_IDX)])
        vec[0:21] = body.reshape(-1)
        vec[21] = 1.0
        if lm.left is not None:
            vec[150:153] = (np.asarray(lm.left)[0] - mid) / scale
        if lm.right is not None:
            vec[153:156] = (np.asarray(lm.right)[0] - mid) / scale
    if lm.left is not None:
        vec[22:85] = _norm_hand(lm.left).reshape(-1)
        vec[85] = 1.0
    if lm.right is not None:
        vec[86:149] = _norm_hand(lm.right).reshape(-1)
        vec[149] = 1.0
    return vec


def hands_only(vec: np.ndarray) -> np.ndarray:
    """Project a 156-dim vector onto the 128-dim hand-only view (Arabic model)."""
    return np.asarray(vec[22:150], dtype=np.float32)


class LandmarkExtractor:
    """Wraps MediaPipe hand + pose landmarkers in VIDEO running mode."""

    def __init__(self, model_dir: str | None = None, num_hands: int = 2):
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        if model_dir is None:
            model_dir = os.path.join(os.path.dirname(__file__), "..", "models", "mp")
        hand_path = os.path.join(model_dir, "hand_landmarker.task")
        pose_path = os.path.join(model_dir, "pose_landmarker_lite.task")
        for p in (hand_path, pose_path):
            if not os.path.exists(p):
                raise FileNotFoundError(
                    f"MediaPipe model missing: {p}. Run scripts/download_models.py"
                )

        self._hand = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=hand_path),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=num_hands,
                min_hand_detection_confidence=0.3,
                min_hand_presence_confidence=0.3,
                min_tracking_confidence=0.3,
            )
        )
        self._pose = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=pose_path),
                running_mode=vision.RunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=0.3,
                min_pose_presence_confidence=0.3,
                min_tracking_confidence=0.3,
            )
        )
        self._ts = 0

    def close(self) -> None:
        for obj in (self._hand, self._pose):
            try:
                obj.close()
            except Exception:
                pass

    def extract(self, rgb: np.ndarray, timestamp_ms: int | None = None) -> np.ndarray:
        """rgb: HxWx3 uint8 RGB frame. Returns the 156-dim feature vector."""
        import mediapipe as mp

        if timestamp_ms is None:
            timestamp_ms = self._ts + 33
        self._ts = timestamp_ms
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))

        hand_res = self._hand.detect_for_video(image, timestamp_ms)
        pose_res = self._pose.detect_for_video(image, timestamp_ms)

        lm = FrameLandmarks()
        if hand_res.hand_landmarks:
            for landmarks, handed in zip(hand_res.hand_landmarks, hand_res.handedness):
                pts = np.array([[p.x, p.y, p.z] for p in landmarks], dtype=np.float32)
                label = handed[0].category_name.lower() if handed else "right"
                if label.startswith("l"):
                    lm.left = pts if lm.left is None else lm.left
                else:
                    lm.right = pts if lm.right is None else lm.right
        if pose_res.pose_landmarks:
            lm.pose = np.array(
                [[p.x, p.y, p.z] for p in pose_res.pose_landmarks[0]], dtype=np.float32
            )
        return build_feature_vector(lm)


def extract_video(
    path: str, extractor: LandmarkExtractor, max_side: int = 480, stride: int = 1
) -> tuple[np.ndarray, float]:
    """Decode a video file into a (T, 156) feature matrix and its fps."""
    import cv2

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if not np.isfinite(fps) or fps <= 1 or fps > 120:
        fps = 30.0
    feats: list[np.ndarray] = []
    idx = 0
    step = max(1, int(round(1000.0 / fps)))
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride == 0:
            h, w = frame.shape[:2]
            scale = max_side / float(max(h, w))
            if scale < 1.0:
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            feats.append(extractor.extract(rgb, timestamp_ms=int(idx * step)))
        idx += 1
    cap.release()
    if not feats:
        return np.zeros((0, FEATURE_DIM), dtype=np.float32), fps
    return np.stack(feats).astype(np.float32), fps

from collections import deque
from pathlib import Path
import time

import cv2
import joblib
import numpy as np
import mediapipe as mp


HAND_SKELETON_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (17, 18), (18, 19), (19, 20) # Pinky
]


def fallback_skeleton_points(frame_w: int, frame_h: int) -> np.ndarray:
    # Default 21-point skeleton template shown when no hand is detected yet
    # Normalized (x, y) around center-right of frame
    rel = np.array([
        [0.55, 0.78], # 0 wrist
        [0.47, 0.70], [0.41, 0.62], [0.37, 0.54], [0.34, 0.47], # 1-4 thumb
        [0.48, 0.56], [0.46, 0.44], [0.45, 0.35], [0.44, 0.27], # 5-8 index
        [0.54, 0.55], [0.54, 0.42], [0.54, 0.32], [0.54, 0.23], # 9-12 middle
        [0.60, 0.56], [0.61, 0.44], [0.62, 0.35], [0.63, 0.27], # 13-16 ring
        [0.65, 0.59], [0.68, 0.49], [0.70, 0.41], [0.72, 0.34], # 17-20 pinky
    ], dtype=np.float32)
    pts = np.empty_like(rel)
    pts[:, 0] = rel[:, 0] * frame_w
    pts[:, 1] = rel[:, 1] * frame_h
    return pts


def draw_hand_skeleton(frame_bgr: np.ndarray, points_xy: np.ndarray, active: bool = True) -> np.ndarray:
    """Draw 21-point hand skeleton lines and joints onto frame_bgr."""
    pts = np.asarray(points_xy, dtype=np.float32)
    edge_color = (230, 230, 230) if active else (125, 125, 125)
    node_fill = (0, 0, 230) if active else (0, 0, 170)
    node_ring = (0, 0, 110) if active else (0, 0, 80)

    if len(pts) == 21:
        for i, j in HAND_SKELETON_EDGES:
            p1 = (int(round(pts[i, 0])), int(round(pts[i, 1])))
            p2 = (int(round(pts[j, 0])), int(round(pts[j, 1])))
            cv2.line(frame_bgr, p1, p2, edge_color, 2, cv2.LINE_AA)

    for x, y in pts:
        cx, cy = int(round(x)), int(round(y))
        cv2.circle(frame_bgr, (cx, cy), 5, node_fill, -1, cv2.LINE_AA)
        cv2.circle(frame_bgr, (cx, cy), 6, node_ring, 1, cv2.LINE_AA)

    return frame_bgr


def compute_geometric_features(points_xy: np.ndarray, feature_name: str = "spatial_sorted") -> np.ndarray:
    """Compute scale- and translation-normalized geometric features from (21, 2) points."""
    pts = np.asarray(points_xy, dtype=np.float32)
    if pts.shape != (21, 2):
        raise ValueError(f"Expected points of shape (21, 2), got {pts.shape}")

    centroid = pts.mean(axis=0, keepdims=True)
    centered = pts - centroid
    scale = np.sqrt((centered ** 2).sum(axis=1).mean())
    norm_pts = centered / (scale + 1e-6)

    parts = []
    if feature_name in ("pairwise_distances", "combined"):
        diff = norm_pts[:, None, :] - norm_pts[None, :, :]
        dists = np.linalg.norm(diff, axis=-1)
        iu = np.triu_indices(len(norm_pts), k=1)
        parts.append(np.sort(dists[iu]).astype(np.float32))

    if feature_name in ("spatial_sorted", "combined"):
        order = np.lexsort((norm_pts[:, 0], norm_pts[:, 1]))
        parts.append(norm_pts[order].reshape(-1).astype(np.float32))

    if not parts:
        raise ValueError(f"Unknown feature_name: {feature_name}")

    return np.concatenate(parts)[None, :]


class LiveASLPredictor:
    def __init__(
        self,
        model_or_path,
        smooth_window: int = 5,
        min_confidence: float = 0.0,
        use_nodes: bool = False,
        sat_candidates=(120, 140, 160, 180, 200),
        val_min=35,
        min_area=3,
        max_area_ratio=0.02,
    ):
        bundle = joblib.load(model_or_path) if isinstance(model_or_path, (str, Path)) else model_or_path
        if isinstance(bundle, dict):
            self.model = bundle["model"]
            self.feature_name = bundle.get("feature_name", "spatial_sorted")
        else:
            self.model = bundle
            self.feature_name = "spatial_sorted"

        self.min_confidence = float(min_confidence)
        self.use_nodes = bool(use_nodes)
        self.sat_candidates = sat_candidates
        self.val_min = np.uint8(val_min)
        self.min_area = int(min_area)
        self.max_area_ratio = float(max_area_ratio)
        self._history = deque(maxlen=max(1, int(smooth_window)))

        self._mp_hands = None
        if not self.use_nodes:
            self._mp_hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=1,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )

    def _detect_mediapipe_21(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        if self._mp_hands is None:
            return None
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self._mp_hands.process(rgb)
        if not res.multi_hand_landmarks:
            return None
        lms = res.multi_hand_landmarks[0].landmark
        pts = np.array([[lm.x * w, lm.y * h] for lm in lms], dtype=np.float32)
        return pts if pts.shape == (21, 2) else None

    def _detect_red_21(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        h, w = frame_bgr.shape[:2]
        max_area = max(100, int(self.max_area_ratio * h * w))
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

        for sat_min in self.sat_candidates:
            lo1 = np.array([0, sat_min, self.val_min], dtype=np.uint8)
            hi1 = np.array([10, 255, 255], dtype=np.uint8)
            lo2 = np.array([170, sat_min, self.val_min], dtype=np.uint8)
            hi2 = np.array([179, 255, 255], dtype=np.uint8)

            mask = cv2.bitwise_or(cv2.inRange(hsv, lo1, hi1), cv2.inRange(hsv, lo2, hi2))
            count, _, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
            if count - 1 < 21:
                continue

            areas = stats[1:, cv2.CC_STAT_AREA]
            valid_idx = np.flatnonzero((areas >= self.min_area) & (areas <= max_area)) + 1
            if len(valid_idx) == 21:
                pts = centroids[valid_idx].astype(np.float32)
                order = np.lexsort((pts[:, 0], pts[:, 1]))
                return pts[order]

        return None

    def predict_frame(self, frame_bgr: np.ndarray) -> dict:
        pts = self._detect_red_21(frame_bgr) if self.use_nodes else self._detect_mediapipe_21(frame_bgr)
        if pts is None:
            return {
                "ok": False,
                "label": None,
                "smoothed_label": self._history[-1] if self._history else None,
                "confidence": None,
                "points_xy": None,
            }

        feats = compute_geometric_features(pts, feature_name=self.feature_name)
        raw_label = str(self.model.predict(feats)[0])

        confidence = None
        if hasattr(self.model, "predict_proba"):
            confidence = float(np.max(self.model.predict_proba(feats)[0]))

        label = "?" if (confidence is not None and confidence < self.min_confidence) else raw_label
        self._history.append(label)
        hist_list = list(self._history)
        smoothed_label = max(set(hist_list), key=hist_list.count)

        return {
            "ok": True,
            "label": label,
            "smoothed_label": smoothed_label,
            "confidence": confidence,
            "points_xy": pts,
        }

    def close(self):
        if self._mp_hands is not None:
            self._mp_hands.close()


def run_camera_reader(
    model_or_path,
    camera_index: int = 0,
    smooth_window: int = 5,
    min_confidence: float = 0.0,
    use_nodes: bool = False,
):

    predictor = LiveASLPredictor(
        model_or_path,
        smooth_window=smooth_window,
        min_confidence=min_confidence,
        use_nodes=use_nodes,
    )

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        predictor.close()
        raise RuntimeError(f"Could not open camera {camera_index}")

    prev_t = time.perf_counter()
    fps = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            display = cv2.flip(frame, 1)
            h, w = display.shape[:2]

            now = time.perf_counter()
            dt = now - prev_t
            prev_t = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)

            result = predictor.predict_frame(display)

            if result["ok"] and result["points_xy"] is not None:
                # Active hand skeleton + live ASL prediction
                draw_hand_skeleton(display, result["points_xy"], active=True)
                pred_str = f"ASL Sign: {result['smoothed_label']}"
                if result["confidence"] is not None:
                    pred_str += f" ({result['confidence'] * 100:.1f}%)"
                status_color = (0, 255, 0)
            else:
                pred_str = "ASL Sign: -- (Show hand to camera)"
                status_color = (0, 180, 255)

            cv2.putText(display, pred_str, (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.0, status_color, 2, cv2.LINE_AA)
            cv2.putText(display, f"FPS: {fps:.1f}", (20, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(display, "Press 'q' or ESC to quit", (20, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 1, cv2.LINE_AA)

            cv2.imshow("ASL Live Skeleton Predictor", display)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                break
    finally:
        predictor.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_camera_reader("asl_model.joblib", camera_index=0)
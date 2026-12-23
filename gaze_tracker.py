from typing import Optional, Tuple
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np

from state_store import CalibrationData

# MediaPipe Face Landmarker の主要インデックス
LEFT_EYE_OUTER = 33
LEFT_EYE_INNER = 133
LEFT_EYE_TOP = 159
LEFT_EYE_BOTTOM = 145
LEFT_IRIS_CENTER = 468

RIGHT_EYE_INNER = 362
RIGHT_EYE_OUTER = 263
RIGHT_EYE_TOP = 386
RIGHT_EYE_BOTTOM = 374
RIGHT_IRIS_CENTER = 473


class GazeTracker:
    def __init__(self, model_path: str = "models/face_landmarker.task") -> None:
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)

    @staticmethod
    def _eye_ratio(landmarks, outer_idx: int, inner_idx: int, top_idx: int, bottom_idx: int, iris_idx: int) -> Tuple[float, float]:
        outer = landmarks[outer_idx]
        inner = landmarks[inner_idx]
        top = landmarks[top_idx]
        bottom = landmarks[bottom_idx]
        iris = landmarks[iris_idx]

        width = max(1e-5, abs(inner.x - outer.x))
        height = max(1e-5, abs(bottom.y - top.y))

        # 水平：左(-1)〜右(+1) 付近へ正規化
        min_x = min(outer.x, inner.x)
        rx = ((iris.x - min_x) / width) * 2.0 - 1.0

        # 垂直：上(-1)〜下(+1) 付近へ正規化
        ry = ((iris.y - top.y) / height) * 2.0 - 1.0
        return float(rx), float(ry)

    @staticmethod
    def _apply_calibration(vec: Tuple[float, float], calib: CalibrationData) -> Tuple[float, float]:
        if not calib.is_calibrated:
            return vec
        cx, cy = calib.centers["CENTER"]
        nx = calib.centers["E"][0] - cx
        px = cx - calib.centers["W"][0]
        py = calib.centers["S"][1] - cy
        ny = cy - calib.centers["N"][1]

        dx = vec[0] - cx
        dy = vec[1] - cy

        sx = dx / max(1e-4, nx if dx >= 0 else px)
        sy = dy / max(1e-4, py if dy >= 0 else ny)
        return float(np.clip(sx, -1.5, 1.5)), float(np.clip(sy, -1.5, 1.5))

    def process_bgr(
        self,
        frame_bgr: np.ndarray,
        calib: Optional[CalibrationData] = None,
        draw_debug: bool = True,
    ) -> Tuple[Optional[Tuple[float, float]], np.ndarray]:
        h, w, _ = frame_bgr.shape
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect(mp_image)

        if not result.face_landmarks:
            return None, frame_bgr

        lm = result.face_landmarks[0]
        lx, ly = self._eye_ratio(lm, LEFT_EYE_OUTER, LEFT_EYE_INNER, LEFT_EYE_TOP, LEFT_EYE_BOTTOM, LEFT_IRIS_CENTER)
        rx, ry = self._eye_ratio(lm, RIGHT_EYE_OUTER, RIGHT_EYE_INNER, RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM, RIGHT_IRIS_CENTER)

        raw_vec = ((lx + rx) * 0.5, (ly + ry) * 0.5)
        norm_vec = self._apply_calibration(raw_vec, calib) if calib else raw_vec

        if draw_debug:
            for idx in (LEFT_IRIS_CENTER, RIGHT_IRIS_CENTER):
                pt = (int(lm[idx].x * w), int(lm[idx].y * h))
                cv2.circle(frame_bgr, pt, 3, (0, 255, 0), -1)

            origin = (int(w * 0.5), int(h * 0.5))
            tip = (int(origin[0] + norm_vec[0] * 120), int(origin[1] + norm_vec[1] * 120))
            cv2.arrowedLine(frame_bgr, origin, tip, (0, 200, 255), 2)

        return norm_vec, frame_bgr

    def close(self) -> None:
        self.landmarker.close()

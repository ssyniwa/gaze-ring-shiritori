import math
from typing import Optional, Tuple
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np

from state_store import CalibrationData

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

NOSE_BRIDGE = 168


class GazeTracker:
    def __init__(self, model_path: str = "models/face_landmarker.task") -> None:
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.6,
            min_face_presence_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_good_vec: Tuple[float, float] = (0.0, 0.0)

    @staticmethod
    def _eye_ear(landmarks, outer_idx: int, inner_idx: int, top_idx: int, bottom_idx: int) -> float:
        outer = landmarks[outer_idx]
        inner = landmarks[inner_idx]
        top = landmarks[top_idx]
        bottom = landmarks[bottom_idx]
        width = max(1e-5, math.hypot(inner.x - outer.x, (inner.y - outer.y) * 0.5))
        height = abs(bottom.y - top.y)
        return height / width

    @staticmethod
    def _eye_ratio(landmarks, outer_idx: int, inner_idx: int, top_idx: int, bottom_idx: int, iris_idx: int) -> Tuple[float, float]:
        outer = landmarks[outer_idx]
        inner = landmarks[inner_idx]
        top = landmarks[top_idx]
        bottom = landmarks[bottom_idx]
        iris = landmarks[iris_idx]

        # 眼角ベクトルを基準に射影（頭部のロール傾きに強くする）
        vx = inner.x - outer.x
        vy = inner.y - outer.y
        eye_len = max(1e-5, math.hypot(vx, vy))
        ux, uy = vx / eye_len, vy / eye_len
        # 垂直軸（画面下向きを正）
        px, py = -uy, ux
        if py < 0:
            px, py = -px, -py

        dx = iris.x - outer.x
        dy = iris.y - outer.y
        along = dx * ux + dy * uy
        perp = dx * px + dy * py

        rx = (along / eye_len) * 2.0 - 1.0
        eye_h = max(1e-5, abs(bottom.y - top.y))
        ry = (perp / eye_h) * 2.0 - 1.0
        return float(rx), float(ry)

    @staticmethod
    def _head_pose_proxy(landmarks) -> Tuple[float, float]:
        """鼻根と両目尻の幾何比率から Yaw / Pitch の概算補正量を返す。"""
        nose = landmarks[NOSE_BRIDGE]
        l_out = landmarks[LEFT_EYE_OUTER]
        r_out = landmarks[RIGHT_EYE_OUTER]
        mid_x = 0.5 * (l_out.x + r_out.x)
        span = max(1e-4, abs(r_out.x - l_out.x))
        yaw_proxy = (nose.x - mid_x) / span

        mid_y = 0.5 * (l_out.y + r_out.y)
        pitch_proxy = (nose.y - mid_y) / span
        return float(yaw_proxy), float(pitch_proxy)

    @staticmethod
    def _apply_calibration(vec: Tuple[float, float], calib: CalibrationData) -> Tuple[float, float]:
        if not calib.is_calibrated:
            return vec
        cx, cy = calib.centers["CENTER"]
        dx = vec[0] - cx
        dy = vec[1] - cy

        # 軸ごとの最大偏位を算出し、等方スケーリングに近い形で正規化（斜め歪みを抑制）
        ex = max(0.04, abs(calib.centers["E"][0] - cx))
        wx = max(0.04, abs(cx - calib.centers["W"][0]))
        sy_down = max(0.04, abs(calib.centers["S"][1] - cy))
        ny_up = max(0.04, abs(cy - calib.centers["N"][1]))

        sx = dx / (ex if dx >= 0 else wx)
        sy = dy / (sy_down if dy >= 0 else ny_up)

        # 半径が過大になる外れ値をソフトクリップ
        r = math.hypot(sx, sy)
        if r > 1.4:
            scale = 1.4 / r
            sx *= scale
            sy *= scale
        return float(sx), float(sy)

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

        ear_l = self._eye_ear(lm, LEFT_EYE_OUTER, LEFT_EYE_INNER, LEFT_EYE_TOP, LEFT_EYE_BOTTOM)
        ear_r = self._eye_ear(lm, RIGHT_EYE_OUTER, RIGHT_EYE_INNER, RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM)
        # 瞬き・半目ゲート
        if min(ear_l, ear_r) < 0.16:
            if draw_debug:
                cv2.putText(frame_bgr, "BLINK / PAUSED", (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
            return self._last_good_vec, frame_bgr

        lx, ly = self._eye_ratio(lm, LEFT_EYE_OUTER, LEFT_EYE_INNER, LEFT_EYE_TOP, LEFT_EYE_BOTTOM, LEFT_IRIS_CENTER)
        rx, ry = self._eye_ratio(lm, RIGHT_EYE_OUTER, RIGHT_EYE_INNER, RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM, RIGHT_IRIS_CENTER)

        yaw_p, pitch_p = self._head_pose_proxy(lm)
        # 頭部向きの寄与を軽く差し引く（係数は環境に合わせて 0.25〜0.6 で調整）
        raw_vec = (
            0.5 * (lx + rx) - 0.35 * yaw_p,
            0.5 * (ly + ry) - 0.25 * pitch_p,
        )
        norm_vec = self._apply_calibration(raw_vec, calib) if calib else raw_vec
        self._last_good_vec = norm_vec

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

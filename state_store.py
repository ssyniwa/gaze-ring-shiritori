from dataclasses import dataclass, field
import threading
import time
from typing import Dict, List, Optional, Tuple
from ring_keyboard import RingKeyboardState
SECTOR_NAMES: Dict[int, str] = {
    0: "N",   # 上
    1: "NE",  # 右上
    2: "E",   # 右
    3: "SE",  # 右下
    4: "S",   # 下
    5: "SW",  # 左下
    6: "W",   # 左
    7: "NW",  # 左上
}

# 5点キャリブレーション（CENTER + N, E, S, W）から8点を補間する際の基準キー
CALIBRATION_TARGETS: List[str] = ["CENTER", "N", "E", "S", "W"]


@dataclass
class CalibrationData:
    samples: Dict[str, List[Tuple[float, float]]] = field(
        default_factory=lambda: {k: [] for k in CALIBRATION_TARGETS}
    )
    centers: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    is_calibrated: bool = False

    def add_sample(self, target: str, vec: Tuple[float, float]) -> None:
        if target in self.samples:
            self.samples[target].append(vec)

    def finalize(self) -> bool:
        for k in CALIBRATION_TARGETS:
            if not self.samples.get(k):
                return False
            arr_x = [p[0] for p in self.samples[k]]
            arr_y = [p[1] for p in self.samples[k]]
            self.centers[k] = (float(sum(arr_x) / len(arr_x)), float(sum(arr_y) / len(arr_y)))
        self.is_calibrated = True
        return True

    def reset(self) -> None:
        self.samples = {k: [] for k in CALIBRATION_TARGETS}
        self.centers = {}
        self.is_calibrated = False


@dataclass
class GazeConfig:
    deadzone_radius: float = 0.22      # 中央ニュートラル領域の閾値
    ema_alpha: float = 0.35            # 0.0..1.0（大きいほど追従速い・ノイズ増）
    dwell_seconds: float = 0.8         # 注視確定までの秒数
    cooldown_seconds: float = 0.4      # 確定後のクールダウン
    show_debug_overlay: bool = True
    use_mock_gaze: bool = False        # カメラ無し検証用


class SharedGazeState:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.config = GazeConfig()
        self.calibration = CalibrationData()

        self.face_detected: bool = False
        self.raw_vector: Tuple[float, float] = (0.0, 0.0)
        self.smoothed_vector: Tuple[float, float] = (0.0, 0.0)
        self.active_sector: Optional[int] = None  # 0..7 or None
        self.dwell_progress: float = 0.0          # 0.0..1.0
        self.last_confirmed_sector: Optional[int] = None
        self.confirm_count: int = 0
        self.history: List[str] = []
        self.fps: float = 0.0

        self._sector_start_ts: Optional[float] = None
        self._cooldown_until_ts: float = 0.0
        self._last_frame_ts: Optional[float] = None

        # キャリブレーション進行管理
        self.calib_active: bool = False
        self.calib_step_idx: int = 0
        self.calib_step_start_ts: Optional[float] = None
        self.ring = RingKeyboardState()
        self.last_submitted_word: Optional[str] = None
        self.submit_revision: int = 0
    def update_config(self, **kwargs) -> None:
        with self._lock:
            for k, v in kwargs.items():
                if hasattr(self.config, k):
                    setattr(self.config, k, v)

    def start_calibration(self) -> None:
        with self._lock:
            self.calibration.reset()
            self.calib_active = True
            self.calib_step_idx = 0
            self.calib_step_start_ts = time.monotonic()

    def cancel_calibration(self) -> None:
        with self._lock:
            self.calib_active = False
            self.calib_step_start_ts = None

    def update_gaze(self, vec: Tuple[float, float], face_detected: bool) -> None:
        now = time.monotonic()
        with self._lock:
            # FPS計算
            if self._last_frame_ts is not None:
                dt = now - self._last_frame_ts
                if dt > 1e-4:
                    inst_fps = 1.0 / dt
                    self.fps = 0.85 * self.fps + 0.15 * inst_fps if self.fps > 0 else inst_fps
            self._last_frame_ts = now

            self.face_detected = face_detected
            if not face_detected:
                self._sector_start_ts = None
                self.active_sector = None
                self.dwell_progress = 0.0
                return

            self.raw_vector = vec
            alpha = self.config.ema_alpha
            sx = alpha * vec[0] + (1.0 - alpha) * self.smoothed_vector[0]
            sy = alpha * vec[1] + (1.0 - alpha) * self.smoothed_vector[1]
            self.smoothed_vector = (sx, sy)

            # キャリブレーション中のサンプル収集（各ターゲット0.8秒以降〜2.0秒で自動進行）
            if self.calib_active and self.calib_step_start_ts is not None:
                elapsed = now - self.calib_step_start_ts
                target = CALIBRATION_TARGETS[self.calib_step_idx]
                if 0.4 <= elapsed <= 2.0:
                    self.calibration.add_sample(target, self.smoothed_vector)
                if elapsed >= 2.0:
                    self.calib_step_idx += 1
                    self.calib_step_start_ts = now
                    if self.calib_step_idx >= len(CALIBRATION_TARGETS):
                        self.calibration.finalize()
                        self.calib_active = False
                        self.calib_step_start_ts = None
                return

            # クールダウン中は確定ゲージをリセット
            if now < self._cooldown_until_ts:
                self.active_sector = None
                self.dwell_progress = 0.0
                self._sector_start_ts = None
                return

            eff_deadzone = (
                self.config.deadzone_radius * 0.82
                if self.active_sector is not None
                else self.config.deadzone_radius
            )
            sector = self._classify_sector(sx, sy, eff_deadzone)
            if sector is None:
                self.active_sector = None
                self.dwell_progress = 0.0
                self._sector_start_ts = None
                return

            if sector != self.active_sector:
                self.active_sector = sector
                self._sector_start_ts = now
                self.dwell_progress = 0.0
            else:
                assert self._sector_start_ts is not None
                progress = min(1.0, (now - self._sector_start_ts) / max(0.1, self.config.dwell_seconds))
                self.dwell_progress = progress
                if progress >= 1.0:
                    
                    action, submitted = self.ring.apply_sector(sector)
                    name = SECTOR_NAMES[sector]
                    self.last_confirmed_sector = sector
                    self.confirm_count += 1
                    self.history.append(f"{name}:{action} ({time.strftime('%H:%M:%S')})")
                    self.history = self.history[-20:]
                    if submitted is not None:
                        self.last_submitted_word = submitted
                        self.submit_revision += 1
                    self._cooldown_until_ts = now + self.config.cooldown_seconds
                    self._sector_start_ts = None
                    self.dwell_progress = 0.0
                    self.active_sector = None
    @staticmethod
    def _classify_sector(x: float, y: float, deadzone: float) -> Optional[int]:
        import math
        r = math.hypot(x, y)
        if r < deadzone:
            return None
        # 画面座標系: 右=+x, 下=+y -> 上(N)を0度として時計回りに8分割
        angle_deg = (math.degrees(math.atan2(y, x)) + 90.0) % 360.0
        return int((angle_deg + 22.5) // 45.0) % 8

    def snapshot(self) -> dict:
        now = time.monotonic()
        with self._lock:
            target = (
                CALIBRATION_TARGETS[self.calib_step_idx]
                if self.calib_active and self.calib_step_idx < len(CALIBRATION_TARGETS)
                else None
            )
            remain = (
                max(0.0, 2.0 - (time.monotonic() - self.calib_step_start_ts))
                if self.calib_active and self.calib_step_start_ts is not None
                else 0.0
            )
            return {
                "face_detected": self.face_detected,
                "raw_vector": self.raw_vector,
                "smoothed_vector": self.smoothed_vector,
                "active_sector": self.active_sector,
                "active_sector_name": SECTOR_NAMES.get(self.active_sector, "CENTER"),
                "dwell_progress": self.dwell_progress,
                "last_confirmed_sector": self.last_confirmed_sector,
                "confirm_count": self.confirm_count,
                "history": list(self.history),
                "fps": self.fps,
                "is_calibrated": self.calibration.is_calibrated,
                "calib_active": self.calib_active,
                "calib_target": target,
                "calib_remain": remain,
                "calib_centers": dict(self.calibration.centers),
                "in_cooldown": now < self._cooldown_until_ts,
                "ring_level": self.ring.level,
                "ring_breadcrumb": self.ring.breadcrumb(),
                "ring_sectors": self.ring.get_sectors(),
                "input_buffer": self.ring.input_buffer,
                "last_action": self.ring.last_action,
                "submitted_words": list(self.ring.submitted_words),
                "last_submitted_word": self.last_submitted_word,
                "submit_revision": self.submit_revision,
            }

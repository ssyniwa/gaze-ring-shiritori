from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Dict

from state_store import GazeConfig


@dataclass(frozen=True)
class TuningProfile:
    name: str
    description: str
    deadzone_radius: float
    ema_alpha: float
    dwell_seconds: float
    cooldown_seconds: float


PRESETS: Dict[str, TuningProfile] = {
    "Demo": TuningProfile(
        name="Demo",
        description="誤爆抑制優先（初見・カメラ距離が安定しない環境向け）",
        deadzone_radius=0.28,
        ema_alpha=0.25,
        dwell_seconds=1.0,
        cooldown_seconds=0.6,
    ),
    "Balanced": TuningProfile(
        name="Balanced",
        description="応答性と安定性のバランス（既定）",
        deadzone_radius=0.22,
        ema_alpha=0.35,
        dwell_seconds=0.8,
        cooldown_seconds=0.4,
    ),
    "Fast": TuningProfile(
        name="Fast",
        description="高速入力向け（キャリブレーション済み・熟練者向け）",
        deadzone_radius=0.18,
        ema_alpha=0.48,
        dwell_seconds=0.55,
        cooldown_seconds=0.25,
    ),
}


def apply_profile_to_config(config: GazeConfig, profile_name: str) -> None:
    profile = PRESETS.get(profile_name, PRESETS["Balanced"])
    config.deadzone_radius = profile.deadzone_radius
    config.ema_alpha = profile.ema_alpha
    config.dwell_seconds = profile.dwell_seconds
    config.cooldown_seconds = profile.cooldown_seconds


def save_custom_config(config: GazeConfig, path: str = "data/gaze_config.json") -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "deadzone_radius": config.deadzone_radius,
        "ema_alpha": config.ema_alpha,
        "dwell_seconds": config.dwell_seconds,
        "cooldown_seconds": config.cooldown_seconds,
        "show_debug_overlay": config.show_debug_overlay,
    }
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_custom_config(path: str = "data/gaze_config.json") -> dict:
    p = Path(path)
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def config_summary(config: GazeConfig) -> str:
    return json.dumps(asdict(config), ensure_ascii=False)

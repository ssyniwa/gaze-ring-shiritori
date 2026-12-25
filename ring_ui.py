import math
from typing import Dict, Optional
import html

def _polar_to_cartesian(cx: float, cy: float, r: float, angle_deg: float) -> tuple[float, float]:
    # 0度を上(N)とし、時計回りに増加
    rad = math.radians(angle_deg - 90.0)
    return cx + r * math.cos(rad), cy + r * math.sin(rad)


def _sector_path(cx: float, cy: float, r_inner: float, r_outer: float, start_deg: float, end_deg: float) -> str:
    x1, y1 = _polar_to_cartesian(cx, cy, r_outer, start_deg)
    x2, y2 = _polar_to_cartesian(cx, cy, r_outer, end_deg)
    x3, y3 = _polar_to_cartesian(cx, cy, r_inner, end_deg)
    x4, y4 = _polar_to_cartesian(cx, cy, r_inner, start_deg)
    large_arc = 1 if (end_deg - start_deg) > 180.0 else 0
    return (
        f"M {x1:.2f} {y1:.2f} "
        f"A {r_outer:.2f} {r_outer:.2f} 0 {large_arc} 1 {x2:.2f} {y2:.2f} "
        f"L {x3:.2f} {y3:.2f} "
        f"A {r_inner:.2f} {r_inner:.2f} 0 {large_arc} 0 {x4:.2f} {y4:.2f} Z"
    )


def render_ring_svg(
    sectors: Dict[int, str],
    active_sector: Optional[int],
    dwell_progress: float,
    center_label: str,
    breadcrumb: str,
    size: int = 440,
) -> str:
    cx = cy = size / 2.0
    r_inner = size * 0.19
    r_outer = size * 0.46
    r_text = (r_inner + r_outer) * 0.5

    paths = []
    for idx in range(8):
        start_deg = idx * 45.0 - 22.5
        end_deg = start_deg + 45.0
        d = _sector_path(cx, cy, r_inner, r_outer, start_deg, end_deg)

        is_active = active_sector == idx
        fill = "#1f6feb" if is_active else ("#262c36" if idx != 7 else "#3b2f2f")
        stroke = "#79c0ff" if is_active else "#484f58"
        stroke_w = 3.0 if is_active else 1.5

        paths.append(
            f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{stroke_w}" opacity="0.96"/>'
        )

        # ドウェル進捗の扇形オーバーレイ（アクティブセクターのみ）
        if is_active and dwell_progress > 0.0:
            prog_end = start_deg + 45.0 * min(1.0, max(0.0, dwell_progress))
            pd = _sector_path(cx, cy, r_inner + 3, r_outer - 3, start_deg, prog_end)
            paths.append(f'<path d="{pd}" fill="#58a6ff" opacity="0.38"/>')

        label = sectors.get(idx, "")
        is_empty = label == ""
        if is_active:
            fill = "#1f6feb"
        elif is_empty:
            fill = "#161b22"
        elif idx == 7:
            fill = "#3b2f2f"
        else:
            fill = "#262c36"
        
        safe_label = html.escape(label)
        safe_crumb = html.escape(breadcrumb)
        safe_center = html.escape(center_label)
        tx, ty = _polar_to_cartesian(cx, cy, r_text, idx * 45.0)
        font_size = 16 if len(label) <= 3 else 13
        paths.append(
            f'<text x="{tx:.1f}" y="{ty:.1f}" fill="#f0f6fc" font-size="{font_size}" '
            f'font-family="sans-serif" font-weight="700" text-anchor="middle" dominant-baseline="central">'
            f'{label}</text>'
        )

    # 中央デッドゾーン円
    center_circle = (
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r_inner - 4:.1f}" '
        f'fill="#161b22" stroke="#8b949e" stroke-width="2"/>'
    )

    # 中央プログレスリング
    r_gauge = r_inner - 11
    circumference = 2.0 * math.pi * r_gauge
    clamped = min(1.0, max(0.0, dwell_progress))
    dash_offset = circumference * (1.0 - clamped)
    gauge_circle = (
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r_gauge:.1f}" '
        f'fill="none" stroke="#3fb950" stroke-width="5" '
        f'stroke-dasharray="{circumference:.2f}" stroke-dashoffset="{dash_offset:.2f}" '
        f'transform="rotate(-90 {cx:.1f} {cy:.1f})" opacity="{0.95 if clamped > 0 else 0.15}"/>'
    )

    center_texts = (
        f'<text x="{cx:.1f}" y="{cy - 10:.1f}" fill="#7d8590" font-size="11" '
        f'font-family="monospace" text-anchor="middle">{breadcrumb}</text>'
        f'<text x="{cx:.1f}" y="{cy + 11:.1f}" fill="#f0f6fc" font-size="22" '
        f'font-family="sans-serif" font-weight="800" text-anchor="middle">{center_label}</text>'
        f'<text x="{cx:.1f}" y="{cy + 30:.1f}" fill="#3fb950" font-size="12" '
        f'font-family="monospace" text-anchor="middle">{int(clamped * 100)}%</text>'
    )

    return (
        f'<div style="display:flex;justify-content:center;align-items:center;">'
        f'<svg width="{size}" height="{size}" viewBox="0 0 {size} {size}">'
        f'{"".join(paths)}{center_circle}{gauge_circle}{center_texts}'
        f'</svg></div>'
    )

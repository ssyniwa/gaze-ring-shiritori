import av
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer

from gaze_tracker import GazeTracker
from state_store import SECTOR_NAMES, SharedGazeState

st.set_page_config(page_title="Phase 1: Gaze Foundation", layout="wide")


@st.cache_resource
def get_shared_state() -> SharedGazeState:
    return SharedGazeState()


@st.cache_resource
def get_tracker() -> GazeTracker:
    return GazeTracker(model_path="models/face_landmarker.task")


shared = get_shared_state()
tracker = get_tracker()


class GazeVideoProcessor(VideoProcessorBase):
    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        img = img[:, ::-1].copy()  # ミラー表示

        snap = shared.snapshot()
        vec, annotated = tracker.process_bgr(
            img,
            calib=shared.calibration,
            draw_debug=shared.config.show_debug_overlay,
        )
        if vec is None:
            shared.update_gaze((0.0, 0.0), face_detected=False)
        else:
            shared.update_gaze(vec, face_detected=True)

        return av.VideoFrame.from_ndarray(annotated, format="bgr24")


# サイドバー設定
with st.sidebar:
    st.header("視線パラメータ")
    deadzone = st.slider("デッドゾーン半径", 0.05, 0.60, shared.config.deadzone_radius, 0.01)
    ema_alpha = st.slider("EMA平滑化係数", 0.05, 0.90, shared.config.ema_alpha, 0.05)
    dwell_sec = st.slider("ドウェル確定秒数", 0.3, 2.0, shared.config.dwell_seconds, 0.1)
    cooldown_sec = st.slider("クールダウン秒数", 0.1, 1.5, shared.config.cooldown_seconds, 0.1)
    debug_overlay = st.checkbox("デバッグ重ね描き", value=shared.config.show_debug_overlay)
    use_mock = st.checkbox("モック視線入力（カメラ無し検証）", value=shared.config.use_mock_gaze)

    shared.update_config(
        deadzone_radius=deadzone,
        ema_alpha=ema_alpha,
        dwell_seconds=dwell_sec,
        cooldown_seconds=cooldown_sec,
        show_debug_overlay=debug_overlay,
        use_mock_gaze=use_mock,
    )

    st.divider()
    if st.button("5点キャリブレーション開始", type="primary"):
        shared.start_calibration()
    if st.button("キャリブレーション中止"):
        shared.cancel_calibration()

st.title("Phase 1: 視線基盤・8方向判定テスト")

col_cam, col_info = st.columns([1.2, 1.0])

with col_cam:
    if not use_mock:
        webrtc_streamer(
            key="gaze-phase1",
            video_processor_factory=GazeVideoProcessor,
            media_stream_constraints={"video": {"width": 640, "height": 480}, "audio": False},
            async_processing=True,
        )
    else:
        st.info("モックモード有効: スライダーで視線ベクトルを擬似入力できます。")
        mx = st.slider("Mock X (左=-1.0, 右=+1.0)", -1.2, 1.2, 0.0, 0.05)
        my = st.slider("Mock Y (上=-1.0, 下=+1.0)", -1.2, 1.2, 0.0, 0.05)
        shared.update_gaze((mx, my), face_detected=True)

snap = shared.snapshot()

with col_info:
    if snap["calib_active"]:
        st.warning(f"キャリブレーション中: **{snap['calib_target']}** を見てください（残り {snap['calib_remain']:.1f}s）")
    elif snap["is_calibrated"]:
        st.success("キャリブレーション済み")
    else:
        st.info("未キャリブレーション（生比率で判定中）")

    m1, m2, m3 = st.columns(3)
    m1.metric("顔検出", "OK" if snap["face_detected"] else "NG")
    m2.metric("現在セクター", snap["active_sector_name"])
    m3.metric("FPS", f"{snap['fps']:.1f}")

    st.progress(min(1.0, max(0.0, snap["dwell_progress"])), text=f"ドウェル進捗: {snap['dwell_progress']*100:.0f}%")

    sx, sy = snap["smoothed_vector"]
    st.caption(f"平滑化ベクトル: ({sx:+.2f}, {sy:+.2f}) / 確定回数: {snap['confirm_count']}")

    # 8方向インジケータ（簡易グリッド）
    active_idx = snap["active_sector"]
    grid_map = [
        [(7, "NW"), (0, "N"),  (1, "NE")],
        [(6, "W"),  (None, "●"), (2, "E")],
        [(5, "SW"), (4, "S"),  (3, "SE")],
    ]
    for row in grid_map:
        cols = st.columns(3)
        for c, (idx, label) in zip(cols, row):
            mark = "🟩 " if (idx is not None and idx == active_idx) else ""
            c.button(f"{mark}{label}", key=f"sec_{label}", disabled=True, use_container_width=True)

    st.subheader("確定履歴（直近20件）")
    st.write(", ".join(snap["history"]) if snap["history"] else "まだ確定はありません")

if st.button("画面更新（手動リロード）"):
    st.rerun()

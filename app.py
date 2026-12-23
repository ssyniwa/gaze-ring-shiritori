import av
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer

from gaze_tracker import GazeTracker
from ring_ui import render_ring_svg
from state_store import SharedGazeState

st.set_page_config(page_title="Phase 2: Ring Keyboard UI", layout="wide")


@st.cache_resource
def get_shared_state() -> SharedGazeState:
    return SharedGazeState()


@st.cache_resource
def get_tracker() -> GazeTracker:
    return GazeTracker(model_path="models/face_landmarker.task")


shared = get_shared_state()

with st.sidebar:
    st.header("リング・視線設定")
    deadzone = st.slider("デッドゾーン半径", 0.05, 0.60, shared.config.deadzone_radius, 0.01)
    ema_alpha = st.slider("EMA平滑化係数", 0.05, 0.90, shared.config.ema_alpha, 0.05)
    dwell_sec = st.slider("ドウェル確定秒数", 0.3, 2.0, shared.config.dwell_seconds, 0.1)
    cooldown_sec = st.slider("クールダウン秒数", 0.1, 1.5, shared.config.cooldown_seconds, 0.1)
    debug_overlay = st.checkbox("デバッグ重ね描き", value=shared.config.show_debug_overlay)
    use_mock = st.checkbox("モック視線入力", value=True)
    enable_camera = st.checkbox("WebRTCカメラを有効化", value=False)

    shared.update_config(
        deadzone_radius=deadzone,
        ema_alpha=ema_alpha,
        dwell_seconds=dwell_sec,
        cooldown_seconds=cooldown_sec,
        show_debug_overlay=debug_overlay,
        use_mock_gaze=use_mock,
    )

    st.divider()
    if st.button("5点キャリブレーション開始"):
        shared.start_calibration()
    if st.button("入力バッファ全消去"):
        with shared._lock:
            shared.ring.input_buffer = ""
            shared.ring.level = 1
            shared.ring.selected_group = None

st.title("Phase 2: 2階層リング／扇形メニューUI検証")

if enable_camera and not use_mock:
    tracker = get_tracker()

    class GazeVideoProcessor(VideoProcessorBase):
        def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
            img = frame.to_ndarray(format="bgr24")[:, ::-1].copy()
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

    webrtc_streamer(
        key="gaze-phase2",
        video_processor_factory=GazeVideoProcessor,
        media_stream_constraints={"video": {"width": 640, "height": 480}, "audio": False},
        async_processing=True,
    )


@st.fragment(run_every=0.15)
def live_ring_panel() -> None:
    if use_mock:
        c_s1, c_s2, c_s3 = st.columns([1, 1, 2])
        with c_s1:
            mx = st.slider("Mock X", -1.2, 1.2, 0.0, 0.05, key="p2_mx")
        with c_s2:
            my = st.slider("Mock Y", -1.2, 1.2, 0.0, 0.05, key="p2_my")
        with c_s3:
            st.caption("スライダーを N/NE/E/SE/S/SW/W/NW 方向へ保持するとドウェル確定します。")
        shared.update_gaze((mx, my), face_detected=True)

    snap = shared.snapshot()
    buf = snap.get("input_buffer", "")
    st.markdown(f"### 入力中: `{buf if buf else '(未入力)'}`")

    col_ring, col_side = st.columns([1.3, 1.0])
    with col_ring:
        svg = render_ring_svg(
            sectors=snap.get("ring_sectors", {}),
            active_sector=snap.get("active_sector"),
            dwell_progress=snap.get("dwell_progress", 0.0),
            center_label=buf[-1].upper() if buf else "START",
            breadcrumb=snap.get("ring_breadcrumb", "L1: GROUP"),
            size=440,
        )
        st.markdown(svg, unsafe_allow_html=True)

    with col_side:
        st.metric("現在セクター", snap.get("active_sector_name", "CENTER"))
        st.metric("直前アクション", snap.get("last_action", "-") or "-")
        st.metric("確定回数", snap.get("confirm_count", 0))

        st.subheader("確定済み単語（Phase 2 テスト）")
        words = snap.get("submitted_words", [])
        st.write(" → ".join(words) if words else "まだ送信されていません")

        st.subheader("操作ログ")
        st.caption("\n".join(reversed(snap.get("history", [])[-8:])) or "なし")


live_ring_panel()

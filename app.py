import av
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer
import csv
import io
import json
from gaze_tracker import GazeTracker
from ring_ui import render_ring_svg
from state_store import SharedGazeState
from shiritori_engine import ShiritoriGame
from tuning_profiles import (
    PRESETS,
    apply_profile_to_config,
    load_custom_config,
    save_custom_config,
)

st.set_page_config(page_title="Gaze Ring Shiritori (Phase 4)", layout="wide")

@st.cache_resource
def get_shared_state() -> SharedGazeState:
    state = SharedGazeState()
    saved = load_custom_config("data/gaze_config.json")
    if saved:
        state.update_config(**saved)
    return state


@st.cache_resource
def get_game() -> ShiritoriGame:
    game = ShiritoriGame()
    game.load_dictionary("data/words_en.txt")
    return game


shared = get_shared_state()
game = get_game()

if "last_seen_submit_rev" not in st.session_state:
    st.session_state.last_seen_submit_rev = shared.submit_revision
if "tuning_profile" not in st.session_state:
    st.session_state.tuning_profile = "Balanced"


def _sync_sliders_from_config() -> None:
    st.session_state["cfg_deadzone"] = float(shared.config.deadzone_radius)
    st.session_state["cfg_ema"] = float(shared.config.ema_alpha)
    st.session_state["cfg_dwell"] = float(shared.config.dwell_seconds)
    st.session_state["cfg_cooldown"] = float(shared.config.cooldown_seconds)


if "cfg_deadzone" not in st.session_state:
    _sync_sliders_from_config()

# サイドバー：ゲーム設定・プリセット・キャリブレーション
with st.sidebar:
    st.header("しりとり設定")
    mode = st.selectbox("モード", ["VS_CPU", "ENDLESS"], index=0 if game.mode == "VS_CPU" else 1)
    difficulty = st.selectbox(
        "CPU難易度",
        ["Easy", "Normal", "Hard"],
        index=["Easy", "Normal", "Hard"].index(game.difficulty),
    )
    use_timer = st.checkbox("制限時間あり", value=game.time_limit_sec is not None)
    time_limit = st.slider("制限時間（秒）", 30, 300, game.time_limit_sec or 120, 15) if use_timer else None

    if st.button("ゲーム開始 / リセット", type="primary", use_container_width=True):
        with shared._lock:
            shared.ring.input_buffer = ""
            shared.ring.level = 1
            shared.ring.selected_group = None
            shared.ring.digit_sub_key = None
        game.start_game(mode=mode, difficulty=difficulty, time_limit_sec=time_limit)
        st.rerun()

    st.divider()
    st.header("視線チューニング")
    selected_profile = st.selectbox(
        "プリセット",
        list(PRESETS.keys()),
        index=list(PRESETS.keys()).index(st.session_state.tuning_profile),
    )
    st.caption(PRESETS[selected_profile].description)

    if st.button("プリセットを適用", use_container_width=True):
        st.session_state.tuning_profile = selected_profile
        with shared._lock:
            apply_profile_to_config(shared.config, selected_profile)
        _sync_sliders_from_config()
        st.rerun()

    deadzone = st.slider("デッドゾーン半径", 0.05, 0.60, step=0.01, key="cfg_deadzone")
    ema_alpha = st.slider("EMA平滑化係数", 0.05, 0.90, step=0.05, key="cfg_ema")
    dwell_sec = st.slider("ドウェル確定秒数", 0.3, 2.0, step=0.05, key="cfg_dwell")
    cooldown_sec = st.slider("クールダウン秒数", 0.1, 1.5, step=0.05, key="cfg_cooldown")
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

    c_save, c_load = st.columns(2)
    with c_save:
        if st.button("設定保存", use_container_width=True):
            save_custom_config(shared.config, "data/gaze_config.json")
            st.toast("data/gaze_config.json に保存しました")
    with c_load:
        if st.button("設定読込", use_container_width=True):
            loaded = load_custom_config("data/gaze_config.json")
            if loaded:
                shared.update_config(**loaded)
                _sync_sliders_from_config()
                st.toast("保存済み設定を読み込みました")
                st.rerun()

    st.divider()
    st.header("キャリブレーション")
    c_cal1, c_cal2 = st.columns(2)
    with c_cal1:
        if st.button("再実行", use_container_width=True):
            shared.start_calibration()
            st.rerun()
    with c_cal2:
        if st.button("リセット", use_container_width=True):
            with shared._lock:
                shared.calibration.reset()
                shared.cancel_calibration()
            st.rerun()

    st.caption(f"辞書語彙数: {len(game.dictionary)} 語")

st.title("Gaze Ring Shiritori — 視線リング英単語しりとり")

# キャリブレーション状態の明示
snap_top = shared.snapshot()
if snap_top.get("calib_active"):
    st.warning(
        f"キャリブレーション中: **{snap_top.get('calib_target')}** を注視してください"
        f"（残り {snap_top.get('calib_remain', 0.0):.1f}s）"
    )
elif not snap_top.get("is_calibrated"):
    st.info("未キャリブレーション（生比率で判定中：精度低下の恐れがあります）")

# 任意：WebRTCカメラ（失敗時もゲーム進行を止めない）
if enable_camera and not use_mock:
    try:
        import av
        from streamlit_webrtc import VideoProcessorBase, webrtc_streamer
        from gaze_tracker import GazeTracker

        @st.cache_resource
        def get_tracker_safe() -> GazeTracker:
            return GazeTracker(model_path="models/face_landmarker.task")

        tracker = get_tracker_safe()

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
            key="gaze-shiritori-cam",
            video_processor_factory=GazeVideoProcessor,
            media_stream_constraints={"video": {"width": 640, "height": 480}, "audio": False},
            async_processing=True,
        )
    except Exception as exc:
        st.warning(f"カメラ初期化をスキップしました（モック／手動入力で続行可能）: {exc}")


def consume_pending_submissions() -> None:
    snap = shared.snapshot()
    rev = snap.get("submit_revision", 0)
    if rev != st.session_state.last_seen_submit_rev:
        st.session_state.last_seen_submit_rev = rev
        word = snap.get("last_submitted_word")
        if word == "__GIVEUP__":
            if game.status == "PLAYING":
                game.finish_game("CPU", "ユーザーがギブアップしました")
        elif word:
            if game.status != "PLAYING":
                game.start_game(mode=mode, difficulty=difficulty, time_limit_sec=time_limit)
            game.submit_user_word(word)


@st.fragment(run_every=0.15)
def live_game_panel() -> None:
    if use_mock:
        c1, c2, c3 = st.columns([1, 1, 2])
        with c1:
            mx = st.slider("Mock X", -1.2, 1.2, 0.0, 0.05, key="p4_mx")
        with c2:
            my = st.slider("Mock Y", -1.2, 1.2, 0.0, 0.05, key="p4_my")
        with c3:
            st.caption("視線ベクトルを模倣します。CTRL → SUBMIT で単語を送信します。")
        shared.update_gaze((mx, my), face_detected=True)

    consume_pending_submissions()
    rem = game.remaining_seconds()
    snap = shared.snapshot()

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("状態", game.status)
    m2.metric("次の頭文字", (game.required_char or "-").upper())
    m3.metric("スコア", game.score)
    m4.metric("残り時間", f"{rem:.0f}s" if rem is not None else "∞")
    m5.metric("FPS", f"{snap.get('fps', 0.0):.1f}")

    if snap.get("in_cooldown"):
        st.caption("⏳ クールダウン中：次の入力まで視線を中央へ戻してください")

    if game.last_feedback:
        if game.last_feedback_ok:
            st.success(game.last_feedback)
        else:
            st.error(game.last_feedback)

    if game.status == "GAMEOVER":
        st.info(f"勝者: {game.winner or '-'} / 理由: {game.end_reason}")

    buf = snap.get("input_buffer", "")
    st.markdown(f"### 入力中: `{buf if buf else '(未入力)'}`")

    col_ring, col_side = st.columns([1.25, 1.0])
    with col_ring:
        center_lbl = "WAIT" if snap.get("in_cooldown") else (game.required_char or (buf[-1] if buf else "GO")).upper()
        svg = render_ring_svg(
            sectors=snap.get("ring_sectors", {}),
            active_sector=None if snap.get("in_cooldown") else snap.get("active_sector"),
            dwell_progress=0.0 if snap.get("in_cooldown") else snap.get("dwell_progress", 0.0),
            center_label=center_lbl,
            breadcrumb=snap.get("ring_breadcrumb", "L1: GROUP"),
            size=440,
        )
        st.markdown(svg, unsafe_allow_html=True)

    with col_side:
        with st.form("manual_word_form", clear_on_submit=True):
            typed = st.text_input("デバッグ用：直接単語送信")
            submitted = st.form_submit_button("送信")
            if submitted and typed.strip():
                if game.status != "PLAYING":
                    game.start_game(mode=mode, difficulty=difficulty, time_limit_sec=time_limit)
                game.submit_user_word(typed.strip())
                st.rerun()

        st.subheader("しりとり履歴")
        rows = [
            {
                "time": r.timestamp,
                "actor": r.actor,
                "word": r.word,
                "result": "OK" if r.valid else "NG",
                "reason": r.reason,
            }
            for r in reversed(game.history)
        ]
        if rows:
            st.dataframe(rows, use_container_width=True, hide_index=True, height=280)

            json_bytes = json.dumps(rows, ensure_ascii=False, indent=2).encode("utf-8")
            csv_buf = io.StringIO()
            writer = csv.DictWriter(csv_buf, fieldnames=["time", "actor", "word", "result", "reason"])
            writer.writeheader()
            writer.writerows(rows)

            d1, d2 = st.columns(2)
            d1.download_button("JSON保存", json_bytes, "shiritori_log.json", "application/json", use_container_width=True)
            d2.download_button("CSV保存", csv_buf.getvalue().encode("utf-8"), "shiritori_log.csv", "text/csv", use_container_width=True)
        else:
            st.caption("サイドバーの「ゲーム開始 / リセット」を押して開始してください。")


live_game_panel()

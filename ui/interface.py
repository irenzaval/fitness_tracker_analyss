import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import time
import tempfile
import cv2
import numpy as np
import streamlit as st

from models.blazepose_model import BlazePoseModel
from models.movenet_model import MoveNetModel
from models.openpose_model import OpenPoseLightweightModel
from analysis.angles import calculate_angle
from analysis.repetitions import RepetitionCounter

st.set_page_config(page_title="Fitness Tracker AI", layout="wide")

st.markdown("""
    <style>
    .stButton>button {
        width: 100%;
        border-radius: 10px;
        height: 3em;
        background-color: #4CAF50;
        color: white;
    }
    .stButton>button:hover { background-color: #45a049; }
    </style>
""", unsafe_allow_html=True)

st.title("Фитнес-трекер")
st.markdown("Система автоматического контроля техники выполнения упражнений.")

MODEL_FACTORIES = {
    "BlazePose (MediaPipe)": lambda: BlazePoseModel(conf_threshold=0.3),
    "MoveNet (TFLite)":      lambda: MoveNetModel(conf_threshold=0.3),
    "OpenPose (Lightweight)": lambda: OpenPoseLightweightModel(conf_threshold=0.3),
}

with st.sidebar:
    st.header("⚙️ Настройки")
    model_name = st.selectbox("Модель", list(MODEL_FACTORIES.keys()))
    exercise = st.selectbox("Упражнение", ["Приседания", "Отжимания"])

    st.markdown("---")
    st.subheader("Пороги")
    down_threshold = st.slider("Нижняя точка (°)", 50, 150, 100)
    up_threshold = st.slider("Верхняя точка (°)", 120, 180, 165)

    st.markdown("---")
    video_file = st.file_uploader("Загрузите видео", type=["mp4", "mov", "avi"])

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📹 Видеопоток")
    frame_placeholder = st.empty()

with col2:
    st.subheader("📊 Статистика")
    angle_placeholder = st.empty()
    reps_placeholder = st.empty()
    fps_placeholder = st.empty()

    st.markdown("---")
    st.subheader("💡 Рекомендация")
    feedback_placeholder = st.empty()
    feedback_placeholder.info("Загрузите видео и нажмите 'Старт'")

btn_col1, btn_col2 = st.columns(2)
start_btn = btn_col1.button("▶️ Старт")
stop_btn = btn_col2.button("⏹️ Стоп")
clear_btn = st.button("🗑️ Очистить данные")

if "running" not in st.session_state:
    st.session_state.running = False

if start_btn:
    st.session_state.running = True
if stop_btn or clear_btn:
    st.session_state.running = False

if st.session_state.running and video_file is not None:
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tfile.write(video_file.read())
    tfile.close()

    model = MODEL_FACTORIES[model_name]()
    model.load()
    counter = RepetitionCounter(down_threshold, up_threshold)

    cap = cv2.VideoCapture(tfile.name)

    frame_times = []
    reps = 0

    last_valid_angle = 0.0
    smooth_angle = 0.0
    ALPHA = 0.4
    ANGLE_VIS_THRESHOLD = 0.15

    try:
        while cap.isOpened() and st.session_state.running:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            keypoints = model.detect(frame)

            feedback = ""

            if keypoints is not None:
                frame = model.draw_skeleton(frame, keypoints)

                if (keypoints[11][2] > ANGLE_VIS_THRESHOLD and
                    keypoints[13][2] > ANGLE_VIS_THRESHOLD and
                    keypoints[15][2] > ANGLE_VIS_THRESHOLD):

                    raw_angle = calculate_angle(keypoints[11], keypoints[13], keypoints[15])

                    if not np.isnan(raw_angle):
                        smooth_angle = ALPHA * raw_angle + (1 - ALPHA) * smooth_angle
                        last_valid_angle = smooth_angle

                        reps = counter.update(smooth_angle)

                        if smooth_angle < 60:
                            feedback = "⚠️ Слишком глубоко!"
                        elif counter.stage == "DOWN" and smooth_angle > 110:
                            feedback = "⬇️ Опуститесь ниже"
                        elif counter.stage == "UP":
                            feedback = "✅ Хорошо!"

            display_angle = last_valid_angle

            frame_times.append(time.time())
            if len(frame_times) > 30:
                frame_times.pop(0)
            fps = 0.0
            if len(frame_times) >= 2:
                fps = (len(frame_times) - 1) / (frame_times[-1] - frame_times[0])

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            col1, col2 = st.columns([2, 1])
            with col1:
                frame_placeholder.image(frame_rgb, channels="RGB", width=400)
            angle_placeholder.metric("Угол колена", f"{int(display_angle)}°")
            reps_placeholder.metric("Повторения", reps)
            fps_placeholder.metric("FPS", f"{fps:.1f}")

            if feedback:
                if "⚠️" in feedback:
                    feedback_placeholder.error(feedback)
                elif "✅" in feedback:
                    feedback_placeholder.success(feedback)
                else:
                    feedback_placeholder.info(feedback)

    finally:
        cap.release()
        model.release()
        os.unlink(tfile.name)
        st.session_state.running = False
        st.info("Обработка завершена. Нажмите 'Старт' для повтора.")

elif st.session_state.running and video_file is None:
    st.warning("Сначала загрузите видеофайл в боковой панели.")
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import time
import tempfile
from collections import deque
import cv2
import streamlit as st

from models.blazepose_model import BlazePoseModel
from models.movenet_model import MoveNetModel
from models.openpose_model import OpenPoseLightweightModel
from analysis.squat_analyzer import SquatAnalyzer
from ui.angle_display import AngleDisplay
from config import (
    CONFIDENCE_THRESHOLD,
    KNEE_ANGLE_DOWN,
    KNEE_ANGLE_UP,
    MIN_FRAMES_IN_PHASE,
    SMOOTH_WINDOW,
)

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
st.markdown("Анализ фаз приседаний и подсчёт повторений.")

MODEL_FACTORIES = {
    "BlazePose (MediaPipe)": lambda: BlazePoseModel(
        conf_threshold=CONFIDENCE_THRESHOLD
    ),
    "MoveNet (TFLite)": lambda: MoveNetModel(
        conf_threshold=CONFIDENCE_THRESHOLD
    ),
    "OpenPose (Lightweight)": lambda: OpenPoseLightweightModel(
        conf_threshold=CONFIDENCE_THRESHOLD
    ),
}

with st.sidebar:
    st.header("Настройки")
    model_name = st.selectbox("Модель", list(MODEL_FACTORIES.keys()))
    st.write("Упражнение: приседания")
    leg_options = {"Автоматически": "auto", "Левая": "left", "Правая": "right"}
    leg_mode = leg_options[st.selectbox("Нога для расчёта угла", list(leg_options))]
    st.caption("Для съёмки сбоку рекомендуется автоматический выбор или видимая нога.")

    st.markdown("---")
    st.subheader("Параметры анализа")
    st.caption(f"Нижняя фаза: ≤ {KNEE_ANGLE_DOWN}°")
    st.caption(f"Верхняя фаза: > {KNEE_ANGLE_UP}°")
    st.caption(f"Подтверждение фазы: {MIN_FRAMES_IN_PHASE} кадра")
    st.caption(f"Сглаживание: {SMOOTH_WINDOW} кадров")
    st.caption(f"Порог уверенности: {CONFIDENCE_THRESHOLD}")

    st.markdown("---")
    video_file = st.file_uploader("Загрузите видео", type=["mp4", "mov", "avi"])

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Видеопоток")
    frame_placeholder = st.empty()

with col2:
    st.subheader("Статистика")
    angle_placeholder = st.empty()
    leg_placeholder = st.empty()
    reps_placeholder = st.empty()
    fps_placeholder = st.empty()

    st.markdown("---")
    st.subheader("Подсказка")
    feedback_placeholder = st.empty()
    feedback_placeholder.info("Загрузите видео и нажмите «Старт»")

btn_col1, btn_col2 = st.columns(2)
start_btn = btn_col1.button("Старт")
stop_btn = btn_col2.button("Стоп")
clear_btn = st.button("Очистить данные")

if stop_btn or clear_btn:
    feedback_placeholder.info("Обработка остановлена." if stop_btn else "Данные очищены.")

elif start_btn and video_file is None:
    st.warning("Сначала загрузите видеофайл в боковой панели.")

elif start_btn:
    model = None
    cap = None
    temp_path = None
    frame_times = deque(maxlen=30)
    analyzer = SquatAnalyzer(leg=leg_mode)
    angle_display = AngleDisplay()
    processed_frames = 0

    try:
        suffix = os.path.splitext(video_file.name)[1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tfile:
            temp_path = tfile.name
            tfile.write(video_file.getvalue())

        cap = cv2.VideoCapture(temp_path)
        if not cap.isOpened():
            raise RuntimeError("Не удалось открыть видеофайл.")

        model = MODEL_FACTORIES[model_name]()
        model.load()

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            result = analyzer.process(model.detect(frame))
            processed_frames += 1

            if result.keypoints is not None:
                frame = model.draw_skeleton(frame, result.keypoints)

            frame_times.append(time.perf_counter())
            elapsed = frame_times[-1] - frame_times[0]
            fps = (len(frame_times) - 1) / elapsed if elapsed > 0 else 0.0

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(frame_rgb, channels="RGB", width=400)
            angle_label, angle_text = angle_display.update(result.angle)
            angle_placeholder.metric(angle_label, angle_text)
            leg_placeholder.caption("Нога по разметке модели: " + {
                "left": "левая", "right": "правая", None: "не определена"
            }[result.leg])
            reps_placeholder.metric("Повторения", result.repetitions)
            fps_placeholder.metric("FPS", f"{fps:.1f}")

            if result.feedback == "Слишком глубоко!":
                feedback_placeholder.warning(result.feedback)
            elif result.feedback == "Повторение выполнено!":
                feedback_placeholder.success(result.feedback)
            else:
                feedback_placeholder.info(result.feedback)

        if processed_frames == 0:
            st.warning("Видео не содержит доступных для обработки кадров.")
        else:
            st.info("Обработка завершена. Нажмите «Старт» для повтора.")

    except Exception as exc:
        st.error(f"Ошибка обработки: {exc}")

    finally:
        if cap is not None:
            cap.release()
        try:
            if model is not None:
                model.release()
        finally:
            if temp_path is not None and os.path.exists(temp_path):
                os.unlink(temp_path)

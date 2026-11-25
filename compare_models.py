import cv2
import time
import pandas as pd
from models.blazepose_model import BlazePoseModel
from models.movenet_model import MoveNetModel
from analysis.angles import calculate_angle


def run_test(model, video_path):
    model.load()
    cap = cv2.VideoCapture(video_path)

    frame_count = 0
    total_latency = 0
    start_time = time.time()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        t0 = time.time()
        keypoints = model.detect(frame)
        latency = (time.time() - t0) * 1000

        total_latency += latency
        frame_count += 1

    cap.release()
    model.release()

    total_time = time.time() - start_time
    fps = frame_count / total_time
    avg_latency = total_latency / frame_count

    return {"Модель": model.get_name(), "FPS": round(fps, 1), "Latency (мс)": round(avg_latency, 1)}


video = "test_video.mp4"
results = []

print("Тестирование BlazePose...")
bp = BlazePoseModel()
results.append(run_test(bp, video))

print("Тестирование MoveNet...")
mn = MoveNetModel()
results.append(run_test(mn, video))

df = pd.DataFrame(results)
print("\nРЕЗУЛЬТАТЫ СРАВНЕНИЯ")
print(df.to_string(index=False))
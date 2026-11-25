import os
import sys
import time
import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from models.openpose_model import OpenPoseLightweightModel


VIDEO_PATH = os.path.join(PROJECT_ROOT, "tests", "assets", "test_squat.mp4")
IMAGE_PATH = os.path.join(PROJECT_ROOT, "tests", "assets", "test_frame.jpg")
MODEL_PATH = os.path.join(PROJECT_ROOT, "checkpoint_iter_370000.pth")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "tests", "output")
MAX_FRAMES = 60
CONF_THRESHOLD = 0.1


def _ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def _load_input():
    if os.path.exists(VIDEO_PATH):
        cap = cv2.VideoCapture(VIDEO_PATH)
        if not cap.isOpened():
            raise RuntimeError(f"Не удалось открыть видео: {VIDEO_PATH}")
        return "video", cap
    elif os.path.exists(IMAGE_PATH):
        img = cv2.imread(IMAGE_PATH)
        if img is None:
            raise RuntimeError(f"Не удалось прочитать изображение: {IMAGE_PATH}")
        return "image", img
    else:
        raise FileNotFoundError(
            f"Положите тестовое видео в {VIDEO_PATH} или изображение в {IMAGE_PATH}"
        )


def test_model_loads():
    print("\n[TEST 1] Загрузка модели...")
    model = OpenPoseLightweightModel(model_path=MODEL_PATH, conf_threshold=CONF_THRESHOLD)
    model.load()
    assert model.is_loaded, "Модель не загрузилась"
    assert model.get_name() == "OpenPose (Lightweight)"
    print(f"  OK: {model.get_name()} загружена")
    model.release()
    return True


def test_output_contract():
    print("\n[TEST 2] Проверка контракта (17, 3)...")
    model = OpenPoseLightweightModel(model_path=MODEL_PATH, conf_threshold=CONF_THRESHOLD)
    model.load()

    source_type, data = _load_input()

    if source_type == "image":
        frame = data
    else:
        ok, frame = data.read()
        assert ok, "Не удалось прочитать первый кадр"
        data.release()

    keypoints = model.detect(frame)

    if keypoints is None:
        print("  WARN: человек не найден на тестовом кадре (это допустимо для пустого фото)")
        model.release()
        return True

    assert isinstance(keypoints, np.ndarray), "detect() должен возвращать np.ndarray"
    assert keypoints.shape == (17, 3), f"Ожидалось (17, 3), получено {keypoints.shape}"
    assert keypoints.dtype == np.float32, f"Ожидалось float32, получено {keypoints.dtype}"

    h, w = frame.shape[:2]
    valid = keypoints[keypoints[:, 2] >= CONF_THRESHOLD]
    if len(valid) > 0:
        assert (valid[:, 0] >= -w * 0.1).all() and (valid[:, 0] <= w * 1.1).all(), "X вне кадра"
        assert (valid[:, 1] >= -h * 0.1).all() and (valid[:, 1] <= h * 1.1).all(), "Y вне кадра"
        assert (valid[:, 2] <= 1.0).all(), "Confidence > 1"
        print(f"  OK: {len(valid)} валидных точек, координаты в пределах кадра")

    model.release()
    return True


def test_video_pipeline():
    print("\n[TEST 3] Прогон видео и сохранение визуализации...")
    _ensure_output_dir()

    if not os.path.exists(VIDEO_PATH):
        print(f"  SKIP: нет видео {VIDEO_PATH}")
        return True

    model = OpenPoseLightweightModel(model_path=MODEL_PATH, conf_threshold=CONF_THRESHOLD)
    model.load()

    cap = cv2.VideoCapture(VIDEO_PATH)
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_path = os.path.join(OUTPUT_DIR, "openpose_result.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps_src, (w, h))

    latencies = []
    detected_frames = 0
    total_frames = 0

    t_start = time.perf_counter()

    while total_frames < MAX_FRAMES:
        ok, frame = cap.read()
        if not ok:
            break

        t0 = time.perf_counter()
        keypoints = model.detect(frame)
        latency_ms = (time.perf_counter() - t0) * 1000
        latencies.append(latency_ms)

        if keypoints is not None:
            detected_frames += 1
            frame = model.draw_skeleton(frame, keypoints)

        writer.write(frame)
        total_frames += 1

    total_time = time.perf_counter() - t_start
    cap.release()
    writer.release()

    avg_latency = float(np.mean(latencies))
    avg_fps = 1000.0 / avg_latency if avg_latency > 0 else 0.0
    detection_rate = detected_frames / max(total_frames, 1) * 100

    print(f"  Кадров обработано: {total_frames}")
    print(f"  Кадров с детекцией: {detected_frames} ({detection_rate:.1f}%)")
    print(f"  Средняя latency: {avg_latency:.2f} мс (~{avg_fps:.1f} FPS)")
    print(f"  Общее время: {total_time:.2f} с")
    print(f"  Визуализация: {out_path}")

    assert total_frames > 0, "Не обработано ни одного кадра"
    assert avg_latency > 0, "Latency должна быть положительной"
    assert avg_fps > 5, f"Слишком низкий FPS: {avg_fps:.1f} (ожидалось > 5)"

    model.release()
    return True

if __name__ == "__main__":
    print("=" * 60)
    print("ТЕСТ OPENPOSE (Lightweight)")
    print("=" * 60)

    results = []
    for test_fn in (test_model_loads, test_output_contract, test_video_pipeline):
        try:
            ok = test_fn()
            results.append((test_fn.__name__, "PASS"))
        except AssertionError as e:
            print(f"  FAIL: {e}")
            results.append((test_fn.__name__, f"FAIL: {e}"))
        except Exception as e:
            print(f"  ERROR: {type(e).__name__}: {e}")
            results.append((test_fn.__name__, f"ERROR: {e}"))

    print("\n" + "=" * 60)
    print("ИТОГИ")
    print("=" * 60)
    for name, status in results:
        print(f"  {name}: {status}")

    failed = [r for r in results if not r[1].startswith("PASS")]
    sys.exit(0 if not failed else 1)
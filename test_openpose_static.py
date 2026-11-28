
import cv2
import time

from models.openpose_model import OpenPoseLightweightModel
from config import CONFIDENCE_THRESHOLD


def main():
    print("=" * 50)
    print("ТЕСТ OPENPOSE (СТАТИЧНЫЙ КАДР)")
    print("=" * 50)

    image_path = 'test_frame.png'
    image = cv2.imread(image_path)

    if image is None:
        print(f"Ошибка: Не найден файл {image_path}.")
        return

    model = OpenPoseLightweightModel(
        conf_threshold=CONFIDENCE_THRESHOLD
    )

    try:
        model.load()

        print("\nОбработка кадра...")

        start = time.perf_counter()
        keypoints = model.detect(image)
        end = time.perf_counter()

        latency = (end - start) * 1000

        print(f"Время обработки: {latency:.2f} мс")

        if keypoints is None:
            print("Достоверные ключевые точки не найдены.")
            return

        print(f"Размер массива: {keypoints.shape}")

        valid_count = (
            keypoints[:, 2] >= CONFIDENCE_THRESHOLD
        ).sum()

        print(f"Достоверных ключевых точек: {valid_count}/17")

        result_img = model.draw_skeleton(image, keypoints)

        cv2.imwrite(
            'openpose_static_result.jpg',
            result_img
        )

        print("Результат сохранён в 'openpose_static_result.jpg'")

        cv2.imshow("OpenPose Result", result_img)
        cv2.waitKey(0)

    finally:
        cv2.destroyAllWindows()
        model.release()


if __name__ == '__main__':
    main()

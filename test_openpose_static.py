import cv2
import time
from models.openpose_model import OpenPoseModel


def main():
    print("=" * 50)
    print("ТЕСТ OPENPOSE (СТАТИЧНЫЙ КАДР)")
    print("=" * 50)

    image_path = 'test_frame.jpg'
    image = cv2.imread(image_path)

    if image is None:
        print(f"Ошибка: Не найден файл {image_path}. Сделайте фото и положите в папку проекта.")
        return

    model = OpenPoseModel(conf_threshold=0.1)
    model.load()

    print("\nОбработка кадра (на CPU это может занять 2-5 секунд)...")
    start = time.time()
    keypoints = model.detect(image)
    end = time.time()

    print(f"Время обработки: {int((end - start) * 1000)} мс")

    if keypoints is None:
        print("Человек не найден.")
        return

    result_img = image.copy()
    connections = [
        (5, 7), (7, 9), (6, 8), (8, 10),
        (5, 6), (5, 11), (6, 12), (11, 12),
        (11, 13), (13, 15), (12, 14), (14, 16)
    ]

    for pt1_idx, pt2_idx in connections:
        if keypoints[pt1_idx][2] > 0.1 and keypoints[pt2_idx][2] > 0.1:
            pt1 = (int(keypoints[pt1_idx][0]), int(keypoints[pt1_idx][1]))
            pt2 = (int(keypoints[pt2_idx][0]), int(keypoints[pt2_idx][1]))
            cv2.line(result_img, pt1, pt2, (0, 255, 0), 3)

    for kp in keypoints:
        if kp[2] > 0.1:
            cv2.circle(result_img, (int(kp[0]), int(kp[1])), 5, (0, 0, 255), -1)

    cv2.imwrite('openpose_static_result.jpg', result_img)
    print("Результат сохранен в 'openpose_static_result.jpg'")

    cv2.imshow("OpenPose Result", result_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    model.release()


if __name__ == '__main__':
    main()
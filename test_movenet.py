import cv2
import numpy as np
from models.movenet_model import MoveNetModel


def main():
    print("Загрузка MoveNet...")
    model = MoveNetModel(model_path='movenet_thunder.tflite', conf_threshold=0.3)
    model.load()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Ошибка: камера не найдена!")
        return

    print("Нажмите 'Пробел', чтобы сделать снимок для теста, или 'Q' для выхода.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        cv2.imshow("MoveNet Test (Press SPACE to capture)", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            cap.release()
            cv2.destroyAllWindows()
            return
        elif key == 32:
            print("Обработка кадра...")
            break

    cap.release()
    cv2.destroyAllWindows()

    keypoints = model.detect(frame)

    if keypoints is None:
        print("Люди не найдены на изображении.")
        return

    result_frame = frame.copy()
    for i, kp in enumerate(keypoints):
        x, y, conf = kp
        if conf > 0.3:
            cv2.circle(result_frame, (int(x), int(y)), 6, (0, 255, 0), -1)
            cv2.putText(result_frame, str(i), (int(x) + 5, int(y) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    cv2.imwrite('movenet_test_result.jpg', result_frame)
    print("Результат сохранен в 'movenet_test_result.jpg'")

    cv2.imshow("MoveNet Result", result_frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
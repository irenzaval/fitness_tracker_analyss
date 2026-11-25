import cv2
from models.blazepose_model import BlazePoseModel
from analysis.angles import calculate_angle


def main():
    model = BlazePoseModel()
    model.load()

    cap = cv2.VideoCapture(0)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        keypoints = model.detect(frame)

        if keypoints is not None:
            frame = model.draw_skeleton(frame)

            if keypoints[11][2] > 0.5 and keypoints[13][2] > 0.5 and keypoints[15][2] > 0.5:
                knee_angle = calculate_angle(keypoints[11], keypoints[13], keypoints[15])

                cv2.putText(frame, f"Knee Angle: {int(knee_angle)}", (10, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow('Fitness Tracker', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    model.release()


if __name__ == '__main__':
    main()
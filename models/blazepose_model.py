import cv2
import numpy as np
import mediapipe as mp
from .base_model import PoseModel
from config import CONFIDENCE_THRESHOLD, BLAZEPOSE_MODEL_PATH


class BlazePoseModel(PoseModel):

    MP_TO_COCO = {
        0: 0,    # nose
        11: 5,   # left_shoulder
        12: 6,   # right_shoulder
        13: 7,   # left_elbow
        14: 8,   # right_elbow
        15: 9,   # left_wrist
        16: 10,  # right_wrist
        23: 11,  # left_hip
        24: 12,  # right_hip
        25: 13,  # left_knee
        26: 14,  # right_knee
        27: 15,  # left_ankle
        28: 16,  # right_ankle
    }

    def __init__(self, model_path: str = BLAZEPOSE_MODEL_PATH,
             conf_threshold: float = CONFIDENCE_THRESHOLD,
             frame_timestamp_ms: int = 0):
        super().__init__(conf_threshold)
        self.model_path = model_path
        self.landmarker = None
        self._frame_timestamp_ms = frame_timestamp_ms

    def load(self):
        try:
            BaseOptions = mp.tasks.BaseOptions
            PoseLandmarker = mp.tasks.vision.PoseLandmarker
            PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
            VisionRunningMode = mp.tasks.vision.RunningMode

            options = PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=self.model_path),
                running_mode=VisionRunningMode.VIDEO,
                num_poses=1,
                min_pose_detection_confidence=self.conf_threshold,
                min_pose_presence_confidence=self.conf_threshold,
                min_tracking_confidence=self.conf_threshold,
            )
            self.landmarker = PoseLandmarker.create_from_options(options)
            self.is_loaded = True
            self._frame_timestamp_ms = 0
            print(f"[{self.get_name()}] Модель загружена (VIDEO mode)")
        except Exception as e:
            print(f"[{self.get_name()}] Ошибка загрузки: {e}")
            raise

    def detect(self, frame: np.ndarray) -> np.ndarray | None:
        if not self.is_loaded:
            raise RuntimeError("Модель не загружена.")

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        self._frame_timestamp_ms += 33  # ~30 FPS
        detection_result = self.landmarker.detect_for_video(
            mp_image, self._frame_timestamp_ms
        )

        if not detection_result.pose_landmarks:
            return None

        h, w = frame.shape[:2]
        keypoints = np.zeros((17, 3), dtype=np.float32)

        for mp_idx, coco_idx in self.MP_TO_COCO.items():
            lm = detection_result.pose_landmarks[0][mp_idx]
            if lm.visibility >= self.conf_threshold:
                keypoints[coco_idx] = [lm.x * w, lm.y * h, lm.visibility]

        return keypoints

    def draw_skeleton(self, frame: np.ndarray, keypoints: np.ndarray = None) -> np.ndarray:
        if keypoints is None:
            return frame
        annotated = frame.copy()
        connections = [
            (5, 7), (7, 9), (6, 8), (8, 10),           # руки
            (5, 6), (5, 11), (6, 12), (11, 12),        # торс
            (11, 13), (13, 15), (12, 14), (14, 16),    # ноги
        ]
        for i, j in connections:
            if (keypoints[i][2] >= self.conf_threshold and keypoints[j][2] >= self.conf_threshold):
                pt1 = (int(keypoints[i][0]), int(keypoints[i][1]))
                pt2 = (int(keypoints[j][0]), int(keypoints[j][1]))
                cv2.line(annotated, pt1, pt2, (0, 255, 0), 2)
        for kp in keypoints:
            if kp[2] >= self.conf_threshold:
                cv2.circle(annotated, (int(kp[0]), int(kp[1])), 4, (0, 0, 255), -1)
        return annotated

    def get_name(self) -> str:
        return "BlazePose (MediaPipe Tasks, VIDEO)"

    def release(self):
        if self.landmarker:
            self.landmarker.close()
            self.landmarker = None
        self.is_loaded = False
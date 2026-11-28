import cv2
import numpy as np
import tensorflow as tf
from .base_model import PoseModel
from config import CONFIDENCE_THRESHOLD, MOVENET_MODEL_PATH


class MoveNetModel(PoseModel):
    def __init__(self, model_path: str = MOVENET_MODEL_PATH,
             conf_threshold: float = CONFIDENCE_THRESHOLD,
             verbose: bool = False):
        super().__init__(conf_threshold)
        self.model_path = model_path
        self.verbose = verbose
        self.interpreter = None
        self.input_h = None
        self.input_w = None

    def load(self):
        try:
            self.interpreter = tf.lite.Interpreter(model_path=self.model_path)
            self.interpreter.allocate_tensors()
            self.input_details = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()

            shape = self.input_details[0]['shape']
            self.input_h, self.input_w = shape[1], shape[2]

            self.is_loaded = True
            print(f"[{self.get_name()}] Модель загружена (вход {self.input_w}x{self.input_h})")
        except Exception as e:
            print(f"[{self.get_name()}] Ошибка загрузки: {e}")
            raise

    def detect(self, frame: np.ndarray) -> np.ndarray | None:
        if not self.is_loaded:
            return None

        h_orig, w_orig = frame.shape[:2]

        scale = min(self.input_w / w_orig, self.input_h / h_orig)
        new_w, new_h = int(w_orig * scale), int(h_orig * scale)

        resized = cv2.resize(frame, (new_w, new_h))

        padded = np.zeros((self.input_h, self.input_w, 3), dtype=np.uint8)
        x_offset = (self.input_w - new_w) // 2
        y_offset = (self.input_h - new_h) // 2
        padded[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized

        img = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        input_dtype = self.input_details[0]['dtype']
        if input_dtype == np.uint8:
            img = np.expand_dims(img, axis=0).astype(np.uint8)
        else:
            img = np.expand_dims(img, axis=0).astype(np.float32)
            img = img / 255.0

        self.interpreter.set_tensor(self.input_details[0]['index'], img)
        self.interpreter.invoke()
        output = self.interpreter.get_tensor(self.output_details[0]['index'])

        if self.verbose:
            print(f"[MoveNet] output shape: {output.shape}")

        if len(output.shape) == 4:
            keypoints_data = output[0][0]
        else:
            keypoints_data = output[0]

        result = np.zeros((17, 3), dtype=np.float32)
        any_detected = False

        for i in range(17):
            y_norm, x_norm, conf = keypoints_data[i]

            if conf >= self.conf_threshold:
                x_padded = x_norm * self.input_w
                y_padded = y_norm * self.input_h

                x_resized = x_padded - x_offset
                y_resized = y_padded - y_offset

                if scale > 0:
                    x_orig = x_resized / scale
                    y_orig = y_resized / scale
                else:
                    x_orig, y_orig = 0, 0

                if 0 <= x_orig <= w_orig and 0 <= y_orig <= h_orig:
                    result[i] = [x_orig, y_orig, conf]
                    any_detected = True

        return result if any_detected else None

    def draw_skeleton(self, frame: np.ndarray, keypoints: np.ndarray = None) -> np.ndarray:
        if keypoints is None:
            return frame
        annotated = frame.copy()
        connections = [
            (5, 7), (7, 9), (6, 8), (8, 10),
            (5, 6), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16),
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
        return "MoveNet"

    def release(self):
        self.interpreter = None
        self.is_loaded = False

import cv2
import numpy as np
import torch
import sys
import os

sys.path.append(
    os.path.join(os.path.dirname(__file__), 'lightweight_pose')
)

from models.lightweight_pose.models.with_mobilenet import PoseEstimationWithMobileNet
from models.lightweight_pose.modules.keypoints import extract_keypoints, group_keypoints
from models.lightweight_pose.modules.load_state import load_state

from .base_model import PoseModel
from config import CONFIDENCE_THRESHOLD


class OpenPoseLightweightModel(PoseModel):

    STRIDE = 8
    UPSAMPLE_RATIO = 4

    OP18_TO_COCO17 = {
        0: 0, 15: 1, 14: 2, 17: 3, 16: 4,
        5: 5, 2: 6, 6: 7, 3: 8, 7: 9, 4: 10,
        11: 11, 8: 12, 12: 13, 9: 14, 13: 15, 10: 16,
    }

    def __init__(self, model_path='checkpoint_iter_370000.pth',
                 conf_threshold=CONFIDENCE_THRESHOLD,
                 input_height=256,
                 use_tracking=False):
        super().__init__(conf_threshold)
        self.model_path = model_path
        self.input_height = input_height
        self.use_tracking = use_tracking
        self.model = None
        self.last_poses = None

    def load(self):
        try:
            self.model = PoseEstimationWithMobileNet()

            checkpoint = torch.load(
                self.model_path,
                map_location='cpu'
            )

            load_state(self.model, checkpoint)
            self.model = self.model.eval()
            self.is_loaded = True

            print(f"[{self.get_name()}] Модель загружена (CPU mode)")

        except Exception as e:
            print(f"[{self.get_name()}] Ошибка загрузки: {e}")
            raise

    def _preprocess(self, frame: np.ndarray):
        height, width = frame.shape[:2]

        scale = self.input_height / height
        new_width = int(width * scale)

        new_width = max(
            self.STRIDE,
            (new_width // self.STRIDE) * self.STRIDE
        )

        resized = cv2.resize(
            frame, (new_width, self.input_height)
        )

        # Фактические коэффициенты масштабирования
        scale_x = new_width / width
        scale_y = self.input_height / height

        # Нормализация изображения в формате BGR
        normalized = resized.astype(np.float32)
        normalized = (normalized - 128.0) / 256.0

        tensor = torch.from_numpy(
            normalized.transpose(2, 0, 1)
        ).unsqueeze(0)

        return tensor, scale_x, scale_y

    def detect(self, frame: np.ndarray) -> np.ndarray | None:
        if not self.is_loaded:
            raise RuntimeError("Модель не загружена.")

        h_orig, w_orig = frame.shape[:2]

        tensor, scale_x, scale_y = self._preprocess(frame)

        with torch.no_grad():
            outputs = self.model(tensor)

        # Результаты последней стадии уточнения
        heatmaps = outputs[-2][0].cpu().numpy()
        pafs = outputs[-1][0].cpu().numpy()

        # Преобразование CHW в HWC
        heatmaps = heatmaps.transpose(1, 2, 0)
        pafs = pafs.transpose(1, 2, 0)

        # Увеличение разрешения карт
        heatmaps = cv2.resize(
            heatmaps,
            None,
            fx=self.UPSAMPLE_RATIO,
            fy=self.UPSAMPLE_RATIO,
            interpolation=cv2.INTER_CUBIC
        )

        pafs = cv2.resize(
            pafs,
            None,
            fx=self.UPSAMPLE_RATIO,
            fy=self.UPSAMPLE_RATIO,
            interpolation=cv2.INTER_CUBIC
        )

        all_keypoints_by_type = []
        total_keypoints_num = 0

        for kpt_idx in range(18):
            total_keypoints_num += extract_keypoints(
                heatmaps[:, :, kpt_idx],
                all_keypoints_by_type,
                total_keypoints_num
            )

        pose_entries, all_keypoints = group_keypoints(
            all_keypoints_by_type, pafs
        )

        if pose_entries is None or len(pose_entries) == 0:
            self.last_poses = None
            return None

        if all_keypoints is None or len(all_keypoints) == 0:
            self.last_poses = None
            return None

        # Восстановление координат исходного изображения
        all_keypoints[:, 0] *= (
            self.STRIDE / self.UPSAMPLE_RATIO / scale_x
        )

        all_keypoints[:, 1] *= (
            self.STRIDE / self.UPSAMPLE_RATIO / scale_y
        )

        self.last_poses = pose_entries
        person_entry = pose_entries[0]

        result = np.zeros((17, 3), dtype=np.float32)
        any_detected = False

        # Преобразование OpenPose-18 в COCO-17
        for op_idx, coco_idx in self.OP18_TO_COCO17.items():

            if op_idx >= len(person_entry):
                continue

            kpt_index = int(person_entry[op_idx])

            if 0 <= kpt_index < len(all_keypoints):
                kp = all_keypoints[kpt_index]

                x, y, conf = kp[0], kp[1], kp[2]

                if (
                    conf >= self.conf_threshold
                    and 0 <= x < w_orig
                    and 0 <= y < h_orig
                ):
                    result[coco_idx] = [x, y, conf]
                    any_detected = True

        return result if any_detected else None

    def draw_skeleton(
        self,
        frame: np.ndarray,
        keypoints: np.ndarray = None
    ) -> np.ndarray:

        if keypoints is None:
            return frame

        annotated = frame.copy()

        connections = [
            (5, 7), (7, 9), (6, 8), (8, 10),
            (5, 6), (5, 11), (6, 12), (11, 12),
            (11, 13), (13, 15), (12, 14), (14, 16),
        ]

        for i, j in connections:
            if (
                keypoints[i][2] >= self.conf_threshold
                and keypoints[j][2] >= self.conf_threshold
            ):
                pt1 = (
                    int(keypoints[i][0]),
                    int(keypoints[i][1])
                )

                pt2 = (
                    int(keypoints[j][0]),
                    int(keypoints[j][1])
                )

                cv2.line(
                    annotated, pt1, pt2, (0, 255, 0), 2
                )

        for kp in keypoints:
            if kp[2] >= self.conf_threshold:
                cv2.circle(
                    annotated,
                    (int(kp[0]), int(kp[1])),
                    4,
                    (0, 0, 255),
                    -1
                )

        return annotated

    def get_name(self) -> str:
        return "OpenPose (Lightweight)"

    def release(self):
        self.model = None
        self.last_poses = None
        self.is_loaded = False

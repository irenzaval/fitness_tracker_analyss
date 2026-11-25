from abc import ABC, abstractmethod
import numpy as np


class PoseModel(ABC):

    COCO17_NAMES = [
        'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
        'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
        'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
        'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
    ]

    def __init__(self, conf_threshold: float = 0.5):
        self.conf_threshold = conf_threshold
        self.is_loaded = False
        self.keypoint_names = list(self.COCO17_NAMES)

    @abstractmethod
    def load(self):
        pass

    @abstractmethod
    def detect(self, frame: np.ndarray) -> np.ndarray | None:
        pass

    @abstractmethod
    def get_name(self) -> str:
        pass

    def release(self):
        self.is_loaded = False

    def __str__(self):
        return self.get_name()
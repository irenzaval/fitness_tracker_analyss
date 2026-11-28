import time
import numpy as np


class MetricsCollector:

    def __init__(self, window=30):
        self.window = window
        self.frame_times = []
        self.inference_times = []
        self._start_frame = None
        self._start_detect = None

    def start_frame(self):
        self._start_frame = time.perf_counter()

    def start_detect(self):
        self._start_detect = time.perf_counter()

    def end_detect(self):
        if self._start_detect is not None:
            elapsed = time.perf_counter() - self._start_detect

            self.inference_times.append(elapsed)

            if len(self.inference_times) > self.window:
                self.inference_times.pop(0)

            self._start_detect = None

    def end_frame(self):
        if self._start_frame is not None:
            self.frame_times.append(time.perf_counter())

            if len(self.frame_times) > self.window:
                self.frame_times.pop(0)

            self._start_frame = None

    @property
    def latency_ms(self):
        if not self.inference_times:
            return 0.0

        return float(np.mean(self.inference_times) * 1000)

    @property
    def fps(self):
        if len(self.frame_times) < 2:
            return 0.0

        elapsed = self.frame_times[-1] - self.frame_times[0]

        if elapsed <= 0:
            return 0.0

        return float((len(self.frame_times) - 1) / elapsed)

    def get_metrics(self):
        return {
            "fps": self.fps,
            "latency_ms": self.latency_ms
        }

    def reset(self):
        self.frame_times.clear()
        self.inference_times.clear()
        self._start_frame = None
        self._start_detect = None

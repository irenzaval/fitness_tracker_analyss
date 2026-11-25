import cv2

class VideoDataset:
    def __init__(self, video_paths):
        self.video_paths = video_paths

    def __iter__(self):
        for path in self.video_paths:
            cap = cv2.VideoCapture(path)
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                yield frame
            cap.release()
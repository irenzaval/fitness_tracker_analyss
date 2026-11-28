CONFIDENCE_THRESHOLD = 0.3

KNEE_ANGLE_DOWN = 90
KNEE_ANGLE_UP = 160
MIN_FRAMES_IN_PHASE = 3

OUTLIER_THRESHOLD_DEG = 10.0

SMOOTH_WINDOW = 5

WEIGHTS = {
    'accuracy': 0.30,
    'fps': 0.25,
    'latency': 0.20,
    'resources': 0.15,
    'robustness': 0.10,
}

MOVENET_MODEL_PATH = 'movenet_thunder.tflite'
OPENPOSE_MODEL_FOLDER = 'models/'
BLAZEPOSE_MODEL_PATH = 'pose_landmarker_full.task'

VIDEO_WIDTH = 1280
VIDEO_HEIGHT = 720
VIDEO_FPS = 30

MAX_FRAMES = 60
REFERENCE_MODEL = "OpenPose"
JOINT_TRIPLET = (11, 13, 15)

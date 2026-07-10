# ----------------------------------
# Model
# ----------------------------------

MODEL_PATH = "model/drowsiness_model.keras"


# ----------------------------------
# Camera
# ----------------------------------

CAMERA_INDEX = 0

FRAME_WIDTH = 640
FRAME_HEIGHT = 480


# ----------------------------------
# Image
# ----------------------------------

IMG_SIZE = (64, 64)


# ----------------------------------
# Drowsiness Detection
# ----------------------------------

EAR_THRESHOLD = 0.25

COUNTER_LIMIT = 20

EAR_BUFFER_SIZE = 5


# ----------------------------------
# Alarm
# ----------------------------------

ALARM_INTERVAL = 2      # seconds

ALARM_FREQUENCY = 2500  # Hz

ALARM_DURATION = 500    # milliseconds


# ----------------------------------
# Colors (BGR)
# ----------------------------------

GREEN = (0, 255, 0)

RED = (0, 0, 255)

YELLOW = (0, 255, 255)

WHITE = (255, 255, 255)

CYAN = (255, 255, 0)

BLACK = (40, 40, 40)
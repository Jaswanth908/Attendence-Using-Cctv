import os

# Base Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
KNOWN_FACES_DIR = os.path.join(DATA_DIR, 'known_faces')
DB_PATH = os.path.join(DATA_DIR, 'attendance.db')

# Camera Settings
CAMERA_ID = 0  # Default camera
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Recognition Settings
# Euclidean distance threshold: Lower is stricter.
# 0.6 is a good baseline for high precision (fewer false positives).
RECOGNITION_THRESHOLD = 0.7

# Preprocessing Settings
FACE_IMAGE_SIZE = 160 # InceptionResnetV1 input size
MARGIN = 0 # Margin for MTCNN crop

# Font Settings for Display
FONT_SCALE = 1
FONT_THICKNESS = 2
TEXT_COLOR = (0, 255, 0) # Green
UNKNOWN_COLOR = (0, 0, 255) # Red

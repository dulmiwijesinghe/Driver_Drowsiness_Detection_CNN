import cv2
import numpy as np
from config import IMG_SIZE


# ----------------------------------
# Eye Aspect Ratio (EAR)
# ----------------------------------

def calculate_ear(eye_points, landmarks, width, height):

    points = []

    for idx in eye_points:

        landmark = landmarks[idx]

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        points.append((x, y))

    A = np.linalg.norm(np.array(points[1]) - np.array(points[5]))
    B = np.linalg.norm(np.array(points[2]) - np.array(points[4]))
    C = np.linalg.norm(np.array(points[0]) - np.array(points[3]))

    if C == 0:
        return 0

    ear = (A + B) / (2 * C)

    return ear


# ----------------------------------
# Crop Eye
# ----------------------------------

def crop_eye(frame, landmarks, eye_points, width, height, padding=10):

    points = []

    for idx in eye_points:

        landmark = landmarks[idx]

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        points.append((x, y))

    points = np.array(points)

    x, y, w, h = cv2.boundingRect(points)

    x = max(0, x - padding)
    y = max(0, y - padding)

    w = min(frame.shape[1] - x, w + padding * 2)
    h = min(frame.shape[0] - y, h + padding * 2)

    eye = frame[y:y+h, x:x+w]

    return eye


# ----------------------------------
# Preprocess Eye Image
# ----------------------------------

def preprocess_eye(eye):

    eye = cv2.resize(eye, IMG_SIZE)

    eye = eye.astype(np.float32)

    eye /= 255.0

    eye = np.expand_dims(eye, axis=0)

    return eye
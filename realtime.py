import cv2
import numpy as np
from collections import deque

from config import (
    CAMERA_INDEX,
    FRAME_WIDTH,
    FRAME_HEIGHT,
    EAR_THRESHOLD,
    COUNTER_LIMIT,
    EAR_BUFFER_SIZE,
    GREEN,
    RED,
    WHITE
)

from face_mesh import (
    face_mesh,
    LEFT_EYE,
    RIGHT_EYE
)

from eye_utils import (
    calculate_ear,
    crop_eye
)

from predictor import predict_eyes

from alarm import Alarm


# -------------------------------
# Camera Setup
# -------------------------------

cap = cv2.VideoCapture(CAMERA_INDEX)

cap.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    FRAME_WIDTH
)

cap.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    FRAME_HEIGHT
)


if not cap.isOpened():

    print("Camera not opening")
    exit()


# -------------------------------
# Variables
# -------------------------------

alarm = Alarm()

counter = 0

ear_buffer = deque(
    maxlen=EAR_BUFFER_SIZE
)


# -------------------------------
# Main Loop
# -------------------------------

while True:

    ret, frame = cap.read()

    if not ret:
        break


    frame = cv2.flip(
        frame,
        1
    )

    height, width, _ = frame.shape


    # Convert BGR -> RGB

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    results = face_mesh.process(rgb)


    status = "NO FACE"


    if results.multi_face_landmarks:

        face_landmarks = results.multi_face_landmarks[0]

        landmarks = face_landmarks.landmark


        # EAR calculation

        left_ear = calculate_ear(
            LEFT_EYE,
            landmarks,
            width,
            height
        )


        right_ear = calculate_ear(
            RIGHT_EYE,
            landmarks,
            width,
            height
        )


        avg_ear = (
            left_ear + right_ear
        ) / 2


        ear_buffer.append(avg_ear)


        smooth_ear = np.mean(
            ear_buffer
        )


        # Crop eyes

        left_eye = crop_eye(
            frame,
            landmarks,
            LEFT_EYE,
            width,
            height
        )


        right_eye = crop_eye(
            frame,
            landmarks,
            RIGHT_EYE,
            width,
            height
        )


        prediction, model_status = predict_eyes(
            left_eye,
            right_eye
        )


        # Drowsiness Logic

        if smooth_ear < EAR_THRESHOLD:

            counter += 1

        else:

            counter = 0



        if counter >= COUNTER_LIMIT:

            status = "DROWSY"

            alarm.play()

            color = RED

        else:

            status = "AWAKE"

            color = GREEN



        # Display values

        cv2.putText(
            frame,
            f"EAR: {smooth_ear:.2f}",
            (20,40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            WHITE,
            2
        )


        cv2.putText(
            frame,
            f"STATUS: {status}",
            (20,80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color,
            2
        )


    else:

        cv2.putText(
            frame,
            "NO FACE DETECTED",
            (20,50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            RED,
            2
        )


    cv2.imshow(
        "Driver Drowsiness Detection",
        frame
    )


    key = cv2.waitKey(1)

    if key == 27:
        break



# -------------------------------
# Cleanup
# -------------------------------

cap.release()

cv2.destroyAllWindows()
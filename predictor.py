import numpy as np
from tensorflow.keras.models import load_model

from config import MODEL_PATH
from eye_utils import preprocess_eye


# ----------------------------------
# Load CNN Model
# ----------------------------------

model = load_model(
    "model/drowsiness_model.h5",
    compile=False
)

# ----------------------------------
# Predict Single Eye
# ----------------------------------

def predict_single_eye(eye):

    if eye is None or eye.size == 0:
        return None

    eye = preprocess_eye(eye)

    prediction = model.predict(eye, verbose=0)[0][0]

    return prediction


# ----------------------------------
# Predict Both Eyes
# ----------------------------------

def predict_eyes(left_eye, right_eye):

    left_pred = predict_single_eye(left_eye)
    right_pred = predict_single_eye(right_eye)

    if left_pred is None or right_pred is None:
        return None, "NO EYES"

    prediction = (left_pred + right_pred) / 2

    if prediction >= 0.5:
        status = "SLEEPY"
    else:
        status = "AWAKE"

    return prediction, status
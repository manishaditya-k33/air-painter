"""Paint in the air with your index finger."""
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

MODEL = Path(__file__).with_name("hand_landmarker.task")
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
INDEX_TIP = 8    # MediaPipe numbers the 21 points of a hand from 0 to 20
MIDDLE_TIP, MIDDLE_JOINT = 12, 10
COLOUR = (0, 255, 255)   # yellow, written as (blue, green, red)


def paint(canvas, previous, point):
    """Join the last fingertip position to the new one."""
    if previous is not None:
        cv2.line(canvas, previous, point, COLOUR, 8)


def combine(frame, canvas):
    """Copy the painted pixels on top of the camera picture."""
    painted = canvas.any(axis=2)
    frame[painted] = canvas[painted]
    return frame


def middle_finger_up(hand):
    # y grows downwards, so "higher on screen" means a smaller y
    return hand[MIDDLE_TIP].y < hand[MIDDLE_JOINT].y


def main():
    if not MODEL.exists():
        print("Downloading the hand model (only the first time)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL)

    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
    )

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        print("Could not open the camera. Close other apps that use it.")
        return

    canvas = None      # the painting
    previous = None    # where the finger was in the last frame

    with vision.HandLandmarker.create_from_options(options) as tracker:
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)   # act like a mirror

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = tracker.detect_for_video(image, int(time.monotonic() * 1000))

            if canvas is None:
                canvas = np.zeros_like(frame)

            point = None
            pen_down = False
            if result.hand_landmarks:
                hand = result.hand_landmarks[0]
                tip = hand[INDEX_TIP]
                height, width = frame.shape[:2]
                point = (int(tip.x * width), int(tip.y * height))
                pen_down = not middle_finger_up(hand)

            if pen_down:
                paint(canvas, previous, point)
                previous = point
            else:
                previous = None      # lift the pen

            frame = combine(frame, canvas)
            if point:
                # filled dot while drawing, ring while the pen is lifted
                cv2.circle(frame, point, 12, COLOUR, -1 if pen_down else 2)

            cv2.imshow("Air painter - c to clear, q to quit", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                canvas[:] = 0

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

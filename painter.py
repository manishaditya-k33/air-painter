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
ERASER = (0, 0, 0)       # black means "nothing painted here"
BUTTON_HEIGHT = 70
# (label, colour) - colours are written as (blue, green, red)
BUTTONS = [
    ("Yellow", (0, 255, 255)),
    ("Red", (0, 0, 255)),
    ("Green", (0, 255, 0)),
    ("Blue", (255, 0, 0)),
    ("Eraser", ERASER),
]


def draw_buttons(frame, selected):
    width = frame.shape[1] // len(BUTTONS)
    for i, (label, colour) in enumerate(BUTTONS):
        left, right = i * width, (i + 1) * width
        fill = colour if colour != ERASER else (200, 200, 200)
        cv2.rectangle(frame, (left, 0), (right, BUTTON_HEIGHT), fill, -1)
        cv2.putText(frame, label, (left + 10, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        if colour == selected:
            cv2.rectangle(frame, (left + 3, 3), (right - 3, BUTTON_HEIGHT - 3),
                          (255, 255, 255), 4)


def button_at(point, frame_width):
    """Return the colour of the button under the point, or None."""
    x, y = point
    if y > BUTTON_HEIGHT:
        return None
    width = frame_width // len(BUTTONS)
    index = max(0, min(x // width, len(BUTTONS) - 1))
    return BUTTONS[index][1]


def paint(canvas, previous, point, colour):
    """Join the last fingertip position to the new one."""
    if previous is not None:
        thickness = 40 if colour == ERASER else 8
        cv2.line(canvas, previous, point, colour, thickness)


def combine(frame, canvas):
    """Copy the painted pixels on top of the camera picture."""
    painted = canvas.any(axis=2)
    frame[painted] = canvas[painted]
    return frame


def save_painting(canvas):
    """Save only the artwork, on a dark background, without the camera picture."""
    background = np.full_like(canvas, 30)
    name = f"painting_{time.strftime('%Y%m%d_%H%M%S')}.png"
    cv2.imwrite(name, combine(background, canvas))
    print("Saved", name)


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
    colour = BUTTONS[0][1]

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

            # touching a button picks that colour instead of drawing
            if point:
                chosen = button_at(point, frame.shape[1])
                if chosen is not None:
                    colour = chosen
                    pen_down = False

            if pen_down:
                paint(canvas, previous, point, colour)
                previous = point
            else:
                previous = None      # lift the pen

            frame = combine(frame, canvas)
            draw_buttons(frame, colour)
            if point:
                # filled dot while drawing, ring while the pen is lifted
                shown = colour if colour != ERASER else (255, 255, 255)
                radius = 20 if colour == ERASER else 12
                cv2.circle(frame, point, radius, shown, -1 if pen_down else 2)

            cv2.imshow("Air painter - s to save, c to clear, q to quit", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                canvas[:] = 0
            if key == ord("s"):
                save_painting(canvas)

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

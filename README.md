# Air Painter

Paint in the air with your index finger. A webcam tracks your hand and draws what you trace.

![A painting made with Air Painter](painting.png)

## Run it

    py -m venv venv
    source venv/Scripts/activate
    python -m pip install -r requirements.txt
    python painter.py

The hand tracking model downloads on the first run.

## Controls

| Action | How |
| --- | --- |
| Draw | Index finger up, middle finger folded |
| Lift the pen | Raise the middle finger too |
| Pick a colour or eraser | Touch a button at the top |
| Save the painting | `s` |
| Clear | `c` |
| Quit | `q` |

## How it works

MediaPipe finds 21 points on your hand in each camera frame. OpenCV joins the
positions of the index fingertip into lines on a separate canvas, which is laid
over the camera picture.

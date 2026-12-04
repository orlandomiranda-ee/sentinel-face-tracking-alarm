# Sentinel Face-Tracking Alarm System

A desktop alarm system that watches a room through an ESP32-CAM, finds and follows a person's face with a pan-and-tilt camera mount, and sounds an alarm when motion and a face are both confirmed.

**Python, OpenCV, Tkinter, ESP32-CAM, Arduino Uno, servos, PIR sensor**

![Assembled Sentinel hardware with the ESP32-CAM on the pan-and-tilt mount, PIR sensor, battery pack and breadboard](images/hardware.jpg)

![Sentinel control app showing system status, camera view, servo positions, arm and disarm buttons, and event log](images/app.jpg)

![System architecture: ESP32-CAM video feeds the Python and OpenCV detection stack, which drives the Arduino pan-and-tilt servos](images/architecture.jpg)

## How it works

1. **Arm the system** from the Tkinter app. The Arduino runs a short sweep and moves the camera to its watch position.
2. **A PIR sensor detects motion** and the Arduino reports it to the app over serial.
3. **The camera searches for the person** by scanning smoothly across the room. The code also has a high security mode that snaps to the far side first and then steps through set positions. Its button is hidden in the current UI, so the app runs in low mode by default.
4. **Face detection runs on the ESP32-CAM video stream** using three detectors:
   - YuNet, a small neural network face detector, as the main detector
   - Haar cascades (frontal and profile faces) as a fast fallback
   - A HOG people detector that finds a body, then tilts the camera up to look for the face
5. **A CSRT tracker follows the face** between detections. The app turns the face position into pan and tilt commands, with a dead zone, step limits and a small look-ahead so the camera keeps up with someone walking.
6. **The alarm triggers** when a face is seen in several frames in a row after motion. The app plays a tone, flashes a warning on the video and logs the event until someone disarms it with the password.

All events (arming, motion, mode changes, triggers) are shown with timestamps in the app's event log.

## Hardware

| Part | Purpose |
|------|---------|
| ESP32-CAM | Video stream over Wi-Fi (standard CameraWebServer firmware) |
| Arduino Uno | Reads the PIR sensor and drives the servos |
| 2 hobby servos | Camera pan (D5) and tilt (D6) |
| PIR motion sensor | Motion trigger (D3) |

## Repository layout

```
alarm_app.py              Main app: video, detection, tracking, UI, alarm
config.example.py         Template for your local settings
requirements.txt          Python packages
models/                   YuNet face detection model and its license
arduino/
  sentinel_alarm/         Main Arduino sketch (serial protocol below)
  motion_test/            PIR and pan servo test
  servo_test/             Servo test
  tilt_test/              Tilt angle calibration
images/                   Photos and screenshots
```

## Serial protocol

The app and the Arduino talk over serial at 9600 baud.

| From app to Arduino | Meaning |
|---------------------|---------|
| `ARM`, `ARMED`, `DISARM` | Change system state |
| `CENTER` | Center the camera |
| `LOOKAT:<angle>` | Move pan servo to an angle |
| `ADJUST:<offset>` | Nudge pan by some degrees |
| `TILTTO:<angle>`, `TILT:<offset>` | Set or nudge tilt |

| From Arduino to app | Meaning |
|---------------------|---------|
| `READY` | Arduino booted |
| `MOTION:<angle>` | PIR fired |
| `ARMED_DONE` | Arming sweep finished |

## Running it

1. Flash the ESP32-CAM with the CameraWebServer example and connect it to your network.
2. Upload `arduino/sentinel_alarm/sentinel_alarm.ino` to the Arduino Uno.
3. Install the Python packages:
   ```
   pip install -r requirements.txt
   ```
4. Copy `config.example.py` to `config.py` and set the camera address, serial port and disarm password. `config.py` is ignored by git.
5. Start the app:
   ```
   python alarm_app.py
   ```

## Credits

- **YuNet face detection model** (`models/face_detection_yunet_2023mar.onnx`) by Shiqi Yu and contributors, from the [OpenCV Model Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet). MIT License, included in `models/LICENSE-YuNet`.
- **OpenCV** for the Haar cascades, HOG people detector and CSRT tracker. These come with the OpenCV install and are not included in this repository. OpenCV is Apache 2.0 licensed.
- **Python packages:** NumPy, Pillow, pySerial and pygame, installed separately through `requirements.txt`.

## License

My code in this repository is under the MIT License (see `LICENSE`). The YuNet model keeps its own MIT license.

## About

Orlando Miranda, B.S. Electrical and Computer Engineering, New Mexico State University, graduating May 2027.

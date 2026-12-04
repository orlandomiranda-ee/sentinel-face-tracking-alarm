"""
Sentinel Alarm System
Reliable face detection + tracking using 3-layer detection stack + CSRT tracker
"""

import cv2
import tkinter as tk
from tkinter import simpledialog, messagebox
import threading
import time
import urllib.request
import numpy as np
import serial
import serial.tools.list_ports
import pygame
import os
import datetime

# ── Configuration ─────────────────────────────────────────────────────────────
# Local settings (camera address, serial port, disarm password) live in
# config.py, which is not tracked by git. Copy config.example.py to config.py
# and fill in your own values.
try:
    import config
except ImportError:
    raise SystemExit("config.py not found. Copy config.example.py to config.py and edit it.")

ESP32_STREAM_URL      = f"http://{config.ESP32_HOST}:81/stream"
ESP32_CONFIG_URL      = f"http://{config.ESP32_HOST}/control"
SERIAL_BAUD           = 9600
ARDUINO_PORT_FALLBACK = config.ARDUINO_PORT
PASSWORD              = config.DISARM_PASSWORD
FLIP_HORIZONTAL       = False
FLIP_VERTICAL         = False
CANVAS_W, CANVAS_H    = 640, 480
YUNET_MODEL           = os.path.join(os.path.dirname(__file__), "models", "face_detection_yunet_2023mar.onnx")

# Tracking tuning
TRACKER_REACQUIRE_MS  = 400    # Re-run detector every N ms
SERVO_THROTTLE_MS     = 0.04   # Seconds between servo commands (~25 Hz)
H_GAIN                = 40     # Horizontal servo gain (degrees per unit deviation)
V_GAIN                = 28     # Vertical servo gain
MAX_DETECTION_MISSES  = 3      # Kill ghost tracker after this many consecutive detector misses
DEAD_ZONE             = 0.03   # Ignore deviation smaller than this
PREDICT_LEAD          = 0.12   # Seconds to look ahead when face is moving (feed-forward)
MAX_PAN_STEP_NEAR     = 2.0    # Max °/tick when face is near center (smooth)
MAX_PAN_STEP_FAR      = 8.0    # Max °/tick when face is far off center (catch-up)
MAX_TILT_STEP         = 2.5    # Max degrees the tilt servo moves per tick
SCAN_STEP             = 1      # Degrees per search-scan step
SCAN_STEP_MS          = 15     # ms between scan steps (~67°/sec)
HIGH_SNAP_DWELL_MS    = 1000   # ms to dwell at each snap position before moving
SNAP_SETTLE_MS        = 400    # ms after each advance before face detection can stop the snap
BODY_DETECT_MS        = 1000   # run HOG body detector at most once per second (slow)
BODY_FACE_SEARCH_S    = 2.5    # seconds to search for face after body detected
BODY_TILT_UP_DEG      = 12     # tilt up this many degrees when body found (to find face)
CAM_PAN_MIN           = 30
CAM_PAN_MAX           = 150
CAM_PAN_CENTER        = 90
CAM_TILT_MIN          = 0
CAM_TILT_MAX          = 80
CAM_TILT_ARMED        = 40     # Tilt position when armed
# ──────────────────────────────────────────────────────────────────────────────

def find_arduino_port():
    ports = serial.tools.list_ports.comports()
    for port in ports:
        if "usbmodem" in port.device or "usbserial" in port.device:
            return port.device
    return ARDUINO_PORT_FALLBACK


class FaceTracker:
    """
    2-layer face detector + CSRT tracker.
    Layer 1: YuNet DNN — best accuracy, works at distance and partial faces.
    Layer 2: Haar cascade — fast fallback for wide angles / low light.
    Detection always runs on a 320px-wide downscaled frame for speed;
    coordinates are scaled back to the original frame before returning.
    """

    def __init__(self):
        self.yunet = None
        if os.path.exists(YUNET_MODEL):
            try:
                self.yunet = cv2.FaceDetectorYN.create(
                    YUNET_MODEL, "", (320, 240),
                    score_threshold=0.75,
                    nms_threshold=0.3,
                    top_k=5
                )
                print("[Detector] YuNet loaded")
            except Exception as e:
                print(f"[Detector] YuNet failed: {e}")

        self.haar = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        print("[Detector] Haar frontal loaded")

        self.haar_profile = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_profileface.xml"
        )
        print("[Detector] Haar profile loaded")

        self.haar_upper = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_upperbody.xml"
        )
        print("[Detector] Haar upper-body loaded")

        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        print("[Detector] HOG body detector loaded")

        self.tracker      = None
        self.tracker_ok   = False
        self.tracker_lock = threading.Lock()

    def detect(self, frame):
        """Detect faces; returns list of (top, right, bottom, left) in original frame coords."""
        h, w  = frame.shape[:2]
        scale = w / 320.0
        small = cv2.resize(frame, (320, int(h / scale)))
        sh, sw = small.shape[:2]
        faces = []

        # ── Layer 1: YuNet ────────────────────────────────────────────────────
        if self.yunet is not None:
            try:
                self.yunet.setInputSize((sw, sh))
                _, dets = self.yunet.detect(small)
                if dets is not None:
                    for d in dets:
                        x1 = int(d[0] * scale)
                        y1 = int(d[1] * scale)
                        bw = int(d[2] * scale)
                        bh = int(d[3] * scale)
                        faces.append((y1, x1 + bw, y1 + bh, x1))
            except Exception as e:
                print(f"[YuNet] {e}")

        # ── Layer 2: Haar frontal fallback ────────────────────────────────────
        if not faces:
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            cv2.equalizeHist(gray, gray)
            dets = self.haar.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=12,
                minSize=(80, 80), flags=cv2.CASCADE_SCALE_IMAGE
            )
            for (x, y, bw, bh) in (dets if len(dets) else []):
                faces.append((int(y * scale), int((x + bw) * scale),
                              int((y + bh) * scale), int(x * scale)))

        # ── Layer 3: Haar profile (left + right side views) ───────────────────
        if not faces:
            if 'gray' not in locals():
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                cv2.equalizeHist(gray, gray)
            for flipped in (False, True):
                img = cv2.flip(gray, 1) if flipped else gray
                dets = self.haar_profile.detectMultiScale(
                    img, scaleFactor=1.1, minNeighbors=8,
                    minSize=(60, 60), flags=cv2.CASCADE_SCALE_IMAGE
                )
                for (x, y, bw, bh) in (dets if len(dets) else []):
                    if flipped:
                        x = small.shape[1] - x - bw
                    faces.append((int(y * scale), int((x + bw) * scale),
                                  int((y + bh) * scale), int(x * scale)))
                if faces:
                    break

        # ── Layer 4: Haar upper-body (catches back-of-head / turned away) ─────
        if not faces:
            dets = self.haar_upper.detectMultiScale(
                gray, scaleFactor=1.05, minNeighbors=6,
                minSize=(60, 80), flags=cv2.CASCADE_SCALE_IMAGE
            )
            for (x, y, bw, bh) in (dets if len(dets) else []):
                faces.append((int(y * scale), int((x + bw) * scale),
                              int((y + bh) * scale), int(x * scale)))

        return faces

    def detect_body(self, frame):
        """Detect people using HOG; returns list of (top, right, bottom, left)."""
        h, w = frame.shape[:2]
        scale = w / 320.0
        small = cv2.resize(frame, (320, int(h / scale)))
        try:
            rects, weights = self.hog.detectMultiScale(
                small, winStride=(8, 8), padding=(4, 4), scale=1.05)
        except Exception:
            return []
        bodies = []
        for i, (x, y, bw, bh) in enumerate(rects):
            if i < len(weights) and weights[i] < 0.7:
                continue
            bodies.append((int(y * scale), int((x + bw) * scale),
                           int((y + bh) * scale), int(x * scale)))
        return bodies


class CameraSettingsWindow:
    SETTINGS = [
        ("brightness", "Brightness", -2,  2,  0),
        ("contrast",   "Contrast",   -2,  2,  0),
        ("saturation", "Saturation", -2,  2,  0),
        ("quality",    "Quality",     4, 63, 10),
    ]

    def __init__(self, parent, config_url):
        self.config_url = config_url
        self.win = tk.Toplevel(parent)
        self.win.title("Camera Settings")
        self.win.configure(bg="#0a0a0a")
        self.win.resizable(False, False)
        self.win.attributes("-topmost", True)

        tk.Label(self.win, text="CAMERA SETTINGS",
                 font=("Courier New", 12, "bold"),
                 fg="#00ff88", bg="#0a0a0a").pack(pady=(12, 8), padx=20)

        self.vars = {}
        for var, label, mn, mx, default in self.SETTINGS:
            row = tk.Frame(self.win, bg="#0a0a0a")
            row.pack(fill="x", padx=20, pady=4)
            tk.Label(row, text=f"{label:<12}",
                     font=("Courier New", 10), fg="#9ca3af",
                     bg="#0a0a0a", width=12, anchor="w").pack(side="left")
            v = tk.IntVar(value=default)
            self.vars[var] = v
            val_lbl = tk.Label(row, text=str(default),
                               font=("Courier New", 10, "bold"),
                               fg="#ffffff", bg="#0a0a0a", width=4)
            val_lbl.pack(side="right")
            tk.Scale(row, from_=mn, to=mx, orient="horizontal",
                     variable=v, bg="#0a0a0a", fg="#ffffff",
                     highlightthickness=0, troughcolor="#374151",
                     activebackground="#00ff88", length=180, showvalue=False,
                     command=lambda val, vr=var, vl=val_lbl: self._on_change(vr, val, vl)
                     ).pack(side="left", padx=(8, 4))

        for name, label, default in [("awb", "Auto WB", 1), ("aec", "Auto Exp", 1)]:
            row = tk.Frame(self.win, bg="#0a0a0a")
            row.pack(fill="x", padx=20, pady=4)
            tk.Label(row, text=f"{label:<12}",
                     font=("Courier New", 10), fg="#9ca3af",
                     bg="#0a0a0a", width=12, anchor="w").pack(side="left")
            v = tk.IntVar(value=default)
            setattr(self, f"{name}_var", v)
            tk.Checkbutton(row, variable=v, bg="#0a0a0a",
                           activebackground="#0a0a0a", fg="#00ff88",
                           selectcolor="#111111",
                           command=lambda n=name: self._on_toggle(n)
                           ).pack(side="left", padx=8)

        tk.Button(self.win, text="APPLY ALL",
                  font=("Courier New", 10, "bold"),
                  bg="#00ff88", fg="#0a0a0a", relief="flat",
                  padx=16, pady=6,
                  command=self._apply_all).pack(pady=(8, 16))

    def _send(self, var, val):
        def _req():
            try:
                urllib.request.urlopen(
                    f"{self.config_url}?var={var}&val={val}", timeout=2)
            except Exception as e:
                print(f"[Camera] {var} error: {e}")
        threading.Thread(target=_req, daemon=True).start()

    def _on_change(self, var, val, lbl):
        lbl.config(text=str(val))
        self._send(var, int(float(val)))

    def _on_toggle(self, name):
        v = getattr(self, f"{name}_var").get()
        self._send(name, v)
        if name == "awb":
            self._send("awb_gain", v)
        if name == "aec":
            self._send("aec2", v)

    def _apply_all(self):
        for var, v in self.vars.items():
            self._send(var, v.get())
        self._on_toggle("awb")
        self._on_toggle("aec")


class AlarmSystem:
    def __init__(self):
        self.state            = "DISARMED"
        self.arduino          = None
        self.frame            = None
        self.frame_lock       = threading.Lock()
        self.running          = True
        self.flash_active     = False
        self.stream_connected = False
        self.last_frame_time  = 0
        self.tracked_faces    = []
        self.track_source     = "none"
        self.faces_lock       = threading.Lock()
        self.face_locked      = False
        self.last_adjust_time = 0
        self.cam_pan_est      = CAM_PAN_CENTER   # Python mirror of Arduino camPanTarget
        self.cam_tilt_est     = CAM_TILT_MAX     # starts down (disarmed)
        self.scan_mode          = False
        self.scan_endpoints_hit = 0
        self.scan_direction     = -1   # -1 toward MIN, +1 toward MAX
        self.last_scan_step_t   = 0.0
        self.last_face_time     = 0.0  # last time a face was seen while armed
        self._prev_cx           = None   # face center from previous servo tick (velocity feed-forward)
        self._prev_cy           = None
        self._prev_face_t       = 0.0
        self.security_mode       = "LOW"  # "LOW" or "HIGH"
        self.motion_pending      = False  # PIR fired, searching for face
        self._face_trigger_count = 0      # consecutive detections while motion_pending
        self._last_motion_time   = 0.0    # debounce: ignore PIR re-fires within window
        self._high_snap_mode     = False  # HIGH mode rapid position snapping
        self._high_snap_seq      = []     # list of pan positions to snap to
        self._high_snap_idx      = 0
        self._high_snap_t        = 0.0
        self._high_snap_confirm  = 0      # unique frames with face confirmed during snap
        self._high_snap_cfm_ft   = 0.0   # last_frame_time when confirm was last incremented
        self._snap_advance_pending = False  # timer fired, waiting one iteration before advancing
        self._snap_settle_until    = 0.0   # face detection ignored until servo settles here
        self._no_snap_until        = 0.0   # prevent snap restart after lock-on
        self._face_detected_this_arm = False  # face confirmed at least once since arming
        self.body_pending        = False  # body seen, tilted up hunting for face
        self.body_search_end     = 0.0   # give up face-after-body search at this time
        self.body_tilt_saved     = CAM_TILT_ARMED  # tilt to restore if face not found
        self.tracked_bodies      = []    # written by _body_detect_worker, read by UI + main worker
        self.settings_win     = None
        self.face_tracker     = FaceTracker()
        self._active_stream   = None
        self._stream_lock     = threading.Lock()

        pygame.mixer.init()
        self._generate_alarm_sound()
        self._connect_arduino()
        self._configure_esp32_camera()

        threading.Thread(target=self._stream_worker,    daemon=True).start()
        threading.Thread(target=self._stream_watchdog,  daemon=True).start()
        threading.Thread(target=self._detection_worker, daemon=True).start()
        threading.Thread(target=self._body_detect_worker, daemon=True).start()
        self._build_ui()

    # ── Arduino ───────────────────────────────────────────────────────────────

    def _connect_arduino(self):
        port = find_arduino_port()
        try:
            self.arduino = serial.Serial(port, SERIAL_BAUD, timeout=1)
            time.sleep(2)
            print(f"[Arduino] Connected on {port}")
        except Exception as e:
            print(f"[Arduino] Not connected ({e}) — demo mode")
            self.arduino = None

    def _send_arduino(self, cmd):
        if self.arduino and self.arduino.is_open:
            try:
                self.arduino.write((cmd + "\n").encode())
            except Exception as e:
                print(f"[Arduino] Send error: {e}")

    def _arduino_listener(self):
        while self.running:
            if self.arduino and self.arduino.is_open:
                try:
                    line = self.arduino.readline().decode().strip()
                    if line:
                        print(f"[Arduino] << {line}")
                    if line.startswith("MOTION:"):
                        try:
                            angle = int(line.split(":")[1])
                            self.root.after(0, self._on_motion, angle)
                        except (ValueError, IndexError):
                            print(f"[Arduino] Bad MOTION line: {line!r}")
                except Exception:
                    pass
            time.sleep(0.05)

    # ── ESP32 Config ──────────────────────────────────────────────────────────

    def _configure_esp32_camera(self):
        for var, val in [("framesize","6"),("quality","10"),("brightness","0"),
                         ("contrast","0"),("saturation","0"),
                         ("awb","1"),("awb_gain","1"),("aec","1"),("aec2","1")]:
            try:
                urllib.request.urlopen(
                    f"{ESP32_CONFIG_URL}?var={var}&val={val}", timeout=2)
                print(f"[ESP32] {var}={val}")
            except Exception as e:
                print(f"[ESP32] {var} failed: {e}")

    # ── Camera Stream ─────────────────────────────────────────────────────────

    def _stream_worker(self):
        while self.running:
            stream = None
            try:
                print("[Stream] Connecting...")
                req    = urllib.request.Request(
                    ESP32_STREAM_URL, headers={"Connection": "keep-alive"})
                stream = urllib.request.urlopen(req, timeout=10)
                with self._stream_lock:
                    self._active_stream = stream
                self.stream_connected = True
                print("[Stream] Connected!")
                buf = b""
                while self.running:
                    chunk = stream.read(4096)
                    if not chunk:
                        self.stream_connected = False
                        break
                    buf += chunk
                    if len(buf) > 65536:
                        last_soi = buf.rfind(b'\xff\xd8')
                        buf = buf[last_soi:] if last_soi != -1 else b""
                    s = buf.find(b'\xff\xd8')
                    e = buf.find(b'\xff\xd9', s + 2) if s != -1 else -1
                    if s != -1 and e != -1:
                        jpg   = buf[s:e + 2]
                        buf   = buf[e + 2:]
                        frame = cv2.imdecode(
                            np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                        if frame is not None:
                            if FLIP_HORIZONTAL and FLIP_VERTICAL:
                                frame = cv2.flip(frame, -1)
                            elif FLIP_HORIZONTAL:
                                frame = cv2.flip(frame, 1)
                            elif FLIP_VERTICAL:
                                frame = cv2.flip(frame, 0)
                            with self.frame_lock:
                                self.frame = frame
                                self.last_frame_time = time.time()
            except Exception as e:
                self.stream_connected = False
                print(f"[Stream] Error: {e} — retrying in 2s")
            finally:
                with self._stream_lock:
                    self._active_stream = None
                if stream:
                    try:
                        stream.close()
                    except Exception:
                        pass
                time.sleep(2)

    def _stream_watchdog(self):
        while self.running:
            time.sleep(5)
            if self.stream_connected and self.last_frame_time > 0:
                if time.time() - self.last_frame_time > 8:
                    print("[Stream] Frozen — forcing reconnect")
                    self.stream_connected = False
                    self.last_frame_time  = 0
                    with self._stream_lock:
                        s = self._active_stream
                    if s:
                        try:
                            s.close()
                        except Exception:
                            pass

    # ── Detection + Tracking Worker ───────────────────────────────────────────

    def _body_detect_worker(self):
        """Runs HOG body detection on a background thread so it never stalls the main loop."""
        while self.running:
            time.sleep(BODY_DETECT_MS / 1000.0)
            if not (self.state in ("ARMED", "TRIGGERED")
                    and (self.scan_mode or self._high_snap_mode or self.motion_pending)
                    and not self.tracked_faces):
                if not (self.scan_mode or self._high_snap_mode or self.motion_pending):
                    self.tracked_bodies = []
                continue
            with self.frame_lock:
                frame = self.frame.copy() if self.frame is not None else None
            if frame is None:
                continue
            try:
                bodies = self.face_tracker.detect_body(frame)
                self.tracked_bodies = bodies
            except Exception as e:
                print(f"[Body] Error: {e}")

    def _detection_worker(self):
        last_detect_t        = 0
        last_frame_t         = 0
        detection_miss_count = 0

        while self.running:
            # ── HIGH mode snap stepper ──────────────────────────────────────────
            # Advance runs here (top of loop) so it is not gated on frame delivery.
            # A one-iteration pending flag gives the detection worker one chance to
            # detect a face before the camera moves — prevents advancing past a face
            # that was just detected in the same iteration the timer fired.
            if self._high_snap_mode and self.state in ("ARMED", "TRIGGERED"):
                now_s = time.time()
                with self.faces_lock:
                    snap_face = bool(self.tracked_faces)

                if self.body_pending:
                    self._high_snap_t          = now_s
                    self._snap_advance_pending = False
                elif snap_face:
                    # Face visible — hold dwell timer so we don't advance
                    self._high_snap_t = now_s
                    if now_s >= self._snap_settle_until:
                        # Servo has reached position and face is stable — lock on
                        self._high_snap_mode       = False
                        self._high_snap_confirm    = 0
                        self._high_snap_cfm_ft     = 0.0
                        self._snap_advance_pending = False
                        self._no_snap_until        = now_s + 3.0
                        print("[HighSnap] Face confirmed after settle — stopping")
                    # else: still settling, hold but don't stop yet
                elif self._snap_advance_pending:
                    # Timer fired last iteration, still no face → advance now
                    self._snap_advance_pending = False
                    self._high_snap_confirm    = 0
                    self._high_snap_cfm_ft     = 0.0
                    if self._high_snap_idx < len(self._high_snap_seq):
                        target = self._high_snap_seq[self._high_snap_idx]
                        self.cam_pan_est = float(target)
                        self._send_arduino(f"LOOKAT:{target}")
                        self._high_snap_idx += 1
                        self._high_snap_t       = now_s
                        self._snap_settle_until = now_s + SNAP_SETTLE_MS / 1000.0
                    else:
                        self._high_snap_mode    = False
                        self._high_snap_confirm = 0
                        self._high_snap_cfm_ft  = 0.0
                        self.cam_pan_est        = float(CAM_PAN_CENTER)
                        self._send_arduino(f"LOOKAT:{CAM_PAN_CENTER}")
                        if self._face_detected_this_arm:
                            # Face was seen before — keep searching until disarm/alarm
                            self.last_face_time = time.time()
                        else:
                            # Initial snap found nothing — stop
                            self.motion_pending = False
                            self.last_face_time = 0.0
                        print("[HighSnap] No face found — returning to center")
                else:
                    # No face, no pending advance — check dwell timer
                    if now_s - self._high_snap_t >= HIGH_SNAP_DWELL_MS / 1000.0:
                        self._snap_advance_pending = True  # arm for next iteration

            # ── Scan stepper (runs every loop tick, independent of frame rate) ──
            if self.scan_mode and self.state in ("ARMED", "TRIGGERED"):
                now_s = time.time()
                if self.body_pending:
                    self.last_scan_step_t = now_s  # hold scan while hunting face after body
                elif now_s - self.last_scan_step_t >= SCAN_STEP_MS / 1000.0:
                    new_pan = self.cam_pan_est + SCAN_STEP * self.scan_direction
                    if new_pan <= CAM_PAN_MIN:
                        new_pan = CAM_PAN_MIN
                        if self.scan_direction == -1:
                            self.scan_endpoints_hit += 1
                        self.scan_direction = 1
                    elif new_pan >= CAM_PAN_MAX:
                        new_pan = CAM_PAN_MAX
                        if self.scan_direction == 1:
                            self.scan_endpoints_hit += 1
                        self.scan_direction = -1
                    if self.security_mode == "LOW" and self.scan_endpoints_hit >= 4:
                        self.scan_mode          = False
                        self.scan_endpoints_hit = 0
                        new_pan = CAM_PAN_CENTER
                        if self._face_detected_this_arm:
                            # Face was seen before — keep searching until disarm/alarm
                            self.last_face_time = time.time()
                        else:
                            # Initial scan found nothing — stop
                            self.motion_pending = False
                            self.last_face_time = 0.0
                        print("[Scan] LOW — 2 passes done, no face")
                    elif self.security_mode == "HIGH" and self.motion_pending and self.scan_endpoints_hit >= 2:
                        self.scan_endpoints_hit = 0
                        self.motion_pending     = False
                        new_pan = CAM_PAN_CENTER
                        print("[Scan] HIGH — no face after flip, centering")
                    self.cam_pan_est = new_pan
                    self._send_arduino(f"LOOKAT:{new_pan}")
                    self.last_scan_step_t = now_s

            with self.frame_lock:
                frame   = self.frame.copy() if self.frame is not None else None
                frame_t = self.last_frame_time

            if frame is None:
                time.sleep(0.03)
                continue

            # Skip if stream worker hasn't delivered a new frame yet
            if frame_t == last_frame_t:
                time.sleep(0.008)
                continue
            last_frame_t = frame_t

            try:
                now = time.time() * 1000  # ms

                # ── Update CSRT tracker on every new frame (fast) ─────────────
                tracker_face = None
                with self.face_tracker.tracker_lock:
                    if self.face_tracker.tracker is not None and self.face_tracker.tracker_ok:
                        ok, bbox = self.face_tracker.tracker.update(frame)
                        if ok:
                            x, y, bw, bh = [int(v) for v in bbox]
                            tracker_face = (y, x + bw, y + bh, x)
                        else:
                            self.face_tracker.tracker_ok = False
                            self.face_tracker.tracker     = None
                            self._prev_cx = None
                            print("[Tracker] Lost")

                # ── Run detector when tracker fails or timer fires ─────────────
                tracker_failed = tracker_face is None
                should_detect  = tracker_failed or (now - last_detect_t) > TRACKER_REACQUIRE_MS

                faces, source = [], "none"

                if should_detect:
                    detected      = self.face_tracker.detect(frame)
                    last_detect_t = now

                    if detected:
                        detection_miss_count = 0
                        best = max(detected, key=lambda f: (f[2] - f[0]) * (f[1] - f[3]))
                        top, right, bottom, left = best
                        bw = right - left
                        bh = bottom - top
                        with self.face_tracker.tracker_lock:
                            self.face_tracker.tracker    = cv2.TrackerCSRT_create()
                            self.face_tracker.tracker_ok = self.face_tracker.tracker.init(
                                frame, (left, top, bw, bh))
                        faces, source = [best], "detector"
                    elif tracker_face:
                        detection_miss_count += 1
                        if detection_miss_count >= MAX_DETECTION_MISSES:
                            print(f"[Tracker] Ghost after {detection_miss_count} misses — killing")
                            with self.face_tracker.tracker_lock:
                                self.face_tracker.tracker    = None
                                self.face_tracker.tracker_ok = False
                            detection_miss_count = 0
                        else:
                            faces, source = [tracker_face], "tracker"
                    else:
                        detection_miss_count = 0
                        with self.face_tracker.tracker_lock:
                            self.face_tracker.tracker    = None
                            self.face_tracker.tracker_ok = False
                elif tracker_face:
                    faces, source = [tracker_face], "tracker"

                with self.faces_lock:
                    self.tracked_faces = faces
                    self.track_source  = source

                # ── React to body detections from background HOG worker ────────
                now_s_body = time.time()
                bodies = self.tracked_bodies  # written by _body_detect_worker
                if faces and self.body_pending:
                    self.body_pending = False
                    self.tracked_bodies = []
                    print("[Body] Face found — locking on")
                elif self.body_pending and now_s_body > self.body_search_end:
                    self.body_pending = False
                    self.tracked_bodies = []
                    self.cam_tilt_est = self.body_tilt_saved
                    self._send_arduino(f"TILTTO:{int(round(self.body_tilt_saved))}")
                    print("[Body] No face found — restoring tilt, resuming")
                elif bodies and not faces and not self.body_pending:
                    best = max(bodies, key=lambda b: (b[2] - b[0]) * (b[1] - b[3]))
                    top, right, bottom, left = best
                    fw, fh = frame.shape[1], frame.shape[0]
                    cx = (left + right) // 2
                    h_dev = (cx / fw) - 0.5
                    if abs(h_dev) > DEAD_ZONE:
                        target_pan = self.cam_pan_est - h_dev * H_GAIN
                        target_pan = max(CAM_PAN_MIN, min(CAM_PAN_MAX, target_pan))
                        self.cam_pan_est = target_pan
                        self._send_arduino(f"LOOKAT:{int(round(target_pan))}")
                    self.body_tilt_saved = self.cam_tilt_est
                    new_tilt = max(CAM_TILT_MIN, self.cam_tilt_est - BODY_TILT_UP_DEG)
                    self.cam_tilt_est = new_tilt
                    self._send_arduino(f"TILTTO:{int(round(new_tilt))}")
                    self.body_pending    = True
                    self.body_search_end = now_s_body + BODY_FACE_SEARCH_S
                    print(f"[Body] Detected — tilting up {BODY_TILT_UP_DEG}° to find face")


                # ── Time-based scan trigger ───────────────────────────────────
                if self.state in ("ARMED", "TRIGGERED"):
                    if faces:
                        self.last_face_time          = time.time()
                        self._face_detected_this_arm = True
                    elif (not self.scan_mode and not self._high_snap_mode
                          and self.last_face_time > 0
                          and time.time() >= self._no_snap_until):
                        elapsed = time.time() - self.last_face_time
                        if elapsed > 1.5:
                            if self.security_mode == "HIGH":
                                print(f"[HighSnap] Face absent {elapsed:.1f}s — starting snap search")
                                self._start_high_snap()
                            else:
                                print(f"[Scan] Face absent {elapsed:.1f}s — starting scan")
                                self.scan_endpoints_hit = 0
                                self._start_search_scan()

                # ── Cancel scan / snap when face is reacquired ────────────────
                if self.scan_mode and faces:
                    self.scan_mode = False
                    self.scan_endpoints_hit = 0
                    print("[Scan] Target reacquired — stopping scan")

                # ── Face + pending motion → confirm then trigger alarm ─────────
                if faces and self.state == "ARMED" and self.motion_pending:
                    self._face_trigger_count += 1
                    if self._face_trigger_count >= 3:
                        self._face_trigger_count = 0
                        self.root.after(0, self._on_triggered, 90)
                else:
                    self._face_trigger_count = 0

                # ── Servo tracking — proportional + velocity feed-forward ─────
                if faces and self.state in ("ARMED", "TRIGGERED") and not self.scan_mode:
                    now_s = time.time()
                    if now_s - self.last_adjust_time >= SERVO_THROTTLE_MS:
                        top, right, bottom, left = faces[0]
                        cx    = (left + right) // 2
                        cy    = (top  + bottom) // 2
                        fw, fh = frame.shape[1], frame.shape[0]

                        h_dev = (cx / fw) - 0.5
                        v_dev = (cy / fh) - 0.5

                        # Velocity feed-forward: predict where face will be in PREDICT_LEAD seconds
                        dt = now_s - self._prev_face_t
                        if self._prev_cx is not None and 0 < dt < 0.5:
                            vel_h = ((cx - self._prev_cx) / fw) / dt
                            vel_v = ((cy - self._prev_cy) / fh) / dt
                            h_dev = h_dev + vel_h * PREDICT_LEAD
                            v_dev = v_dev + vel_v * PREDICT_LEAD

                        self._prev_cx     = cx
                        self._prev_cy     = cy
                        self._prev_face_t = now_s

                        if abs(h_dev) > DEAD_ZONE:
                            target_pan  = self.cam_pan_est - h_dev * H_GAIN
                            target_pan  = max(CAM_PAN_MIN, min(CAM_PAN_MAX, target_pan))
                            # Scale step limit: small near center, large when catching up
                            t           = min(1.0, abs(h_dev) / 0.25)
                            max_step    = MAX_PAN_STEP_NEAR + t * (MAX_PAN_STEP_FAR - MAX_PAN_STEP_NEAR)
                            delta_pan   = max(-max_step, min(max_step, target_pan - self.cam_pan_est))
                            self.cam_pan_est += delta_pan
                            cmd_pan = int(round(self.cam_pan_est))
                            self._send_arduino(f"LOOKAT:{cmd_pan}")

                        if abs(v_dev) > DEAD_ZONE:
                            target_tilt = self.cam_tilt_est + v_dev * V_GAIN
                            target_tilt = max(CAM_TILT_MIN, min(CAM_TILT_MAX, target_tilt))
                            delta_tilt  = max(-MAX_TILT_STEP, min(MAX_TILT_STEP, target_tilt - self.cam_tilt_est))
                            self.cam_tilt_est += delta_tilt
                            cmd_tilt = int(round(self.cam_tilt_est))
                            self._send_arduino(f"TILTTO:{cmd_tilt}")

                        self.last_adjust_time = now_s

                        if self.state == "TRIGGERED" and not self.face_locked:
                            self.face_locked = True
                            print(f"[Face] Locked source={source}")

            except Exception as e:
                print(f"[Detection] Error: {e}")

    # ── Search Scan ───────────────────────────────────────────────────────────

    def _start_search_scan(self):
        if self.state not in ("ARMED", "TRIGGERED"):
            return
        if self.scan_mode:
            return
        self.scan_mode          = True
        self.scan_endpoints_hit = 0
        self.scan_direction     = -1   # start by sweeping toward pan minimum
        self.last_scan_step_t   = 0.0
        print("[Scan] Starting 2-pass search scan")

    def _build_high_snap_seq(self):
        # Two full passes: from initial jump position → center → far end → center → back
        pan = self.cam_pan_est
        if pan >= CAM_PAN_CENTER + 20:      # near right → center, left, center, right
            self._high_snap_seq = [CAM_PAN_CENTER, CAM_PAN_MIN + 10,
                                   CAM_PAN_CENTER, CAM_PAN_MAX - 10]
        elif pan <= CAM_PAN_CENTER - 20:    # near left → center, right, center, left
            self._high_snap_seq = [CAM_PAN_CENTER, CAM_PAN_MAX - 10,
                                   CAM_PAN_CENTER, CAM_PAN_MIN + 10]
        else:                               # near center → left, right, left, right
            self._high_snap_seq = [CAM_PAN_MIN + 10, CAM_PAN_MAX - 10,
                                   CAM_PAN_MIN + 10, CAM_PAN_MAX - 10]
        self._high_snap_idx = 0

    def _start_high_snap(self):
        if self.state not in ("ARMED", "TRIGGERED"):
            return
        # Clear stale face state so a pre-snap detection doesn't immediately stop the sequence
        with self.faces_lock:
            self.tracked_faces = []
        with self.face_tracker.tracker_lock:
            self.face_tracker.tracker    = None
            self.face_tracker.tracker_ok = False
        self._high_snap_mode       = True
        self._high_snap_t          = time.time()
        self._high_snap_confirm    = 0
        self._high_snap_cfm_ft     = 0.0
        self._snap_advance_pending = False
        self._snap_settle_until    = time.time() + SNAP_SETTLE_MS / 1000.0
        self._build_high_snap_seq()
        print("[HighSnap] Starting rapid position search")

    # ── Sound ─────────────────────────────────────────────────────────────────

    def _generate_alarm_sound(self):
        sr  = 44100
        dur = 0.4
        t   = np.linspace(0, dur, int(sr * dur), False)
        w   = (np.sin(2 * np.pi * 880 * t) * 32767).astype(np.int16)
        self.alarm_sound = pygame.sndarray.make_sound(np.column_stack([w, w]))

    def _play_alarm_loop(self):
        while self.state == "TRIGGERED":
            self.alarm_sound.play()
            time.sleep(0.5)

    # ── State Machine ─────────────────────────────────────────────────────────

    def arm(self):
        if self.state != "DISARMED":
            return
        self.state = "ARMING"
        self._update_status("ARMING...", "#f59e0b")
        self._send_arduino("ARM")
        self.root.after(4000, self._finish_arming)

    def _finish_arming(self):
        self.state                   = "ARMED"
        self.scan_mode               = False
        self._high_snap_mode         = False
        self._high_snap_confirm      = 0
        self._high_snap_cfm_ft       = 0.0
        self._snap_advance_pending   = False
        self._snap_settle_until      = 0.0
        self._face_detected_this_arm = False
        self.body_pending            = False
        self.tracked_bodies          = []
        self.motion_pending          = False
        self._face_trigger_count   = 0
        self.last_face_time        = 0.0
        self._last_motion_time     = time.time()   # suppress PIR for 1s after arm
        self.cam_pan_est         = CAM_PAN_CENTER
        self.cam_tilt_est        = CAM_TILT_ARMED
        self._update_status("ARMED", "#ef4444")
        self._send_arduino("ARMED")
        print("[State] ARMED")

    def disarm(self):
        if self.state == "DISARMED":
            return
        pwd = simpledialog.askstring(
            "Disarm System", "Enter password:", show="*", parent=self.root)
        if pwd == PASSWORD:
            self._do_disarm()
        else:
            messagebox.showerror("Access Denied", "Incorrect password!", parent=self.root)

    def _do_disarm(self):
        self.state               = "DISARMED"
        self.face_locked             = False
        self.flash_active            = False
        self.scan_mode               = False
        self._high_snap_mode         = False
        self._high_snap_confirm      = 0
        self._high_snap_cfm_ft       = 0.0
        self._snap_advance_pending   = False
        self._snap_settle_until      = 0.0
        self._face_detected_this_arm = False
        self.body_pending            = False
        self.tracked_bodies          = []
        self.motion_pending        = False
        self._face_trigger_count   = 0
        self.last_face_time        = 0.0
        self.cam_pan_est    = CAM_PAN_CENTER
        self.cam_tilt_est = CAM_TILT_MAX
        pygame.mixer.stop()
        self._update_status("DISARMED", "#22c55e")
        self._send_arduino("DISARM")
        print("[State] DISARMED")

    def _on_triggered(self, angle=90):
        if self.state == "TRIGGERED":
            return
        self.state        = "TRIGGERED"
        self.face_locked  = False
        self.flash_active = True
        self._update_status("⚠  INTRUDER DETECTED  ⚠", "#ef4444")
        self._send_arduino(f"LOOKAT:{angle}")
        threading.Thread(target=self._play_alarm_loop, daemon=True).start()
        self._flash_overlay()
        print(f"[State] TRIGGERED at {angle}°")

    def _on_motion(self, angle=90):
        if self.state != "ARMED":
            return
        now = time.time()
        if now - self._last_motion_time < 1.0:
            print(f"[Motion] debounced (PIR re-fire {now - self._last_motion_time:.2f}s after last)")
            return
        self._last_motion_time   = now
        self.motion_pending      = True
        self._face_trigger_count = 0
        self._log_event(f"Motion detected ~{angle}°", "motion")
        if self.security_mode == "LOW":
            self.scan_mode = False   # force fresh scan even if one is in progress
            self._start_search_scan()
        else:  # HIGH — flip to opposite side fast then continue snap search
            target = (CAM_PAN_MIN + 10) if self.cam_pan_est >= CAM_PAN_CENTER else (CAM_PAN_MAX - 10)
            self.cam_pan_est = float(target)
            self._send_arduino(f"LOOKAT:{target}")
            if self._high_snap_mode:
                self._build_high_snap_seq()   # rebuild from new position
                self._high_snap_t = time.time()
            else:
                self._start_high_snap()
        print(f"[Motion] {self.security_mode} mode — PIR at ~{angle}°")

    def _set_mode(self, mode):
        self.security_mode = mode
        if mode == "LOW":
            if hasattr(self, "btn_mode_low"):
                self.btn_mode_low.config(bg="#3fb950", fg="#0d1117", text="● LOW",
                                         highlightbackground="#3fb950", highlightthickness=2)
                self.btn_mode_high.config(bg="#30363d", fg="#4b5563", text="HIGH",
                                          highlightbackground="#30363d", highlightthickness=2)
            if self.state == "ARMED":
                self.scan_mode       = False
                self._high_snap_mode = False
                self.motion_pending  = False
        else:
            if hasattr(self, "btn_mode_low"):
                self.btn_mode_low.config(bg="#30363d", fg="#4b5563", text="LOW",
                                         highlightbackground="#30363d", highlightthickness=2)
                self.btn_mode_high.config(bg="#f85149", fg="#0d1117", text="● HIGH",
                                          highlightbackground="#f85149", highlightthickness=2)
        self._log_event(f"Mode → {mode}", "info")
        print(f"[Mode] {mode}")

    def _test_trigger(self):
        self.state = "ARMED"
        self._on_triggered(90)

    def _open_camera_settings(self):
        if self.settings_win and self.settings_win.win.winfo_exists():
            self.settings_win.win.lift()
            return
        self.settings_win = CameraSettingsWindow(self.root, ESP32_CONFIG_URL)

    # ── UI Helpers ────────────────────────────────────────────────────────────

    def _log_event(self, text, tag="info"):
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        entry = f"{ts}  {text}\n"
        self.log_text.config(state="normal")
        self.log_text.insert("1.0", entry, tag)
        lines = int(float(self.log_text.index("end")))
        if lines > 52:
            self.log_text.delete("52.0", "end")
        self.log_text.config(state="disabled")

    def _draw_servo_bar(self, canvas, value, min_val, max_val, color):
        canvas.delete("all")
        w, h = 140, 8
        pct    = max(0.0, min(1.0, (value - min_val) / (max_val - min_val)))
        fill_w = int(pct * w)
        if fill_w > 0:
            canvas.create_rectangle(0, 0, fill_w, h, fill=color, outline="")
        mid = int((CAM_PAN_CENTER - min_val) / (max_val - min_val) * w)
        canvas.create_line(mid, 0, mid, h, fill="#30363d", width=1)

    # ── UI ────────────────────────────────────────────────────────────────────

    def _build_ui(self):
        BG     = "#0d1117"
        PANEL  = "#161b22"
        BORDER = "#30363d"
        TEXT   = "#e6edf3"
        MUTED  = "#8b949e"
        GREEN  = "#3fb950"
        RED    = "#f85149"
        BLUE   = "#58a6ff"
        PURPLE = "#bc8cff"

        self.root = tk.Tk()
        self.root.title("Sentinel Alarm System")
        self.root.configure(bg=BG)
        self.root.resizable(False, False)

        # ── Title Bar ────────────────────────────────────────────────────
        title_bar = tk.Frame(self.root, bg=PANEL, pady=10)
        title_bar.pack(fill="x")
        left_title = tk.Frame(title_bar, bg=PANEL)
        left_title.pack(side="left", padx=16)
        tk.Label(left_title, text="⬡",
                 font=("Helvetica Neue", 18, "bold"),
                 fg=BLUE, bg=PANEL).pack(side="left")
        tk.Label(left_title, text=" SENTINEL",
                 font=("Helvetica Neue", 16, "bold"),
                 fg=TEXT, bg=PANEL).pack(side="left")
        tk.Label(left_title, text="  ALARM SYSTEM",
                 font=("Helvetica Neue", 11),
                 fg=MUTED, bg=PANEL).pack(side="left")
        tk.Button(title_bar, text="⚙  Camera",
                  font=("Helvetica Neue", 10),
                  bg=BORDER, fg="#4b5563",
                  activebackground="#3d444d", activeforeground="#374151",
                  highlightbackground=BORDER, highlightthickness=0,
                  relief="flat", padx=12, pady=5, cursor="hand2",
                  command=self._open_camera_settings).pack(side="right", padx=16)
        tk.Frame(self.root, bg=BLUE, height=2).pack(fill="x")

        # ── Main content ──────────────────────────────────────────────────
        main = tk.Frame(self.root, bg=BG)
        main.pack(fill="both", padx=12, pady=12)

        # ── Left: Video ───────────────────────────────────────────────────
        video_col = tk.Frame(main, bg=BG)
        video_col.pack(side="left")
        border_wrap = tk.Frame(video_col, bg=BORDER, padx=2, pady=2)
        border_wrap.pack()
        self.canvas = tk.Canvas(border_wrap, width=CANVAS_W, height=CANVAS_H,
                                bg="#090d12", highlightthickness=0)
        self.canvas.pack()
        self.no_stream_text = self.canvas.create_text(
            CANVAS_W//2, CANVAS_H//2,
            text="Connecting to camera...",
            font=("Helvetica Neue", 14), fill="#3d444d")
        self._canvas_img_id = self.canvas.create_image(0, 0, anchor="nw")
        self.overlay = self.canvas.create_rectangle(
            0, 0, CANVAS_W, CANVAS_H, fill="red", stipple="gray25", state="hidden")
        self.alert_text = self.canvas.create_text(
            CANVAS_W//2, 50, text="⚠  INTRUDER DETECTED  ⚠",
            font=("Helvetica Neue", 20, "bold"), fill="white", state="hidden")

        # ── Right: Control Panel ──────────────────────────────────────────
        ctrl = tk.Frame(main, bg=PANEL, width=260)
        ctrl.pack(side="right", fill="y", padx=(12, 0))
        ctrl.pack_propagate(False)

        p = {"padx": 16}

        # System status
        sf = tk.Frame(ctrl, bg=PANEL)
        sf.pack(fill="x", pady=(16, 0), **p)
        tk.Label(sf, text="SYSTEM STATUS",
                 font=("Helvetica Neue", 8), fg=MUTED, bg=PANEL,
                 anchor="w").pack(fill="x")
        self.status_label = tk.Label(sf, text="● DISARMED",
                                     font=("Helvetica Neue", 18, "bold"),
                                     fg=GREEN, bg=PANEL, anchor="w")
        self.status_label.pack(fill="x", pady=(4, 12))

        tk.Frame(ctrl, bg=BORDER, height=1).pack(fill="x")

        # Indicators
        ind = tk.Frame(ctrl, bg=PANEL)
        ind.pack(fill="x", **p, pady=(10, 0))
        ind.columnconfigure(0, weight=1)
        ind.columnconfigure(1, weight=1)
        tk.Label(ind, text="STREAM", font=("Helvetica Neue", 8),
                 fg=MUTED, bg=PANEL, anchor="w").grid(row=0, column=0, sticky="w")
        self.stream_label = tk.Label(ind, text="◌  No signal",
                                     font=("Helvetica Neue", 9, "bold"),
                                     fg=MUTED, bg=PANEL, anchor="e")
        self.stream_label.grid(row=0, column=1, sticky="e")
        tk.Label(ind, text="FACE", font=("Helvetica Neue", 8),
                 fg=MUTED, bg=PANEL, anchor="w").grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.face_label = tk.Label(ind, text="◌  None",
                                   font=("Helvetica Neue", 9, "bold"),
                                   fg=MUTED, bg=PANEL, anchor="e")
        self.face_label.grid(row=1, column=1, sticky="e", pady=(6, 0))

        tk.Frame(ctrl, bg=BORDER, height=1).pack(fill="x", pady=(10, 0))

        # Servo gauges
        sv = tk.Frame(ctrl, bg=PANEL)
        sv.pack(fill="x", **p, pady=(10, 0))
        tk.Label(sv, text="SERVOS", font=("Helvetica Neue", 8),
                 fg=MUTED, bg=PANEL, anchor="w").pack(fill="x")

        pan_row = tk.Frame(sv, bg=PANEL)
        pan_row.pack(fill="x", pady=(8, 0))
        tk.Label(pan_row, text="PAN", font=("Courier New", 9),
                 fg=MUTED, bg=PANEL, width=4, anchor="w").pack(side="left")
        self.pan_bar = tk.Canvas(pan_row, width=140, height=8,
                                 bg="#21262d", highlightthickness=0)
        self.pan_bar.pack(side="left", padx=(6, 6))
        self.pan_val = tk.Label(pan_row, text="90°",
                                font=("Courier New", 9, "bold"),
                                fg=TEXT, bg=PANEL, width=4, anchor="e")
        self.pan_val.pack(side="right")

        tilt_row = tk.Frame(sv, bg=PANEL)
        tilt_row.pack(fill="x", pady=(6, 0))
        tk.Label(tilt_row, text="TILT", font=("Courier New", 9),
                 fg=MUTED, bg=PANEL, width=4, anchor="w").pack(side="left")
        self.tilt_bar = tk.Canvas(tilt_row, width=140, height=8,
                                  bg="#21262d", highlightthickness=0)
        self.tilt_bar.pack(side="left", padx=(6, 6))
        self.tilt_val = tk.Label(tilt_row, text="80°",
                                 font=("Courier New", 9, "bold"),
                                 fg=TEXT, bg=PANEL, width=4, anchor="e")
        self.tilt_val.pack(side="right")

        tk.Frame(ctrl, bg=BORDER, height=1).pack(fill="x", pady=(10, 0))

        # ARM / DISARM
        ab = tk.Frame(ctrl, bg=PANEL)
        ab.pack(fill="x", **p, pady=(10, 0))
        tk.Button(ab, text="ARM",
                  font=("Helvetica Neue", 12, "bold"),
                  bg=RED, fg="#0d1117",
                  activebackground="#da3633", activeforeground="#0d1117",
                  highlightbackground=RED, highlightthickness=2,
                  relief="flat", pady=10, cursor="hand2",
                  command=self.arm).pack(side="left", fill="x", expand=True, padx=(0, 5))
        tk.Button(ab, text="DISARM",
                  font=("Helvetica Neue", 12, "bold"),
                  bg="#e6edf3", fg="#0d1117",
                  activebackground="#c9d1d9", activeforeground="#0d1117",
                  highlightbackground="#e6edf3", highlightthickness=0,
                  relief="flat", pady=10, cursor="hand2",
                  command=self.disarm).pack(side="right", fill="x", expand=True)

        tk.Frame(ctrl, bg=BORDER, height=1).pack(fill="x", pady=(10, 0))

        # Security mode (temporarily hidden)
        # mf = tk.Frame(ctrl, bg=PANEL)
        # mf.pack(fill="x", **p, pady=(10, 0))
        # tk.Label(mf, text="SECURITY MODE",
        #          font=("Helvetica Neue", 8), fg=MUTED, bg=PANEL,
        #          anchor="w").pack(fill="x")
        # mb = tk.Frame(mf, bg=PANEL)
        # mb.pack(fill="x", pady=(6, 0))
        # self.btn_mode_low = tk.Button(
        #     mb, text="● LOW",
        #     font=("Helvetica Neue", 10, "bold"),
        #     bg=GREEN, fg="#0d1117",
        #     activebackground="#2ea043", activeforeground="#0d1117",
        #     highlightbackground=GREEN, highlightthickness=0,
        #     relief="flat", pady=7, cursor="hand2",
        #     command=lambda: self._set_mode("LOW"))
        # self.btn_mode_low.pack(side="left", fill="x", expand=True, padx=(0, 5))
        # self.btn_mode_high = tk.Button(
        #     mb, text="HIGH",
        #     font=("Helvetica Neue", 10, "bold"),
        #     bg=BORDER, fg="#4b5563",
        #     activebackground="#3d444d", activeforeground="#374151",
        #     highlightbackground=BORDER, highlightthickness=2,
        #     relief="flat", pady=7, cursor="hand2",
        #     command=lambda: self._set_mode("HIGH"))
        # self.btn_mode_high.pack(side="right", fill="x", expand=True)

        tk.Frame(ctrl, bg=BORDER, height=1).pack(fill="x", pady=(10, 0))

        # Event log
        lf = tk.Frame(ctrl, bg=PANEL)
        lf.pack(fill="both", expand=True, **p, pady=(10, 0))
        tk.Label(lf, text="EVENT LOG",
                 font=("Helvetica Neue", 8), fg=MUTED, bg=PANEL,
                 anchor="w").pack(fill="x")
        log_bg = tk.Frame(lf, bg="#090d12", padx=8, pady=6)
        log_bg.pack(fill="both", expand=True, pady=(6, 0))
        self.log_text = tk.Text(log_bg,
                                font=("Courier New", 9),
                                bg="#090d12", fg=MUTED,
                                relief="flat", state="disabled",
                                wrap="word", cursor="arrow",
                                spacing1=2, spacing3=2)
        self.log_text.pack(fill="both", expand=True)
        self.log_text.tag_config("armed",    foreground=RED)
        self.log_text.tag_config("disarmed", foreground=GREEN)
        self.log_text.tag_config("trigger",  foreground=RED)
        self.log_text.tag_config("motion",   foreground="#d29922")
        self.log_text.tag_config("info",     foreground=MUTED)

        tk.Frame(ctrl, bg=BORDER, height=1).pack(fill="x", pady=(10, 8))

        tk.Button(ctrl, text="▶  Test Trigger",
                  font=("Helvetica Neue", 10),
                  bg="#1f1535", fg="#7c3aed",
                  activebackground="#2d1f4e", activeforeground="#6d28d9",
                  highlightbackground="#7c3aed", highlightthickness=2,
                  relief="flat", pady=8, cursor="hand2",
                  command=self._test_trigger).pack(fill="x", padx=16, pady=(0, 16))

        threading.Thread(target=self._arduino_listener, daemon=True).start()
        self._update_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.mainloop()

    def _update_status(self, text, color):
        self.status_label.config(text=f"● {text}", fg=color)
        low = text.lower()
        if "disarmed" in low:
            tag = "disarmed"
        elif "intruder" in low or "triggered" in low:
            tag = "trigger"
        elif "armed" in low or "arming" in low:
            tag = "armed"
        else:
            tag = "info"
        self._log_event(text, tag)

    def _flash_overlay(self):
        if not self.flash_active or self.state != "TRIGGERED":
            self.canvas.itemconfig(self.overlay,    state="hidden")
            self.canvas.itemconfig(self.alert_text, state="hidden")
            return
        cur = self.canvas.itemcget(self.overlay, "state")
        self.canvas.itemconfig(self.overlay,
                               state="hidden" if cur == "normal" else "normal")
        self.canvas.itemconfig(self.alert_text,
                               state="hidden" if cur == "normal" else "normal")
        self.root.after(350, self._flash_overlay)

    def _update_ui(self):
        self.stream_label.config(
            text="●  Active" if self.stream_connected else "◌  No signal",
            fg="#3fb950"   if self.stream_connected else "#8b949e")

        bar_color = ("#f85149" if self.state == "TRIGGERED"
                     else "#3fb950" if self.state in ("ARMED", "ARMING")
                     else "#58a6ff")
        self._draw_servo_bar(self.pan_bar,  self.cam_pan_est,
                             CAM_PAN_MIN,  CAM_PAN_MAX,  bar_color)
        self._draw_servo_bar(self.tilt_bar, self.cam_tilt_est,
                             CAM_TILT_MIN, CAM_TILT_MAX, bar_color)
        self.pan_val.config(text=f"{int(self.cam_pan_est)}°")
        self.tilt_val.config(text=f"{int(self.cam_tilt_est)}°")

        with self.frame_lock:
            frame = self.frame.copy() if self.frame is not None else None

        if frame is not None:
            self.canvas.itemconfig(self.no_stream_text, state="hidden")

            fh, fw = frame.shape[:2]
            sx = CANVAS_W / fw
            sy = CANVAS_H / fh

            # Scale to display size first so annotations and cvtColor work on fewer pixels
            display = cv2.resize(frame, (CANVAS_W, CANVAS_H)) if (fw != CANVAS_W or fh != CANVAS_H) else frame

            with self.faces_lock:
                faces  = list(self.tracked_faces)
                source = self.track_source

            bodies = list(self.tracked_bodies)
            for (top, right, bottom, left) in bodies:
                l, t, r, b = int(left*sx), int(top*sy), int(right*sx), int(bottom*sy)
                cv2.rectangle(display, (l, t), (r, b), (0, 140, 255), 2)
                cv2.putText(display, "BODY", (l + 2, t - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 140, 255), 1)

            if faces:
                col     = "#f85149" if self.state == "TRIGGERED" else "#3fb950"
                src_txt = "T" if source == "tracker" else "D"
                self.face_label.config(text=f"●  Face [{src_txt}]", fg=col)
            elif bodies:
                self.face_label.config(text="◌  Body", fg="#f59e0b")
            else:
                self.face_label.config(text="◌  None", fg="#8b949e")

            for i, (top, face_right, bottom, left) in enumerate(faces):
                if self.state == "TRIGGERED":
                    color, lbl = (0, 0, 220), "INTRUDER"
                elif self.state == "ARMED":
                    color, lbl = (0, 200, 0), "TRACKING"
                else:
                    color, lbl = (0, 180, 255), "DETECTED"

                l, t, r, b = int(left*sx), int(top*sy), int(face_right*sx), int(bottom*sy)
                cv2.rectangle(display, (l, t), (r, b), color, 2)
                cl = 15
                for x, dx in [(l, 1), (r, -1)]:
                    for y, dy in [(t, 1), (b, -1)]:
                        cv2.line(display, (x, y), (x+dx*cl, y), color, 3)
                        cv2.line(display, (x, y), (x, y+dy*cl), color, 3)
                ly = t - 10 if t > 20 else b + 20
                (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(display, (l, ly-th-4), (l+tw+4, ly+4), color, -1)
                cv2.putText(display, lbl, (l+2, ly),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                if i == 0:
                    cx = (l + r) // 2
                    cy = (t + b) // 2
                    cv2.drawMarker(display, (cx, cy), color, cv2.MARKER_CROSS, 20, 2)

            rgb   = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
            photo = self._cv2_to_tk(rgb)
            self.canvas.itemconfig(self._canvas_img_id, image=photo)
            self.canvas.photo = photo
        else:
            self.canvas.itemconfig(self.no_stream_text, state="normal")

        self.root.after(33, self._update_ui)

    @staticmethod
    def _cv2_to_tk(frame_rgb):
        from PIL import Image, ImageTk
        return ImageTk.PhotoImage(image=Image.fromarray(frame_rgb))

    def _on_close(self):
        self.running   = False
        self.scan_mode = False
        self.cam_pan_est  = CAM_PAN_CENTER
        self.cam_tilt_est = CAM_TILT_ARMED
        self._send_arduino("CENTER")
        time.sleep(0.4)  # let Arduino receive the command before port closes
        pygame.mixer.quit()
        if self.arduino and self.arduino.is_open:
            self.arduino.close()
        self.root.destroy()


if __name__ == "__main__":
    app = AlarmSystem()

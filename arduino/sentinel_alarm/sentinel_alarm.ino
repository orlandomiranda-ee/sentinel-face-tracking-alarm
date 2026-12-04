/*
  Sentinel Alarm System — Arduino Uno
  ─────────────────────────────────────
  Pins:
    D3  → PIR motion sensor (signal)
    D5  → Servo 1 (Camera pan)
    D6  → Servo 2 (Camera tilt)

  Serial commands FROM Python:
    ARM            → arming animation (camera pan sweep)
    ARMED          → begin active monitoring
    DISARM         → stop, camera down
    CENTER         → return camera to center position
    LOOKAT:<angle> → snap camera pan to angle
    ADJUST:<offset>→ nudge camera pan by offset degrees
    TILTTO:<angle> → set tilt to absolute angle
    TILT:<offset>  → nudge tilt by offset degrees

  Serial messages TO Python:
    READY           → boot confirmation
    MOTION:<angle>  → PIR triggered; Python handles scan/alarm logic
    ARMED_DONE      → arming animation complete
*/

#include <Servo.h>

// ── Pins ──────────────────────────────────────────────────────────────────────
#define PIR_PIN            3
#define SERVO_CAM_PAN_PIN  5
#define SERVO_CAM_TILT_PIN 6

// ── Camera positions ──────────────────────────────────────────────────────────
#define CAM_DOWN_TILT      80
#define CAM_LEVEL_TILT     40
#define CAM_CENTER_PAN     90

// ── Camera pan limits ─────────────────────────────────────────────────────────
#define CAM_PAN_MIN        30
#define CAM_PAN_MAX        150
#define CAM_TILT_MIN       0
#define CAM_TILT_MAX       80
#define CAM_STEP_MAX       2
#define CAM_TILT_STEP_MAX  2
#define CAM_UPDATE_MS      10

// ── Arming animation ──────────────────────────────────────────────────────────
#define ARM_SWEEP_STEP     1
#define ARM_SWEEP_DELAY_MS 20

// ── PIR polling ───────────────────────────────────────────────────────────────
#define PIR_CHECK_MS       50       // ms between PIR polls

// ─────────────────────────────────────────────────────────────────────────────

enum SystemState { DISARMED, ARMING, ARMED, TRIGGERED };
SystemState state = DISARMED;

Servo servoCamPan;
Servo servoCamTilt;

int  camPanAngle   = CAM_CENTER_PAN;
int  camPanTarget  = CAM_CENTER_PAN;
int  camTiltAngle  = CAM_DOWN_TILT;
int  camTiltTarget = CAM_DOWN_TILT;

// Arming sweep state
int  armPanAngle   = CAM_CENTER_PAN;
int  armSweepDir   = 1;
int  armSweepCount = 0;

bool pirArmed = true;  // re-arms after PIR goes LOW

unsigned long lastCamTime   = 0;
unsigned long lastTiltTime  = 0;
unsigned long lastArmTime   = 0;
unsigned long lastPirTime   = 0;
unsigned long lastLoopTime  = 0;

// ── Setup ─────────────────────────────────────────────────────────────────────
void setup() {
  Serial.begin(9600);

  pinMode(PIR_PIN, INPUT);

  servoCamPan.attach(SERVO_CAM_PAN_PIN);
  servoCamTilt.attach(SERVO_CAM_TILT_PIN);

  servoCamPan.write(CAM_CENTER_PAN);
  servoCamTilt.write(CAM_DOWN_TILT);

  delay(500);
  Serial.println("READY");
}

// ── Main Loop ─────────────────────────────────────────────────────────────────
void loop() {
  unsigned long now = millis();
  if (now - lastLoopTime < 10) return;
  lastLoopTime = now;

  readSerial();
  updateCameraPan();
  updateCameraTilt();

  switch (state) {
    case DISARMED:  break;
    case ARMING:    break;
    case ARMED:     doPirCheck();    break;
    case TRIGGERED: break;
  }
}

// ── Serial Handler ────────────────────────────────────────────────────────────
void readSerial() {
  if (!Serial.available()) return;
  String cmd = Serial.readStringUntil('\n');
  cmd.trim();

  if (cmd == "ARM") {
    state         = ARMING;
    pirArmed      = false;
    camPanTarget  = CAM_CENTER_PAN;
    camTiltTarget = CAM_LEVEL_TILT;
    Serial.println("ARMED_DONE");

  } else if (cmd == "ARMED") {
    state    = ARMED;
    pirArmed = true;

  } else if (cmd == "DISARM") {
    state    = DISARMED;
    pirArmed = false;
    camPanTarget  = CAM_CENTER_PAN;
    camTiltTarget = CAM_TILT_MAX;

  } else if (cmd == "CENTER") {
    camPanTarget  = CAM_CENTER_PAN;
    camTiltTarget = CAM_LEVEL_TILT;

  } else if (cmd.startsWith("LOOKAT:")) {
    int angle    = constrain(cmd.substring(7).toInt(), CAM_PAN_MIN, CAM_PAN_MAX);
    camPanTarget = angle;

  } else if (cmd.startsWith("ADJUST:")) {
    int offset   = cmd.substring(7).toInt();
    camPanTarget = constrain(camPanTarget + offset, CAM_PAN_MIN, CAM_PAN_MAX);

  } else if (cmd.startsWith("TILTTO:")) {
    int angle     = cmd.substring(7).toInt();
    camTiltTarget = constrain(angle, CAM_TILT_MIN, CAM_TILT_MAX);

  } else if (cmd.startsWith("TILT:")) {
    int offset    = cmd.substring(5).toInt();
    camTiltTarget = constrain(camTiltTarget + offset, CAM_TILT_MIN, CAM_TILT_MAX);
  }
}

// ── Smooth Camera Pan ─────────────────────────────────────────────────────────
void updateCameraPan() {
  unsigned long now = millis();
  if (now - lastCamTime < CAM_UPDATE_MS) return;
  lastCamTime = now;

  if (camPanAngle == camPanTarget) return;

  int diff = camPanTarget - camPanAngle;
  int step = constrain(diff, -CAM_STEP_MAX, CAM_STEP_MAX);
  camPanAngle += step;
  servoCamPan.write(camPanAngle);
}

// ── Smooth Camera Tilt ────────────────────────────────────────────────────────
void updateCameraTilt() {
  unsigned long now = millis();
  if (now - lastTiltTime < CAM_UPDATE_MS) return;
  lastTiltTime = now;

  if (camTiltAngle == camTiltTarget) return;

  int diff = camTiltTarget - camTiltAngle;
  int step = constrain(diff, -CAM_TILT_STEP_MAX, CAM_TILT_STEP_MAX);
  camTiltAngle += step;
  servoCamTilt.write(camTiltAngle);
}

// ── Arming Animation — camera pan sweep ──────────────────────────────────────
void doArmingSweep() {
  unsigned long now = millis();
  if (now - lastArmTime < ARM_SWEEP_DELAY_MS) return;
  lastArmTime = now;

  armPanAngle += armSweepDir * ARM_SWEEP_STEP;
  camPanTarget = armPanAngle;

  if (armPanAngle >= CAM_PAN_MAX) {
    armPanAngle = CAM_PAN_MAX;
    armSweepDir = -1;
    armSweepCount++;
  } else if (armPanAngle <= CAM_PAN_MIN) {
    armPanAngle = CAM_PAN_MIN;
    armSweepDir = 1;
    armSweepCount++;
  }

  // 2 full sweeps = 4 reversals
  if (armSweepCount >= 4) {
    state        = ARMED;
    camPanTarget = CAM_CENTER_PAN;
    Serial.println("ARMED_DONE");
  }
}

// ── PIR Motion Check ─────────────────────────────────────────────────────────
void doPirCheck() {
  unsigned long now = millis();
  if (now - lastPirTime < PIR_CHECK_MS) return;
  lastPirTime = now;

  bool high = digitalRead(PIR_PIN) == HIGH;

  if (high && pirArmed) {
    pirArmed = false;
    Serial.print("MOTION:");
    Serial.println(camPanAngle);   // report actual current pan angle
  } else if (!high) {
    pirArmed = true;               // re-arm once signal drops
  }
}

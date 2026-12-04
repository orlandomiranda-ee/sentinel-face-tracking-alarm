/*
  Motion Sensor Test — PIR 2-pass camera sweep
  ──────────────────────────────────────────────
  Pins:
    D3  → PIR motion sensor
    D5  → Camera pan servo

  When motion is detected the camera does 2 full passes (left→right→left),
  then idles at center. COOLDOWN_MS prevents re-triggering mid-sweep.
*/

#include <Servo.h>

#define PIR_PIN            3
#define SERVO_CAM_PAN_PIN  5

#define SCAN_MIN           30     // Left limit (degrees)
#define SCAN_MAX           150    // Right limit
#define SCAN_CENTER        90
#define SWEEP_SPEED_MS     12     // ms per degree

#define COOLDOWN_MS        3000   // Ignore PIR for this long after a sweep

Servo servoCamPan;

int  panAngle    = SCAN_CENTER;
bool sweeping    = false;
unsigned long cooldownStart = 0;

void setup() {
  Serial.begin(9600);
  pinMode(PIR_PIN, INPUT);
  servoCamPan.attach(SERVO_CAM_PAN_PIN);
  servoCamPan.write(SCAN_CENTER);
  delay(500);
  Serial.println("READY");
}

void loop() {
  if (sweeping) return;

  bool inCooldown = (millis() - cooldownStart) < COOLDOWN_MS;
  if (!inCooldown && digitalRead(PIR_PIN) == HIGH) {
    Serial.println("MOTION — starting sweep");
    doSweep();
    cooldownStart = millis();
  }
}

void moveTo(int target) {
  int dir = (target > panAngle) ? 1 : -1;
  while (panAngle != target) {
    panAngle += dir;
    servoCamPan.write(panAngle);
    delay(SWEEP_SPEED_MS);
  }
}

void doSweep() {
  sweeping = true;
  // Pass 1: center → left → right
  moveTo(SCAN_MIN);
  moveTo(SCAN_MAX);
  // Pass 2: right → left → center
  moveTo(SCAN_MIN);
  moveTo(SCAN_CENTER);
  sweeping = false;
  Serial.println("SWEEP DONE");
}

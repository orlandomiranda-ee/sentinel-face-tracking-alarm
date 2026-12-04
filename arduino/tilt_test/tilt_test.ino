/*
  Camera Tilt Test
  Opens Serial Monitor at 9600 baud
  Type a number (0-180) and press Enter to move the tilt servo
  to that angle. Use it to find the tilt angle you want for CAM_TILT_ARMED.
*/

#include <Servo.h>

Servo servoCamTilt;

void setup() {
  Serial.begin(9600);
  servoCamTilt.attach(6);
  servoCamTilt.write(0);
  Serial.println("Camera Tilt Test Ready");
  Serial.println("Type angle (0-180) and press Enter:");
}

void loop() {
  if (Serial.available()) {
    int angle = Serial.parseInt();
    if (angle >= 0 && angle <= 180) {
      servoCamTilt.write(angle);
      Serial.print("Moved to: ");
      Serial.println(angle);
    }
  }
}

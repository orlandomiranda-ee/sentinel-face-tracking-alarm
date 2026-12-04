/*
  Servo Test Sketch
  - D3: Radar servo — slow sweep 20° to 160°
  - D5: Camera pan servo — moves left/right every 3 seconds
  - D6: Camera tilt servo — holds at 90°

  Upload this, open Serial Monitor at 9600 baud
  and watch both servos move.
*/

#include <Servo.h>

Servo servoRadar;
Servo servoCamPan;
Servo servoCamTilt;

int radarAngle = 40;
int radarDir   = 1;
int camAngle   = 45;

unsigned long lastRadarTime = 0;
unsigned long lastCamTime   = 0;

void setup() {
  Serial.begin(9600);
  servoRadar.attach(3);
  servoCamPan.attach(5);
  servoCamTilt.attach(6);

  servoRadar.write(90);
  servoCamPan.write(90);
  servoCamTilt.write(90);
  delay(1000);

  Serial.println("Servo test running...");
}

void loop() {
  unsigned long now = millis();

  // Radar: slow sweep 40-170 (shifted right slightly)
  if (now - lastRadarTime >= 40) {
    lastRadarTime = now;
    radarAngle += radarDir;
    if (radarAngle >= 180) radarDir = -1;
    if (radarAngle <= 0)  radarDir =  1;
    servoRadar.write(radarAngle);
  }

  // Camera pan: swing between 45 and 135 every 3 seconds
  if (now - lastCamTime >= 3000) {
    lastCamTime = now;
    camAngle = (camAngle == 45) ? 135 : 45;
    servoCamPan.write(camAngle);
    Serial.print("CamPan moving to: ");
    Serial.println(camAngle);
  }
}

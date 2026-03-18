#include <Servo.h>

Servo myServo;

int redLED = 8;
int greenLED = 4;
int speakerPin = 10;
int servoPin = 13;

void setup() {
  Serial.begin(9600);
  pinMode(redLED, OUTPUT);
  pinMode(greenLED, OUTPUT);
  pinMode(speakerPin, OUTPUT);
  myServo.attach(servoPin);
  
  // Default state - red light on
  digitalWrite(redLED, HIGH);
  digitalWrite(greenLED, LOW);
  myServo.write(0);
}

void loop() {
  if (Serial.available() > 0) {
    String command = Serial.readStringUntil('\n');
    command.trim();
    
    if (command == "ACTIVATE") {
      // Red off, green on
      digitalWrite(redLED, LOW);
      digitalWrite(greenLED, HIGH);
      
      // Beep
      tone(speakerPin, 1500, 500);
      
      // Actuate servo
      myServo.write(90);
      delay(1000);
      myServo.write(0);
      
      // Back to default
      delay(500);
      digitalWrite(greenLED, LOW);
      digitalWrite(redLED, HIGH);
    }
  }
}

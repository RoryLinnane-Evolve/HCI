import argparse
import threading
import time

import serial
from dotenv import load_dotenv

from config import HCIConfig
from camera import FaceDetector
from ai_face_recogniser import FaceRecogniser

load_dotenv()
ser = serial.Serial('/dev/ttyACM0', 9600, timeout=1)


def main():
    config = HCIConfig()
    recogniser = FaceRecogniser(config)
    detector = FaceDetector(config)

    parser = argparse.ArgumentParser()
    parser.add_argument("--add-face", action="store_true", help="Enrol a new face from the camera stream")
    args = parser.parse_args()

    if args.add_face:
        detector.enrol(recogniser)
        return

    def on_face_detected(face_image):
        if not recogniser.is_known(face_image):
            print("Face detected but not recognised.")
            return
        print("Known face recognised!")
        activate()

    t = threading.Thread(target=lambda: detector.run(on_face_detected), daemon=True)
    t.start()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass



def activate():
    ser.write(b'ACTIVATE\n')
    print("Door open sequence activated!")


if __name__ == "__main__":
    main()

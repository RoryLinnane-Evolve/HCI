import argparse
import threading
import time

from dotenv import load_dotenv

from config import HCIConfig
from camera import FaceDetector
from ai_face_recogniser import FaceRecogniser
from hardware import Door, Speaker

load_dotenv()


def main():
    config = HCIConfig()
    recogniser = FaceRecogniser(config)
    door = Door(config)
    speaker = Speaker(config)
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
        door.open_door()
        speaker.play_sound()

    t = threading.Thread(target=lambda: detector.run(on_face_detected), daemon=True)
    t.start()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

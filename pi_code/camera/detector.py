import time
import cv2

from config import HCIConfig
from camera.stream import MjpegStream
from ai_face_recogniser.encoder import encode_known_faces


class FaceDetector:
    def __init__(self, config: HCIConfig):
        self.config = config
        self._cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )

    def _detect(self, frame):
        small = cv2.resize(frame, (480, 480))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        return self._cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4)

    def _crop(self, frame, faces):
        scale_x = frame.shape[1] / 480
        scale_y = frame.shape[0] / 480
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        x, y, w, h = int(x * scale_x), int(y * scale_y), int(w * scale_x), int(h * scale_y)
        pad = int(max(w, h) * 0.4)
        cx, cy = x + w // 2, y + h // 2
        half_w = max(w, h * 3 // 4) // 2 + pad
        half_h = max(h, w * 4 // 3) // 2 + pad
        x1, y1 = max(cx - half_w, 0), max(cy - half_h, 0)
        x2, y2 = min(cx + half_w, frame.shape[1]), min(cy + half_h, frame.shape[0])
        return frame[y1:y2, x1:x2]

    def run(self, on_face_detected):
        """Main loop — calls on_face_detected(face_image) after dwell time elapses."""
        last_face_time = 0.0
        face_first_seen = None

        while True:
            print(f"Connecting to {self.config.stream_url} ...")
            try:
                for frame in MjpegStream(self.config.stream_url).frames():
                    faces = self._detect(frame)
                    print(f"Frame shape: {frame.shape}, Faces: {len(faces)}")

                    if len(faces) == 0:
                        face_first_seen = None
                        continue

                    now = time.time()
                    if face_first_seen is None:
                        face_first_seen = now

                    if (now - face_first_seen >= self.config.face_dwell_time
                            and now - last_face_time >= self.config.face_cooldown):
                        last_face_time = now
                        face_first_seen = None
                        on_face_detected(self._crop(frame, faces))

                print("Stream ended, reconnecting in 2s...")
            except Exception as e:
                print(f"Stream error: {e}, reconnecting in 2s...")
            time.sleep(2)

    def enrol(self, recogniser=None):
        """Capture a new face, save to known_faces/, re-encode, and optionally reload the recogniser."""
        self.config.known_faces_dir.mkdir(parents=True, exist_ok=True)
        print(f"Add-face mode. Hold a face in front of the camera for {self.config.face_dwell_time}s...")

        face_first_seen = None
        while True:
            print(f"Connecting to {self.config.stream_url} ...")
            try:
                for frame in MjpegStream(self.config.stream_url).frames():
                    faces = self._detect(frame)

                    if len(faces) == 0:
                        face_first_seen = None
                        print("No face detected...")
                        continue

                    now = time.time()
                    if face_first_seen is None:
                        face_first_seen = now
                        print("Face detected — hold still...")

                    remaining = self.config.face_dwell_time - (now - face_first_seen)
                    if remaining > 0:
                        print(f"Capturing in {remaining:.1f}s...")
                        continue

                    face_image = self._crop(frame, faces)
                    filename = self.config.known_faces_dir / f"face_{int(now)}.jpg"
                    cv2.imwrite(str(filename), face_image)
                    print(f"Saved {filename}. Re-encoding...")
                    encode_known_faces(self.config.known_faces_dir, self.config.encodings_path)
                    if recogniser is not None:
                        recogniser.reload()
                    print("Done. New face enrolled.")
                    return

            except Exception as e:
                print(f"Stream error: {e}, reconnecting in 2s...")
            time.sleep(2)

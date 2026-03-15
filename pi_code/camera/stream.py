import urllib.request
import numpy as np
import cv2


class MjpegStream:
    def __init__(self, url: str):
        self.url = url

    def frames(self):
        """Yield decoded BGR frames from the MJPEG stream."""
        stream = urllib.request.urlopen(self.url, timeout=10)
        buf = b""
        connected = False
        while True:
            chunk = stream.read(4096)
            if not chunk:
                break
            buf += chunk
            while True:
                start = buf.find(b'\xff\xd8')
                end = buf.find(b'\xff\xd9')
                if start == -1:
                    buf = b""
                    break
                if end == -1 or end <= start:
                    buf = buf[start:]
                    break
                jpg = buf[start:end + 2]
                buf = buf[end + 2:]
                frame = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8), cv2.IMREAD_COLOR)
                if frame is not None:
                    if not connected:
                        print("Stream connected.")
                        connected = True
                    yield frame

from io import BytesIO
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from camera.stream import MjpegStream


def _encode_jpeg(frame):
    """Encode a numpy frame to JPEG bytes."""
    _, buf = cv2.imencode(".jpg", frame)
    return buf.tobytes()


def _make_mjpeg(*frames):
    """Concatenate multiple JPEG frames into a fake MJPEG byte stream."""
    return b"".join(_encode_jpeg(f) for f in frames)


class FakeStream:
    """Fake socket-like stream that reads from bytes."""
    def __init__(self, data: bytes):
        self._buf = BytesIO(data)

    def read(self, n):
        return self._buf.read(n)


def _patch_url(data: bytes):
    return patch("camera.stream.urllib.request.urlopen", return_value=FakeStream(data))


def test_yields_single_frame():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    data = _make_mjpeg(frame)

    with _patch_url(data):
        frames = list(MjpegStream("fake://url").frames())

    assert len(frames) == 1
    assert frames[0].shape == (100, 100, 3)


def test_yields_multiple_frames():
    frames_in = [
        np.zeros((100, 100, 3), dtype=np.uint8),
        np.full((100, 100, 3), 128, dtype=np.uint8),
        np.ones((100, 100, 3), dtype=np.uint8) * 255,
    ]
    data = _make_mjpeg(*frames_in)

    with _patch_url(data):
        frames_out = list(MjpegStream("fake://url").frames())

    assert len(frames_out) == 3


def test_skips_garbage_before_jpeg_start():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    jpeg = _encode_jpeg(frame)
    garbage = b"\x00\x01\x02\x03\x04"
    data = garbage + jpeg

    with _patch_url(data):
        frames = list(MjpegStream("fake://url").frames())

    assert len(frames) == 1


def test_empty_stream_yields_no_frames():
    with _patch_url(b""):
        frames = list(MjpegStream("fake://url").frames())

    assert frames == []


def test_frames_are_bgr_numpy_arrays():
    frame = np.zeros((80, 60, 3), dtype=np.uint8)
    data = _make_mjpeg(frame)

    with _patch_url(data):
        frames = list(MjpegStream("fake://url").frames())

    assert frames[0].dtype == np.uint8
    assert frames[0].ndim == 3
    assert frames[0].shape[2] == 3

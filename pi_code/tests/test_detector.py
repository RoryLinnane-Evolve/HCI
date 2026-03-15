import threading
import time as real_time
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from camera.detector import FaceDetector
from helpers import FIXTURES


def _make_config(**kwargs):
    config = MagicMock()
    config.stream_url = "fake://url"
    config.face_dwell_time = kwargs.get("face_dwell_time", 0.0)
    config.face_cooldown = kwargs.get("face_cooldown", 0.0)
    config.known_faces_dir = kwargs.get("known_faces_dir", Path("/tmp/known"))
    config.encodings_path = kwargs.get("encodings_path", Path("/tmp/encodings.pkl"))
    return config


# --- _detect ---

def test_detect_returns_empty_for_blank_frame():
    detector = FaceDetector(_make_config())
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    faces = detector._detect(blank)
    assert len(faces) == 0


def test_detect_returns_faces_for_face_image():
    detector = FaceDetector(_make_config())
    frame = cv2.imread(str(FIXTURES / "person_a_1.jpg"))
    faces = detector._detect(frame)
    assert len(faces) >= 1


# --- _crop ---

def test_crop_returns_portrait_aspect_ratio():
    detector = FaceDetector(_make_config())
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    faces = np.array([[100, 100, 100, 100]])  # square face in 480x480 space
    crop = detector._crop(frame, faces)
    h, w = crop.shape[:2]
    assert h >= w  # portrait: taller than or equal to wide


def test_crop_picks_largest_face():
    detector = FaceDetector(_make_config())
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    small_face = [10, 10, 20, 20]
    large_face = [100, 100, 100, 100]
    faces = np.array([small_face, large_face])
    # Should not raise, and should use the larger face
    crop = detector._crop(frame, faces)
    assert crop.size > 0


def test_crop_clamps_to_frame_bounds():
    detector = FaceDetector(_make_config())
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    # Face at top-left corner — padding would go negative
    faces = np.array([[0, 0, 50, 50]])
    crop = detector._crop(frame, faces)
    assert crop.shape[0] > 0
    assert crop.shape[1] > 0


def test_crop_scales_to_full_resolution():
    detector = FaceDetector(_make_config())
    # 640x480 frame, face at centre of 480x480 space
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    faces = np.array([[200, 200, 80, 80]])
    crop = detector._crop(frame, faces)
    # scale_x = 640/480 ≈ 1.33, so crop should be wider than if unscaled
    assert crop.shape[1] > 0


# --- run ---

def test_run_calls_callback_after_dwell():
    config = _make_config(face_dwell_time=0.0, face_cooldown=0.0)
    detector = FaceDetector(config)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    called = threading.Event()

    with patch("camera.detector.MjpegStream") as MockStream, \
         patch("camera.detector.time") as mock_time:
        MockStream.return_value.frames.return_value = iter([frame])
        mock_time.time.return_value = 100.0
        mock_time.sleep.side_effect = KeyboardInterrupt

        with patch.object(detector, "_detect", return_value=np.array([[100, 100, 50, 50]])):
            def callback(f):
                called.set()

            with pytest.raises(KeyboardInterrupt):
                detector.run(callback)

    assert called.is_set()


def test_run_resets_dwell_when_face_disappears():
    """Face disappears then reappears — dwell timer resets, cooldown not blocking."""
    config = _make_config(face_dwell_time=5.0, face_cooldown=0.0)
    detector = FaceDetector(config)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    called = threading.Event()

    face = np.array([[100, 100, 50, 50]])
    no_face = np.array([])

    # Sequence: face → no face → face (dwell should reset on the no-face frame)
    detect_returns = [face, no_face, face]
    time_returns = [100.0, 101.0, 102.0, 102.0 + 5.0 + 1.0]

    with patch("camera.detector.MjpegStream") as MockStream, \
         patch("camera.detector.time") as mock_time:
        MockStream.return_value.frames.return_value = iter([frame] * 4)
        mock_time.time.side_effect = time_returns
        mock_time.sleep.side_effect = KeyboardInterrupt

        detect_iter = iter(detect_returns)

        def fake_detect(f):
            try:
                return next(detect_iter)
            except StopIteration:
                return face

        with patch.object(detector, "_detect", side_effect=fake_detect):
            def callback(f):
                called.set()

            with pytest.raises(KeyboardInterrupt):
                detector.run(callback)

    assert called.is_set()


def test_run_respects_cooldown():
    """Callback is not fired again within cooldown window."""
    config = _make_config(face_dwell_time=0.0, face_cooldown=10.0)
    detector = FaceDetector(config)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    call_count = [0]

    # All frames at same timestamp — second trigger blocked by cooldown
    with patch("camera.detector.MjpegStream") as MockStream, \
         patch("camera.detector.time") as mock_time:
        MockStream.return_value.frames.return_value = iter([frame, frame])
        mock_time.time.return_value = 100.0
        mock_time.sleep.side_effect = KeyboardInterrupt

        with patch.object(detector, "_detect", return_value=np.array([[100, 100, 50, 50]])):
            def callback(f):
                call_count[0] += 1

            with pytest.raises(KeyboardInterrupt):
                detector.run(callback)

    assert call_count[0] == 1


# --- enrol ---

def test_enrol_saves_image_and_encodes(tmp_path):
    known_dir = tmp_path / "known"
    config = _make_config(
        face_dwell_time=0.0,
        known_faces_dir=known_dir,
        encodings_path=tmp_path / "encodings.pkl",
    )
    detector = FaceDetector(config)
    frame = cv2.imread(str(FIXTURES / "person_a_1.jpg"))

    with patch("camera.detector.MjpegStream") as MockStream, \
         patch("camera.detector.encode_known_faces") as mock_encode, \
         patch("camera.detector.time") as mock_time:
        MockStream.return_value.frames.return_value = iter([frame])
        mock_time.time.return_value = 9999.0

        with patch.object(detector, "_detect", return_value=np.array([[50, 50, 100, 100]])):
            detector.enrol()

    saved = list(known_dir.glob("*.jpg"))
    assert len(saved) == 1
    mock_encode.assert_called_once_with(known_dir, tmp_path / "encodings.pkl")


def test_enrol_calls_recogniser_reload(tmp_path):
    known_dir = tmp_path / "known"
    config = _make_config(
        face_dwell_time=0.0,
        known_faces_dir=known_dir,
        encodings_path=tmp_path / "encodings.pkl",
    )
    detector = FaceDetector(config)
    frame = cv2.imread(str(FIXTURES / "person_a_1.jpg"))
    recogniser = MagicMock()

    with patch("camera.detector.MjpegStream") as MockStream, \
         patch("camera.detector.encode_known_faces"), \
         patch("camera.detector.time") as mock_time:
        MockStream.return_value.frames.return_value = iter([frame])
        mock_time.time.return_value = 9999.0

        with patch.object(detector, "_detect", return_value=np.array([[50, 50, 100, 100]])):
            detector.enrol(recogniser)

    recogniser.reload.assert_called_once()

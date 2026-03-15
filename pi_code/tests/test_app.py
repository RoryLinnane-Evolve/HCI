import threading
import time as real_time
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from app import main


@patch("app.FaceDetector")
@patch("app.FaceRecogniser")
@patch("app.Door")
@patch("app.Speaker")
def test_add_face_calls_enrol(MockSpeaker, MockDoor, MockFR, MockFD):
    with patch("sys.argv", ["app.py", "--add-face"]):
        main()
    MockFD.return_value.enrol.assert_called_once_with(MockFR.return_value)


@patch("app.FaceDetector")
@patch("app.FaceRecogniser")
@patch("app.Door")
@patch("app.Speaker")
def test_normal_mode_starts_detector_run(MockSpeaker, MockDoor, MockFR, MockFD):
    done = threading.Event()

    def run_and_signal(callback):
        done.set()

    MockFD.return_value.run.side_effect = run_and_signal

    with patch("sys.argv", ["app.py"]), patch("app.time") as mock_time:
        mock_time.sleep.side_effect = lambda _: done.wait(timeout=2) or (_ for _ in ()).throw(KeyboardInterrupt())
        with pytest.raises((KeyboardInterrupt, StopIteration)):
            main()

    assert done.is_set()
    MockFD.return_value.run.assert_called_once()


@patch("app.FaceDetector")
@patch("app.FaceRecogniser")
@patch("app.Door")
@patch("app.Speaker")
def test_known_face_opens_door_and_plays_sound(MockSpeaker, MockDoor, MockFR, MockFD):
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    MockFR.return_value.is_known.return_value = True

    callback_done = threading.Event()

    def run_with_callback(callback):
        callback(frame)
        callback_done.set()

    MockFD.return_value.run.side_effect = run_with_callback

    with patch("sys.argv", ["app.py"]), patch("app.time") as mock_time:
        mock_time.sleep.side_effect = lambda _: callback_done.wait(timeout=2) or (_ for _ in ()).throw(KeyboardInterrupt())
        with pytest.raises((KeyboardInterrupt, StopIteration)):
            main()

    callback_done.wait(timeout=2)
    MockDoor.return_value.open_door.assert_called_once()
    MockSpeaker.return_value.play_sound.assert_called_once()


@patch("app.FaceDetector")
@patch("app.FaceRecogniser")
@patch("app.Door")
@patch("app.Speaker")
def test_unknown_face_does_not_trigger_hardware(MockSpeaker, MockDoor, MockFR, MockFD):
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    MockFR.return_value.is_known.return_value = False

    callback_done = threading.Event()

    def run_with_callback(callback):
        callback(frame)
        callback_done.set()

    MockFD.return_value.run.side_effect = run_with_callback

    with patch("sys.argv", ["app.py"]), patch("app.time") as mock_time:
        mock_time.sleep.side_effect = lambda _: callback_done.wait(timeout=2) or (_ for _ in ()).throw(KeyboardInterrupt())
        with pytest.raises((KeyboardInterrupt, StopIteration)):
            main()

    callback_done.wait(timeout=2)
    MockDoor.return_value.open_door.assert_not_called()
    MockSpeaker.return_value.play_sound.assert_not_called()

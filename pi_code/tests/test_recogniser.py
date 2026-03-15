from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from ai_face_recogniser.recognizer import FaceRecogniser
from helpers import FIXTURES, FIXTURE_ENCODINGS


@pytest.fixture
def recogniser(fixture_config):
    return FaceRecogniser(fixture_config)


# --- is_known ---

def test_is_known_returns_true_for_enrolled_face(recogniser):
    frame = cv2.imread(str(FIXTURES / "person_a_1.jpg"))
    assert recogniser.is_known(frame) is True


def test_is_known_returns_true_for_second_enrolled_image(recogniser):
    frame = cv2.imread(str(FIXTURES / "person_a_2.jpg"))
    assert recogniser.is_known(frame) is True


def test_is_known_returns_false_for_different_person(recogniser):
    frame = cv2.imread(str(FIXTURES / "person_b.jpg"))
    assert recogniser.is_known(frame) is False


def test_is_known_returns_false_for_no_face(recogniser):
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    assert recogniser.is_known(blank) is False


def test_is_known_returns_false_when_known_faces_dir_missing(tmp_path):
    config = MagicMock()
    config.encodings_path = tmp_path / "missing.pkl"
    config.known_faces_dir = tmp_path / "no_such_dir"
    config.face_match_tolerance = 0.6

    r = FaceRecogniser(config)
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    assert r.is_known(blank) is False


def test_is_known_accepts_contiguous_rgb_frame(recogniser):
    """Ensures the BGR->RGB conversion produces a contiguous array dlib accepts."""
    frame = cv2.imread(str(FIXTURES / "person_a_1.jpg"))
    # Calling twice to confirm no crash on cached encodings
    recogniser.is_known(frame)
    assert recogniser.is_known(frame) is True


# --- encoding caching ---

def test_encodings_cached_after_first_load(fixture_config):
    r = FaceRecogniser(fixture_config)
    frame = cv2.imread(str(FIXTURES / "person_a_1.jpg"))

    with patch.object(r, "_load", wraps=r._load) as mock_load:
        r.is_known(frame)
        r.is_known(frame)

    assert mock_load.call_count == 1


# --- reload ---

def test_reload_resets_encodings_and_reencodes(tmp_path):
    import shutil
    from ai_face_recogniser.encoder import encode_known_faces

    known_dir = tmp_path / "known"
    known_dir.mkdir()
    shutil.copy(FIXTURES / "person_a_1.jpg", known_dir / "a1.jpg")
    encodings_path = tmp_path / "encodings.pkl"
    encode_known_faces(known_dir, encodings_path)

    config = MagicMock()
    config.known_faces_dir = known_dir
    config.encodings_path = encodings_path
    config.face_match_tolerance = 0.6

    r = FaceRecogniser(config)
    frame = cv2.imread(str(FIXTURES / "person_a_1.jpg"))
    r.is_known(frame)  # load once

    shutil.copy(FIXTURES / "person_a_2.jpg", known_dir / "a2.jpg")
    r.reload()

    assert r._encodings is not None
    assert len(r._encodings) == 2

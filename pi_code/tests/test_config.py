import os
from pathlib import Path
from unittest.mock import patch

import pytest

from config import HCIConfig


def test_defaults():
    with patch.dict(os.environ, {}, clear=True):
        config = HCIConfig()
    assert config.stream_url == "http://192.168.1.100:8000/stream"
    assert config.face_cooldown == 2.0
    assert config.face_dwell_time == 1.5
    assert config.face_match_tolerance == 0.6


def test_env_overrides():
    env = {
        "STREAM_URL": "http://10.0.0.1:8080/stream",
        "FACE_COOLDOWN": "5.0",
        "FACE_DWELL_TIME": "3.0",
        "FACE_MATCH_TOLERANCE": "0.4",
        "KNOWN_FACES_DIR": "/tmp/faces",
        "ENCODINGS_PATH": "/tmp/encodings.pkl",
    }
    with patch.dict(os.environ, env, clear=True):
        config = HCIConfig()

    assert config.stream_url == "http://10.0.0.1:8080/stream"
    assert config.face_cooldown == 5.0
    assert config.face_dwell_time == 3.0
    assert config.face_match_tolerance == 0.4
    assert config.known_faces_dir == Path("/tmp/faces")
    assert config.encodings_path == Path("/tmp/encodings.pkl")


def test_numeric_fields_are_floats():
    config = HCIConfig()
    assert isinstance(config.face_cooldown, float)
    assert isinstance(config.face_dwell_time, float)
    assert isinstance(config.face_match_tolerance, float)


def test_path_fields_are_paths():
    config = HCIConfig()
    assert isinstance(config.known_faces_dir, Path)
    assert isinstance(config.encodings_path, Path)


def test_default_paths_inside_project():
    config = HCIConfig()
    assert "ai_face_recogniser" in str(config.known_faces_dir)
    assert "ai_face_recogniser" in str(config.encodings_path)

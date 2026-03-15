import shutil
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from ai_face_recogniser.encoder import encode_known_faces
from helpers import FIXTURES, FIXTURE_ENCODINGS


@pytest.fixture(scope="session", autouse=True)
def generate_fixture_encodings(tmp_path_factory):
    """Pre-generate a fixture encodings file from Person A test images."""
    known_dir = tmp_path_factory.mktemp("known")
    shutil.copy(FIXTURES / "person_a_1.jpg", known_dir / "a1.jpg")
    shutil.copy(FIXTURES / "person_a_2.jpg", known_dir / "a2.jpg")
    encode_known_faces(known_dir, FIXTURE_ENCODINGS)
    yield


@pytest.fixture(scope="session")
def fixture_config(generate_fixture_encodings):
    """A config mock pointing to test fixture encodings."""
    config = MagicMock()
    config.encodings_path = FIXTURE_ENCODINGS
    config.known_faces_dir = FIXTURES / "known_faces"
    config.face_match_tolerance = 0.6
    return config

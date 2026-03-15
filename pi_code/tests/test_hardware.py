from unittest.mock import MagicMock

import pytest

from hardware.door import Door
from hardware.speaker import Speaker


@pytest.fixture
def config():
    return MagicMock()


def test_door_open_door_runs(config):
    door = Door(config)
    door.open_door()  # should not raise


def test_door_stores_config(config):
    door = Door(config)
    assert door.config is config


def test_speaker_play_sound_runs(config):
    speaker = Speaker(config)
    speaker.play_sound()  # should not raise


def test_speaker_stores_config(config):
    speaker = Speaker(config)
    assert speaker.config is config

from config import HCIConfig


class Speaker:
    config: HCIConfig
    def __init__(self, config: HCIConfig):
        self.config = config

    def play_sound(self):

        print("Playing sound...")
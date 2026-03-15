from config import HCIConfig


class Door:
    config: HCIConfig
    def __init__(self, config: HCIConfig):
        self.config = config

    def open_door(self):

        print("Opening door...")
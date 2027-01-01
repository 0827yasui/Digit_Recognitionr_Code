from pathlib import Path

import cv2 as cv

from setting.setting import PROJECT_DIR
from src.library.image.frame import Frame

class FrameUse:
    def __init__(self, width, length):
        self.frame = Frame()
        self.width = width
        self.length = length

    def train_samples(self, image_id):
        return self._load_tensor("train_data", image_id)

    def test_samples(self, image_id):
        return self._load_tensor("test_data", image_id)

    def _load_tensor(self, data_name, image_id):
        image_id = str(image_id).zfill(5)
        image_path = (
            PROJECT_DIR
            / "data"
            / data_name
            / "images"
            / f"{image_id}.jpg"
        )

        image = cv.imread(str(image_path), cv.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")

        return self.frame.tensor(image, self.width, self.length) # tensorを返す

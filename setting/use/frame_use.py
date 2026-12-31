from pathlib import Path

import cv2 as cv

from setting.setting import PROJECT_DIR, Setting
from src.library.image.frame import Frame


class FrameUse:
    def __init__(self):
        self.setting = Setting()
        self.input_config = self.setting.CNN_data["model"]["input"]
        self.frame = Frame()

    def tensor(self, data_type, image_id):
        """Return one train/test image as a CNN-ready [1, 1, H, W] tensor."""
        image_id = str(image_id).zfill(5)

        if data_type == "train":
            image_dir = PROJECT_DIR / "data" / "train_data" / "images"
            matches = list(image_dir.glob(f"{image_id}_label_*.jpg"))
            if not matches:
                raise FileNotFoundError(f"No training image found for ID {image_id}")
            image_path = matches[0]
        elif data_type == "test":
            image_path = PROJECT_DIR / "data" / "test_data" / "images" / f"{image_id}.jpg"
        else:
            raise ValueError("data_type must be 'train' or 'test'")

        image = cv.imread(str(image_path), cv.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")

        tensor = self.frame.tensor(
            image,
            width=self.input_config["width"],
            height=self.input_config["height"],
        )
        return tensor.unsqueeze(0)

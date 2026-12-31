from pathlib import Path

from .yaml_read.yaml_read import YAML_READ

PROJECT_DIR = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_DIR / "config"

CNN_YAML_PATH = CONFIG_DIR / "CNN_dat.yaml"

class Setting():
    def __init__(self):
        self.yaml_read = YAML_READ()
        self.CNN_data = self.yaml_read.Set_Yaml(CNN_YAML_PATH)

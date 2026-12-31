import cv2 as cv
import torch

class Frame():
    def __init__(self):
        pass
    
    def tensor(self, frame, width, height):
        resized = cv.resize(frame, (width, height))
        tensor = torch.from_numpy(resized).unsqueeze(0).float() / 255.0
        return tensor
"""The learned 'free / obstacle' network, for driving (the training is in train_obstacle.py).

    net = ObstacleNet.load("obstacle_net.pth")     # ResNet18 trained on the photos in dataset/
    p = net.predict(frame_bgr)                     # 0.0 = free ... 1.0 = obstacle

The picture is prepared exactly as in training: grey, shown to the net as 3 equal channels, ImageNet
normalisation. A frame must be the same kind of picture as the training photos (224x224, no fisheye
correction, no software colour fix).
torch is only imported when a model is loaded, so the rest of the project (and its tests) works without it.
Python 3.6 compatible.
"""
import cv2
import numpy as np

_MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 3, 1, 1)
_STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 3, 1, 1)


def prepare(bgr):
    """BGR photo -> normalised array (1, 3, H, W) as the network expects."""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    x = np.stack([g, g, g])[None]
    return (x - _MEAN) / _STD


class ObstacleNet(object):
    def __init__(self, model, device, torch):
        self.model, self.device, self._torch = model, device, torch

    @classmethod
    def load(cls, path, device=None):
        import torch
        import torchvision
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        model = torchvision.models.resnet18(pretrained=False)
        model.fc = torch.nn.Linear(model.fc.in_features, 2)
        model.load_state_dict(torch.load(path, map_location="cpu"))
        model = model.to(dev).eval()
        net = cls(model, dev, torch)
        net.predict(np.zeros((224, 224, 3), np.uint8))      # warm-up: first call is slow
        return net

    def predict(self, bgr):
        """Chance (0..1) that the picture shows an obstacle close ahead."""
        torch = self._torch
        with torch.no_grad():
            x = torch.from_numpy(prepare(bgr)).to(self.device)
            return float(torch.softmax(self.model(x), 1)[0, 1])

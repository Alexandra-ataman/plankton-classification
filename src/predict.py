"""Один снимок. Для каждой сети использую ту же обработку, что и при проверке."""

import argparse

import numpy as np
import torch
from PIL import Image

from src.data import CLASSES, ROOT, prepare
from src.models import build_model
from src.train import tensor

DEFAULT = ROOT / "batch8.pt"


def load_model(path=DEFAULT):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    views = saved.get("views", 1)
    mode = "head" if views == 4 else "partial"
    states = saved["states"] if "states" in saved else [saved["state_dict"]]
    models = []
    for weights in states:
        model = build_model(mode, pretrained=False)
        model.load_state_dict(weights)
        models.append(model.eval())
    return models, views


@torch.no_grad()
def classify(path, weights=DEFAULT):
    models, views = load_model(weights)
    with Image.open(path) as image:
        gray = np.array(image.convert("L"))
    x = tensor([prepare(gray)])
    rotated = torch.cat([torch.rot90(x, k, (-2, -1)) for k in range(views)])
    logits = torch.stack([model(rotated).mean(dim=0) for model in models]).mean(dim=0)
    prob = logits.softmax(dim=0).numpy()
    return CLASSES[prob.argmax()], prob


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Классификация изображения планктона")
    parser.add_argument("image")
    parser.add_argument("--weights", default=DEFAULT)
    args = parser.parse_args()
    label, prob = classify(args.image, args.weights)
    print(label)
    for name, value in zip(CLASSES, prob):
        print(f"{name}: {value:.4f}")

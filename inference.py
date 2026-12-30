"""
Offline animal gate.
Returns predicted class or "unfamiliar", confidence, and record/skip decision.

Expected checkpoint:
  best_model.pth with keys: model_state, classes, threshold
"""
import argparse
import time
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
import torch.nn as nn


class DSConv(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, stride, 1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU6(inplace=True),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU6(inplace=True),
        )
    def forward(self, x):
        return self.block(x)


class TinyAnimalCNN(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 24, 3, 2, 1, bias=False),
            nn.BatchNorm2d(24), nn.ReLU6(inplace=True),
            DSConv(24, 32, 1),
            DSConv(32, 48, 2),
            DSConv(48, 64, 2),
            DSConv(64, 96, 2),
            DSConv(96, 128, 2),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(128, n_classes))
    def forward(self, x):
        return self.head(self.features(x))


def predict(image_path, checkpoint_path="best_model.pth", device="cpu"):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    classes = ckpt["classes"]
    threshold = float(ckpt["threshold"])
    model = TinyAnimalCNN(len(classes)).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    prep = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    image = Image.open(image_path).convert("RGB")
    x = prep(image).unsqueeze(0).to(device)
    start = time.perf_counter()
    with torch.inference_mode():
        probs = torch.softmax(model(x), dim=1)[0]
    elapsed_ms = (time.perf_counter() - start) * 1000
    confidence, index = probs.max(dim=0)
    confidence = float(confidence)
    familiar = confidence >= threshold
    return {
        "prediction": classes[int(index)] if familiar else "unfamiliar",
        "confidence": round(confidence, 4),
        "decision": "skip" if familiar else "record_and_alert",
        "latency_ms": round(elapsed_ms, 3),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--weights", default="best_model.pth")
    args = parser.parse_args()
    print(predict(args.image, args.weights))

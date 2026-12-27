"""Two local inference heads. See SOURCES.md for model versions and licences."""

from pathlib import Path
import hashlib

import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision.models import resnet18
from torchvision.models.segmentation import deeplabv3_resnet101

LIBRARY = Path('/mnt/data/ai-models/images/metahuman-studio/multifit/eyes')
DIGESTS = {
    'combine.pth': '126a7070cc327e55f6bae5e10448eebdfb0180964babe5897c9566255741b21b',
    'gaze.pth': 'b1252992b15ceacb07218c24f4d1f5cc2b09c4064f77f68ec50e60dfb2c7643f',
}
# mask481.idxs_iris as numbered by 3DGazeNet, corresponding to the eight rim landmarks.
IRIS = [248, 252, 224, 228, 232, 236, 240, 244]


def weights(name):
    with (LIBRARY / name).open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != DIGESTS[name]:
            raise ValueError(f'Silmämallin tarkistussumma ei täsmää ({name})')
        f.seek(0)
        return torch.load(f, weights_only=True, map_location='cpu')


def segmenter():
    model = deeplabv3_resnet101(weights=None, weights_backbone=None, aux_loss=True, num_classes=21)
    model.classifier = nn.Sequential(
        nn.Conv2d(2048, 256, 3, padding=1, bias=False),
        nn.BatchNorm2d(256),
        nn.ReLU(),
        nn.Conv2d(256, 6, 1),
    )
    model.load_state_dict(weights('combine.pth'), strict=True)
    model.aux_classifier = None
    return model.eval()


class EyeMesh(nn.Module):
    """3DGazeNet, released ResNet-18 vertex head. Input order is anatomical L, R, full face."""

    def __init__(self):
        super().__init__()
        self.encoder = resnet18(weights=None)
        self.encoder.fc = nn.Identity()
        self.encoder.conv1 = nn.Sequential(
            nn.Conv2d(9, 128, 3, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Conv2d(128, 64, 3, padding=1, bias=False),
        )
        self.neck = nn.Module()
        self.neck.reduce_layer_gaze = nn.Conv2d(512, 512, 3, stride=2, padding=1, bias=False)
        self.neck.reduce_layer_face = nn.Conv2d(512, 512, 3, stride=2, padding=1, bias=False)
        self.pred_layer_points_eyes = nn.Linear(4608, 2 * 481 * 3)
        self.pred_layer_gaze_vec = nn.Linear(4608, 3)
        self.pred_layer_points_face = nn.Linear(4608, 68 * 3)
        state = weights('gaze.pth')
        self.load_state_dict(state['state_dict'], strict=True)
        self.eval()

    def forward(self, image):
        r = self.encoder
        x = r.maxpool(r.relu(r.bn1(r.conv1(image))))
        x = r.layer4(r.layer3(r.layer2(r.layer1(x))))
        reduced = self.neck.reduce_layer_gaze(x).flatten(1)
        return self.pred_layer_points_eyes(reduced).reshape(-1, 2, 481, 3), nn.functional.normalize(
            self.pred_layer_gaze_vec(reduced), dim=-1
        )


def crop(photo, box, size):
    """Sample a square tensor from the shared 384 px frame. PIL uses pixel-edge coordinates."""
    l, t, w, h = box
    f = photo.width / 384
    transform = (w * f / size, 0, l * f, 0, h * f / size, t * f)
    patch = photo.transform(
        (size, size), Image.Transform.AFFINE, transform, Image.Resampling.BILINEAR
    )
    return np.asarray(patch, dtype=np.float32) / 255


def predict_gaze(net, photo, fan):
    centers = np.array([fan[36:42].mean(0), fan[42:48].mean(0)])
    diag = max(np.linalg.norm(centers[0] - fan[54]), np.linalg.norm(centers[1] - fan[48]))
    if diag < 28:
        return None
    samples = []
    sizes = []
    for scale in (0.94, 1.0, 1.06):
        width = diag * 0.32 * scale
        parts = []
        for c, extent in [(centers[1], width), (centers[0], width), (fan[30], diag * 2 * scale)]:
            p = crop(photo, (*list(c - extent / 2), extent, extent), 128)
            parts.append((p[:, :, ::-1] - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225])
        samples.append(np.concatenate(parts, axis=2))
        sizes.append(width)
    tensor = torch.as_tensor(
        np.asarray(samples, 'f').transpose(0, 3, 1, 2), device=next(net.parameters()).device
    )
    vertices, axes = net(tensor)
    # Convert from network eye crop to photo scale and from anatomical to image order.
    eyes = vertices.cpu().numpy()[:, ::-1] * np.array(sizes)[:, None, None, None] * 0.5
    eyes[:, :, :, :2] += centers[None, :, None, :]
    return np.median(eyes, axis=0), np.median(axes.cpu().numpy(), axis=0)

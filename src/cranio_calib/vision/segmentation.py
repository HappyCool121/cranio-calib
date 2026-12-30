"""BiSeNet 19-class CelebAMask-HQ semantic segmentation wrapper."""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from cranio_calib.models import load_bisenet_session

# CelebAMask-HQ 19 semantic class indices
CLS_BG = 0
CLS_SKIN = 1
CLS_L_BROW = 2
CLS_R_BROW = 3
CLS_L_EYE = 4
CLS_R_EYE = 5
CLS_EYEGLASS = 6
CLS_L_EAR = 7
CLS_R_EAR = 8
CLS_EARRING = 9
CLS_NOSE = 10
CLS_MOUTH = 11
CLS_U_LIP = 12
CLS_L_LIP = 13
CLS_NECK = 14
CLS_NECKLACE = 15
CLS_CLOTH = 16
CLS_HAIR = 17
CLS_HAT = 18

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@lru_cache(maxsize=1)
def _cached_bisenet():
    return load_bisenet_session()


def parse_face_semantics(bgr_image: np.ndarray) -> np.ndarray:
    """
    Run BiSeNet ResNet-18 semantic face parsing on a BGR image.
    Returns an (H, W) uint8 array with class labels in 0..18.
    """
    h, w = bgr_image.shape[:2]
    resized = cv2.resize(bgr_image, (512, 512), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    norm = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    blob = np.expand_dims(norm.transpose(2, 0, 1), axis=0).astype(np.float32)

    sess = _cached_bisenet()
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    logits = sess.run([out_name], {in_name: blob})[0][0]  # (19, 512, 512)

    # Upsample logits smoothly when image is moderately sized, or argmax then nearest resize
    label_512 = np.argmax(logits, axis=0).astype(np.uint8)
    if (h, w) == (512, 512):
        return label_512
    return cv2.resize(label_512, (w, h), interpolation=cv2.INTER_NEAREST)

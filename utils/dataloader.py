import random
import re
from copy import copy
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from skimage.morphology import skeletonize
from torch.utils.data import Dataset

from Config import IMAGE_SIZE, RANDOM_SEED, TRAIN_IMAGE_DIR, TRAIN_MASK_DIR, VAL_RATIO
from utils.targets import cached_branch_targets


def largest_connected_component(mask):
    mask = (mask > 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return (mask * 255).astype(np.uint8)

    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return np.where(labels == largest, 255, 0).astype(np.uint8)


def fill_convex_hull(mask):
    mask = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    out = np.zeros_like(mask, dtype=np.uint8)
    if len(contours) == 0:
        return (mask * 255).astype(np.uint8)

    cnt = max(contours, key=cv2.contourArea)
    hull = cv2.convexHull(cnt)
    cv2.drawContours(out, [hull], -1, 255, thickness=-1)
    return out


def extract_fov_mask_from_rgb(image_np):
    rgb = image_np.astype(np.uint8)
    max_ch = np.max(rgb, axis=2)
    green = rgb[:, :, 1]
    base = np.maximum(max_ch, green)

    blur = cv2.GaussianBlur(base, (7, 7), 0)

    positive = blur[blur > 0]
    if positive.size < 100:
        _, mask = cv2.threshold(blur, 10, 255, cv2.THRESH_BINARY)
    else:
        p_thr = np.percentile(positive, 5)
        otsu_thr, _ = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thr = max(8, min(float(otsu_thr), float(p_thr) + 8))
        _, mask = cv2.threshold(blur, thr, 255, cv2.THRESH_BINARY)

    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    open_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_k)
    mask = largest_connected_component(mask)
    mask = fill_convex_hull(mask)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_k)

    return mask.astype(np.uint8)


def dilate_mask_np(mask, ksize):
    if ksize <= 1:
        return mask.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    return cv2.dilate(mask.astype(np.uint8), kernel, iterations=1)


def erode_mask_np(mask, ksize):
    if ksize <= 1:
        return mask.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    return cv2.erode(mask.astype(np.uint8), kernel, iterations=1)


class FundusAugmentation:
    def geometric(self, image, mask):
        if np.random.rand() < 0.5:
            image = cv2.flip(image, 1)
            mask = cv2.flip(mask, 1)

        if np.random.rand() < 0.5:
            image = cv2.flip(image, 0)
            mask = cv2.flip(mask, 0)

        if np.random.rand() < 0.7:
            angle = np.random.uniform(-30, 30)
            h, w = image.shape[:2]
            mat = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)

            image = cv2.warpAffine(
                image, mat, (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT,
            )
            mask = cv2.warpAffine(
                mask, mat, (w, h),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_REFLECT,
            )

        if np.random.rand() < 0.25:
            image, mask = self.elastic(image, mask)

        return image, mask

    def elastic(self, image, mask, alpha=35, sigma=6):
        h, w = image.shape[:2]

        dx = cv2.GaussianBlur(
            (np.random.rand(h, w) * 2.0 - 1.0).astype(np.float32),
            (0, 0), sigma,
        ) * alpha
        dy = cv2.GaussianBlur(
            (np.random.rand(h, w) * 2.0 - 1.0).astype(np.float32),
            (0, 0), sigma,
        ) * alpha

        x, y = np.meshgrid(np.arange(w), np.arange(h))
        map_x = (x + dx).astype(np.float32)
        map_y = (y + dy).astype(np.float32)

        image = cv2.remap(
            image, map_x, map_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )
        mask = cv2.remap(
            mask, map_x, map_y,
            cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_REFLECT,
        )

        return image, mask

    def appearance(self, image):
        if np.random.rand() < 0.35:
            image = self.clahe(image, clip=(1.3, 2.2))
        if np.random.rand() < 0.35:
            image = self.gamma(image, gamma_range=(0.85, 1.15))
        if np.random.rand() < 0.25:
            image = self.boundary_ring_illumination(image)
        return image

    def clahe(self, image, clip=(1.5, 2.5)):
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)

        clahe = cv2.createCLAHE(
            clipLimit=float(np.random.uniform(*clip)),
            tileGridSize=(
                int(np.random.choice([6, 8, 10])),
                int(np.random.choice([6, 8, 10])),
            ),
        )
        l = clahe.apply(l)

        return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2RGB)

    def gamma(self, image, gamma_range=(0.8, 1.2)):
        gamma = float(np.random.uniform(*gamma_range))
        image_f = image.astype(np.float32) / 255.0
        image_f = np.power(image_f, gamma)
        return np.clip(image_f * 255.0, 0, 255).astype(np.uint8)

    def boundary_ring_illumination(self, image):
        h, w = image.shape[:2]

        fov = extract_fov_mask_from_rgb(image)
        inner = cv2.subtract(fov, erode_mask_np(fov, int(np.random.choice([11, 15, 19]))))
        outer = cv2.subtract(dilate_mask_np(fov, int(np.random.choice([7, 11, 15]))), fov)

        ring = ((inner > 0) | (outer > 0)).astype(np.float32)

        ring = cv2.GaussianBlur(ring, (0, 0), sigmaX=np.random.uniform(2.0, 5.0))
        beta = np.random.uniform(-0.28, 0.32)

        image_f = image.astype(np.float32)
        image_f = image_f * (1.0 + beta * ring[..., None])

        return np.clip(image_f, 0, 255).astype(np.uint8)


def pair_images_and_masks(image_dir, mask_dir):
    extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".gif", ".ppm"}

    def list_images(directory):
        if not directory or not Path(directory).is_dir():
            raise FileNotFoundError(f"Missing image or mask directory: {directory!r}")
        return sorted(p for p in Path(directory).iterdir()
                      if p.is_file() and p.suffix.lower() in extensions)

    images, masks = list_images(image_dir), list_images(mask_dir)
    if not images or not masks:
        raise ValueError("Image and mask directories must both contain data.")
    by_stem, by_number = {}, {}
    for mask in masks:
        by_stem.setdefault(mask.stem.casefold(), []).append(mask)
        number = re.match(r"^(\d+)", mask.stem)
        if number:
            by_number.setdefault(int(number[1]), []).append(mask)

    pairs, used = [], set()
    for image in images:
        matches = by_stem.get(image.stem.casefold(), [])
        if not matches:
            number = re.match(r"^(\d+)", image.stem)
            matches = by_number.get(int(number[1]), []) if number else []
        if len(matches) != 1 or matches[0] in used:
            raise ValueError(f"Expected exactly one unused mask for {image.name} in {mask_dir}.")
        pairs.append((image, matches[0]))
        used.add(matches[0])
    return pairs


class FundusDataset(Dataset):
    def __init__(self, image_dir, mask_dir, cache_dir=None, augment=False):
        self.pairs = pair_images_and_masks(image_dir, mask_dir)
        if augment and cache_dir is None:
            raise ValueError("Augmented training requires a target cache directory.")
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.augmentation = FundusAugmentation() if augment else None
        self.mean = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
        self.std = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image_path, mask_path = self.pairs[index]
        size = (IMAGE_SIZE, IMAGE_SIZE)
        with Image.open(image_path) as source:
            original_size = source.size
            image = np.asarray(source.convert("RGB").resize(size, Image.Resampling.BILINEAR))
        with Image.open(mask_path) as source:
            if source.size != original_size:
                raise ValueError(f"Image {image_path.name} and mask {mask_path.name} differ in size.")
            raw = np.asarray(source.convert("L"))
        full = (raw > (0 if raw.max() <= 1 else 127)).astype(np.uint8)

        full = np.asarray(Image.fromarray(full).resize(size, Image.Resampling.NEAREST))
        masks = {"full": full}
        if self.cache_dir is not None:
            thick, thin = cached_branch_targets(full, self.cache_dir)
            if self.augmentation is not None:
                stacked = np.stack((full, thick), axis=-1)
                image, stacked = self.augmentation.geometric(image, stacked)
                full, thick = stacked[..., 0], stacked[..., 1]
            full = full.astype(bool)
            thick = thick.astype(bool)
            skeleton = skeletonize(full)
            if self.augmentation is not None:
                thin = (full & ~thick) | (skeleton & thick)
            masks.update(full=full, thick=thick, thin=thin, skeleton=skeleton)

        masks["fov"] = extract_fov_mask_from_rgb(image) > 0
        if self.augmentation is not None:
            image = self.augmentation.appearance(image)
        image = torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255.0
        sample = {"image": (image - self.mean) / self.std}
        for name, mask in masks.items():
            sample[name] = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0)
        return sample


def build_train_val_sets(cache_dir):
    val_set = FundusDataset(TRAIN_IMAGE_DIR, TRAIN_MASK_DIR, cache_dir, augment=False)
    pairs = val_set.pairs
    if len(pairs) < 2:
        raise ValueError("At least two image-mask pairs are required for training and validation.")
    if not 0 < VAL_RATIO < 1:
        raise ValueError("VAL_RATIO must be between 0 and 1.")

    val_count = max(1, min(len(pairs) - 1, round(len(pairs) * VAL_RATIO)))
    val_indices = set(random.Random(RANDOM_SEED).sample(range(len(pairs)), val_count))
    train_set = copy(val_set)
    train_set.pairs = [pair for i, pair in enumerate(pairs) if i not in val_indices]
    val_set.pairs = [pair for i, pair in enumerate(pairs) if i in val_indices]
    train_set.augmentation = FundusAugmentation()
    return train_set, val_set

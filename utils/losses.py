import torch
from torch import nn
from torch.nn import functional as F

from Config import LAMBDA_G, LAMBDA_L, LAMBDA_S, LAMBDA_SKEL, POS_WEIGHT


def dice_loss_from_logits(logits, target, eps=1e-6):
    prob = torch.sigmoid(logits)
    target = target.float()
    inter = (prob * target).sum(dim=(1, 2, 3))
    union = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = (2.0 * inter + eps) / (union + eps)
    return 1.0 - dice.mean()


def make_thin_vessel_weight(mask):
    eroded = -F.max_pool2d(-mask, kernel_size=3, stride=1, padding=1)
    thin = (mask - eroded).clamp(0, 1)

    weight = torch.ones_like(mask) * 0.5
    weight[mask > 0.5] = 1.0
    weight[thin > 0.5] = 3.0
    return weight


def soft_erode(img):
    p1 = -F.max_pool2d(-img, kernel_size=(3, 1), stride=1, padding=(1, 0))
    p2 = -F.max_pool2d(-img, kernel_size=(1, 3), stride=1, padding=(0, 1))
    return torch.min(p1, p2)


def soft_dilate(img):
    return F.max_pool2d(img, kernel_size=3, stride=1, padding=1)


def soft_open(img):
    return soft_dilate(soft_erode(img))


def soft_skeletonize(img, iters=15):
    img = img.clamp(0, 1)
    opened = soft_open(img)
    skel = F.relu(img - opened)

    for _ in range(iters):
        img = soft_erode(img)
        opened = soft_open(img)
        delta = F.relu(img - opened)
        skel = skel + F.relu(delta - skel * delta)

    return skel.clamp(0, 1)


class DBFDLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("pos_weight", torch.tensor([POS_WEIGHT]))

    def forward(self, prediction, target):
        full, thick, thin, skeleton = (target[k] for k in ("full", "thick", "thin", "skeleton"))
        final_logits = prediction["vessel_logits"].float()
        thick_logits = prediction["thick_logits"].float()
        thin_logits = prediction["thin_logits"].float()
        proportion_logits = prediction["proportion_logits"].float()
        skeleton_logits = prediction["skeleton_logits"].float()
        bce = F.binary_cross_entropy_with_logits

        seg = bce(final_logits, full, pos_weight=self.pos_weight) + dice_loss_from_logits(final_logits, full)
        proportion_target = F.adaptive_avg_pool2d(thick, proportion_logits.shape[-2:])
        thick_seg = bce(thick_logits, thick, pos_weight=self.pos_weight) + 0.5 * dice_loss_from_logits(
            thick_logits, thick,
        )
        thick_loss = thick_seg + bce(proportion_logits, proportion_target)
        thin_loss = bce(thin_logits, thin) + dice_loss_from_logits(thin_logits, thin)

        pixel_bce = bce(final_logits, full, reduction="none")
        detail_weights = make_thin_vessel_weight(full)
        weighted_bce = (pixel_bce * detail_weights).sum(dim=(1, 2, 3)) / detail_weights.sum(dim=(1, 2, 3))
        centerline_bce = (pixel_bce * (1.0 + 4.0 * skeleton)).mean()

        prob = final_logits.sigmoid()
        pred_skeleton = soft_skeletonize(prob, iters=15)
        dims = (1, 2, 3)
        precision = ((pred_skeleton * full).sum(dims) + 1.0) / (pred_skeleton.sum(dims) + 1.0)
        recall = ((skeleton * prob).sum(dims) + 1.0) / (skeleton.sum(dims) + 1.0)
        cldice = 1.0 - (2.0 * precision * recall / (precision + recall)).mean()
        structure = weighted_bce.mean() + cldice + centerline_bce

        skeleton_loss = bce(skeleton_logits, skeleton) + 0.5 * dice_loss_from_logits(
            skeleton_logits, skeleton,
        )
        total = seg + LAMBDA_G * thick_loss + LAMBDA_L * thin_loss + LAMBDA_S * structure
        total = total + LAMBDA_SKEL * skeleton_loss
        return total, {
            "seg": seg.detach(), "g": thick_loss.detach(), "l": thin_loss.detach(),
            "s": structure.detach(), "skel": skeleton_loss.detach(),
        }

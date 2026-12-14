import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt
from skimage.morphology import skeletonize


def centerline_dice(prediction, target):
    predicted_skeleton = skeletonize(prediction)
    target_skeleton = skeletonize(target)
    precision = target[predicted_skeleton].mean()
    recall = prediction[target_skeleton].mean()
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def hd95(prediction, target):
    predicted_border = prediction ^ binary_erosion(prediction)
    target_border = target ^ binary_erosion(target)
    forward = distance_transform_edt(~target_border)[predicted_border]
    backward = distance_transform_edt(~predicted_border)[target_border]
    return float(np.percentile(np.concatenate((forward, backward)), 95))


def segmentation_metrics(prediction, target):
    prediction = np.asarray(prediction, dtype=bool)
    target = np.asarray(target, dtype=bool)
    predicted_area = np.count_nonzero(prediction)
    target_area = np.count_nonzero(target)
    if not predicted_area and not target_area:
        return {"Dice": 1.0, "clDice": 1.0, "HD95": 0.0, "SEN": 1.0}
    if not predicted_area or not target_area:
        height, width = target.shape
        diagonal = float(np.hypot(height - 1, width - 1))
        return {"Dice": 0.0, "clDice": 0.0, "HD95": diagonal, "SEN": 0.0}

    intersection = np.count_nonzero(prediction & target)
    return {
        "Dice": 2 * intersection / (predicted_area + target_area),
        "clDice": centerline_dice(prediction, target),
        "HD95": hd95(prediction, target),
        "SEN": intersection / target_area,
    }

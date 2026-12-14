DBFDNet
=======

PyTorch implementation of **Dual-Branch Learning with Vessel-Scale-Aware Feature Decoupling for Retinal Vessel Segmentation**.

Wide variations in vessel width and contrast make accurate retinal vessel segmentation challenging. To address this challenge, this paper presents a Dual-Branch Learning with Vessel-Scale-Aware Feature Decoupling Network (DBFDNet). The method derives thick and thin vessel labels from the full vessel annotation and uses each label to supervise a dedicated branch. To preserve connections between thin vessel segments, the thin vessel label includes both the segments themselves and the paths that connect them in the original annotation. The network fuses features from the two branches to produce the final vessel label. DBFDNet achieves the highest Dice score among the methods compared on each of four public datasets, with gains of 0.04\% to 1.64\% over the best competing result on each dataset. Source code will be available.

Experiment
----------

The manuscript covers FIVES, DRIVE, RETINA and STARE. Each run uses one dataset. Set `DATA_ROOT` and `DATASET_NAME` in [Config.py](Config.py) to match your local directory names.

```text
datasets/
    FIVES/
        train/
            pictures/
            mask/
```

You can also set `TRAIN_IMAGE_DIR` and `TRAIN_MASK_DIR` directly in [Config.py](Config.py).

Provide an RGB image and a binary vessel mask of the same original size for each sample. Use matching filename stems such as `001.jpg` and `001.png`. The loader also accepts a unique leading numeric identifier such as `01_training.tif` and `01_manual1.gif`. Masks can use 0 and 1 or 0 and 255.

The loader resizes each image and mask to 512 x 512 using bilinear and nearest-neighbor interpolation, respectively. It estimates vessel widths on the resized mask. Widths up to 3 pixels enter the initial thin mask. The remaining pixels enter the thick mask. The thin target also includes the portions of the full vessel skeleton inside the thick mask.

Installation
------------

Run these commands from the project directory.

```bash
conda create -n dbfdnet python=3.12
conda activate dbfdnet
python -m pip install -r requirements.txt
```

For GPU training, install a CUDA-enabled PyTorch build compatible with your system. The training script selects CUDA when available and otherwise uses the CPU. Set `NUM_WORKERS = 0` for single-process data loading.

Training
--------

```bash
python train_model.py
```

Each launch trains one newly initialized model from epoch 1. Set a single integer `RANDOM_SEED` in [Config.py](Config.py). This seed controls both the dataset split and training.

With the default `VAL_RATIO = 0.20` and `RANDOM_SEED = 42`, the loader samples 20% of the training pairs for validation. The sample count is rounded to the nearest integer, with at least one pair in each split. For example, DRIVE has 20 official training images, so 16 are used for training and 4 for validation. The 20 official test images are reserved for evaluation.

Only training samples receive random flips, rotations, elastic deformation and photometric augmentation. Each geometric transform is shared by the image and its masks. The loader recomputes the skeleton of the transformed mask to generate the thin target.

The default configuration trains for 150 epochs with AdamW, a learning rate of 0.0001, zero weight decay and a batch size of 4. Gradients accumulate over micro-batches of one image.

Each launch creates a separate `seed_<seed>_<timestamp>/` folder under `SAVE_DIR`. The training script prints this path at startup.

- `training.csv` records the training losses and mean validation Dice for each epoch.
- `best_model.pth` contains the model state dictionary from the epoch with the highest mean validation Dice. Validation uses a probability threshold of 0.5.

Precomputed supervision masks are cached in `SAVE_DIR/target_cache/` for reuse across runs.

Project files
-------------

| File | Purpose |
| --- | --- |
| [Config.py](Config.py) | Dataset paths and training settings |
| [lib/DBFDNet.py](lib/DBFDNet.py) | Vessel branches, regional context, snake convolutions and fusion |
| [utils/dataloader.py](utils/dataloader.py) | Image pairing, train and validation split, preprocessing and augmentation |
| [utils/targets.py](utils/targets.py) | Width estimation and branch supervision |
| [utils/losses.py](utils/losses.py) | Segmentation, branch and topology losses |
| [train_model.py](train_model.py) | Training, gradient accumulation, validation and weight saving |
| [utils/metrics.py](utils/metrics.py) | Dice, clDice, HD95 and SEN |
| [utils/utils.py](utils/utils.py) | Seeding, atomic file writes and epoch records |

Citation
--------

```bibtex
@unpublished{DBFDNet,
  author = {Duan, Zhikui and Wang, Pengfei and Yu, Xinmei and Wu, Qingyu and Yang, Guangguang and Li, Shiren},
  title = {Dual-Branch Learning with Vessel-Scale-Aware Feature Decoupling for Retinal Vessel Segmentation},
  note = {Manuscript}
}
```

from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from Config import (
    BATCH_SIZE,
    DATASET_NAME,
    EPOCHS,
    LEARNING_RATE,
    MICRO_BATCH_SIZE,
    NUM_WORKERS,
    RANDOM_SEED,
    SAVE_DIR,
)
from lib.DBFDNet import DBFDNet
from utils.dataloader import build_train_val_sets
from utils.losses import DBFDLoss
from utils.utils import atomic_save, record_epoch, seed_everything


def train_epoch(model, loader, criterion, optimizer, scaler, device, amp_dtype):
    model.train()
    totals = {key: 0.0 for key in ("loss", "seg", "g", "l", "s", "skel")}
    seen = 0
    for step, batch in enumerate(loader, start=1):
        batch_size = len(batch["image"])
        optimizer.zero_grad(set_to_none=True)
        for start in range(0, batch_size, MICRO_BATCH_SIZE):
            stop = min(start + MICRO_BATCH_SIZE, batch_size)
            chunk = {k: v[start:stop].to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                outputs = model(chunk["image"], chunk["fov"])
            loss, terms = criterion(outputs, chunk)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite training loss: {loss.item()}")
            count = stop - start
            scaler.scale(loss * (count / batch_size)).backward()
            totals["loss"] += loss.item() * count
            for key, value in terms.items():
                totals[key] += value.item() * count
            seen += count
        scaler.step(optimizer)
        scaler.update()
        if step == 1 or step % 10 == 0 or step == len(loader):
            print(f"  {step}/{len(loader)} batches | loss={totals['loss'] / seen:.4f}", flush=True)
    return {key: value / seen for key, value in totals.items()}


@torch.no_grad()
def validate(model, loader, device, amp_dtype):
    model.eval()
    scores = []
    for batch in loader:
        image, fov, full = (batch[key].to(device) for key in ("image", "fov", "full"))
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            prediction = model(image, fov)["vessel_logits"]
        pred = prediction >= 0
        target = full.bool()
        dims = (1, 2, 3)
        intersect = (pred & target).sum(dims).float()
        area = pred.sum(dims) + target.sum(dims)
        scores.extend(torch.where(area > 0, 2 * intersect / area.clamp_min(1), 1.0).tolist())
    return float(np.mean(scores))


def main():
    if not 1 <= MICRO_BATCH_SIZE <= BATCH_SIZE or EPOCHS < 1:
        raise ValueError("Require EPOCHS >= 1 and 1 <= MICRO_BATCH_SIZE <= BATCH_SIZE.")

    seed_everything(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = None
    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    train_set, val_set = build_train_val_sets(Path(SAVE_DIR) / "target_cache")
    loader_args = dict(num_workers=NUM_WORKERS, pin_memory=device.type == "cuda")
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, **loader_args)
    val_loader = DataLoader(val_set, batch_size=1, **loader_args)
    model = DBFDNet().to(device)
    criterion = DBFDLoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0)

    run_dir = Path(SAVE_DIR) / f"seed_{RANDOM_SEED}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    run_dir.mkdir(parents=True, exist_ok=False)
    print(
        f"DBFDNet | {DATASET_NAME} | {device} | seed {RANDOM_SEED} | "
        f"train {len(train_set)} | val {len(val_set)} | "
        f"batch {BATCH_SIZE} (micro {MICRO_BATCH_SIZE})",
        flush=True,
    )
    print(f"Output: {run_dir}", flush=True)

    best_dice = -1.0
    for epoch in range(1, EPOCHS + 1):
        train = train_epoch(model, train_loader, criterion, optimizer, scaler, device, amp_dtype)
        val_dice = validate(model, val_loader, device, amp_dtype)
        if val_dice > best_dice:
            atomic_save(run_dir / "best_model.pth", lambda stream: torch.save(model.state_dict(), stream))
            best_dice = val_dice
        record_epoch(run_dir / "training.csv", {"epoch": epoch, **train, "val_dice": val_dice})
        print(
            f"Epoch {epoch}/{EPOCHS} | loss={train['loss']:.4f} | "
            f"val_dice={val_dice:.4f} | best_dice={best_dice:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()

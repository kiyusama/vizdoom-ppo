from pathlib import Path

import torch

MODEL_DIR = Path("models")


def save_checkpoint(path, model, optimizer, scheduler, steps):
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "steps": steps,
        },
        path,
    )


def latest_checkpoint():
    return max(MODEL_DIR.rglob("*.pt"))

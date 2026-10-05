"""Train the network on prepared shards, with the learning rate on a wall clock schedule.

Usage: python -m wren.train <shard dir> <output dir> <minutes> [dim layers heads ffn]
"""

import glob
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from wren.model import Wren, Config, save

BATCH = int(os.environ.get("BATCH", 2048))
PEAK_LR = 1e-3
WARMUP_STEPS = 1000
VALUE_WEIGHT = 1.0
VAL_SIZE = 50_000
CHECKPOINT_MINUTES = 10
LOG_EVERY = 500


def load_shards(directory: str, device: str) -> dict[str, torch.Tensor]:
    files = sorted(glob.glob(f"{directory}/shard_*.npz"))
    parts = [np.load(f) for f in files]
    keys = ("pieces", "meta", "value", "pol_idx", "pol_p")
    return {k: torch.from_numpy(np.concatenate([p[k] for p in parts])).to(device) for k in keys}


def losses(model, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    policy, value = model(batch["pieces"], batch["meta"])
    logp = F.log_softmax(policy.float(), dim=1)
    idx = batch["pol_idx"].long()
    mask = idx >= 0
    picked = torch.gather(logp, 1, idx.clamp(min=0))
    policy_loss = -(picked * batch["pol_p"].float() * mask).sum(1).mean()
    value_loss = F.binary_cross_entropy_with_logits(value.float(), batch["value"].float())
    top1 = (policy.argmax(1) == idx[:, 0]).float().mean()
    return policy_loss, value_loss, top1


@torch.no_grad()
def evaluate(model, val: dict[str, torch.Tensor]) -> tuple[float, float, float]:
    model.eval()
    totals = np.zeros(3)
    n = 0
    for start in range(0, len(val["pieces"]), BATCH):
        batch = {k: v[start:start + BATCH] for k, v in val.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = losses(model, batch)
        totals += np.array([o.item() for o in out]) * len(batch["pieces"])
        n += len(batch["pieces"])
    model.train()
    return tuple(totals / n)


def lr_at(step: int, fraction: float) -> float:
    if step < WARMUP_STEPS:
        return PEAK_LR * step / WARMUP_STEPS
    return PEAK_LR * 0.5 * (1 + math.cos(math.pi * min(fraction, 1.0)))


def main() -> None:
    shard_dir, out_dir, minutes = sys.argv[1], Path(sys.argv[2]), float(sys.argv[3])
    cfg = Config(*map(int, sys.argv[4:8])) if len(sys.argv) > 4 else Config()
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = "cuda"

    data = load_shards(shard_dir, device)
    total = len(data["pieces"])
    val = {k: v[total - VAL_SIZE:] for k, v in data.items()}
    train_size = total - VAL_SIZE
    print(f"{train_size} training positions, {VAL_SIZE} validation", flush=True)

    model = Wren(cfg).to(device)
    print(f"{sum(p.numel() for p in model.parameters())} parameters, config {cfg}", flush=True)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2 and "square" not in n]
    other = [p for n, p in model.named_parameters() if not (p.dim() >= 2 and "square" not in n)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": other, "weight_decay": 0.0}],
                            lr=PEAK_LR, betas=(0.9, 0.95), fused=True)
    step_fn = torch.compile(model)

    budget = minutes * 60
    start = last_ckpt = time.time()
    step = 0
    running = np.zeros(3)
    generator = torch.Generator(device=device).manual_seed(0)
    while True:
        elapsed = time.time() - start
        if elapsed >= budget:
            break
        for group in opt.param_groups:
            group["lr"] = lr_at(step, elapsed / budget)
        idx = torch.randint(0, train_size, (BATCH,), device=device, generator=generator)
        batch = {k: v[idx] for k, v in data.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            policy_loss, value_loss, top1 = losses(step_fn, batch)
            loss = policy_loss + VALUE_WEIGHT * value_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        running += np.array([policy_loss.item(), value_loss.item(), top1.item()]) if step % 50 == 0 else 0
        if step % LOG_EVERY == 0:
            p, v, t = running / (LOG_EVERY / 50)
            running[:] = 0
            seen = step * BATCH
            print(f"step {step} min {elapsed / 60:.1f} epochs {seen / train_size:.2f} lr {opt.param_groups[0]['lr']:.2e} "
                  f"policy {p:.4f} value {v:.4f} top1 {t:.3f} pos/s {seen / max(elapsed, 1):.0f}", flush=True)
        if time.time() - last_ckpt >= CHECKPOINT_MINUTES * 60:
            vp, vv, vt = evaluate(model, val)
            print(f"VAL step {step} policy {vp:.4f} value {vv:.4f} top1 {vt:.3f}", flush=True)
            save(model, str(out_dir / "latest.pt"))
            last_ckpt = time.time()

    vp, vv, vt = evaluate(model, val)
    print(f"VAL final step {step} policy {vp:.4f} value {vv:.4f} top1 {vt:.3f}", flush=True)
    save(model, str(out_dir / "final.pt"))
    print("TRAINING_DONE", flush=True)


if __name__ == "__main__":
    main()

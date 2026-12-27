"""Training loop: mixed precision, resume, best-checkpoint selection on the validation set."""

import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data.augment import augment
from ..data.dataset import Patches
from ..metrics import dice
from ..models.losses import deep_loss
from ..models.unet import build_model
from .inference import pick_device, sliding_window


def validate(model, cfg, work, ids, device):
    model.eval()
    scores = []
    for cid in ids:
        x = torch.from_numpy(np.load(work / "cache" / f"{cid}_x.npy").astype(np.float32))
        y = np.load(work / "cache" / f"{cid}_y.npy") > 0
        p = sliding_window(model, x, cfg["patch"], device).numpy() > 0.5
        scores.append([dice(a, b) for a, b in zip(p, y)])
    model.train()
    return np.mean(scores, 0)


def load_init(model, ckpt, cfg):
    """Copy an earlier model's weights. Regions it did not know start from scratch."""
    old, new = list(ckpt["cfg"]["regions"]), list(cfg["regions"])
    if set(old) - set(new) or ckpt["cfg"]["patch"] != cfg["patch"]:
        raise ValueError("The starting model predicts regions this config lacks, or uses another patch size")
    state = model.state_dict()
    for k, v in ckpt["model"].items():
        if k.startswith("heads."):  # one output per region, matched by name
            for i, r in enumerate(old):
                state[k][new.index(r)] = v[i]
        else:
            state[k] = v
    model.load_state_dict(state)
    if len(new) > len(old):
        print("New regions, learned from scratch:", [r for r in new if r not in old])


def train(work, cfg, out, max_hours=None, init=None):
    """Train, resume, or (with init) continue from the weights of an earlier model."""
    work, out = Path(work), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg["seed"])
    device, splits = pick_device(), json.loads((work / "splits.json").read_text())
    stats = json.loads((work / "stats.json").read_text()) if (work / "stats.json").exists() else None
    if device == "cpu":
        print("No GPU found: fine for the demo, far too slow for a real dataset.")
    else:
        torch.backends.cudnn.benchmark = True
    model = build_model(cfg).to(device)
    print(f"Model: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters on {device}")
    opt = torch.optim.AdamW(model.parameters(), cfg["lr"], weight_decay=cfg["weight_decay"])
    total = cfg["iterations"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: max(1 - i / total, 1e-3) ** 0.9)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    step, best = 0, -1.0
    last = out / "last.pt"
    if last.exists():
        s = torch.load(last, map_location=device, weights_only=True)
        if s["cfg"]["regions"] != cfg["regions"] or s["cfg"]["patch"] != cfg["patch"]:
            raise ValueError(f"{last} belongs to a different config. Use a new --out folder.")
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        sched.load_state_dict(s["sched"])
        scaler.load_state_dict(s["scaler"])
        step, best = s["step"], s["best"]
        print(f"Resuming at iteration {step}")
    elif init:
        s = torch.load(init, map_location=device, weights_only=True)
        load_init(model, s, cfg)
        print(f"Starting from the weights in {init}")
    if step >= total:
        print("Training already finished")
        return best
    data = Patches(work, splits["train"], cfg, (total - step) * cfg["batch"])
    loader = DataLoader(
        data, cfg["batch"], num_workers=cfg["workers"], pin_memory=device == "cuda", drop_last=True
    )
    log = out / "log.csv"
    if not log.exists():
        with open(log, "w", newline="") as f:
            csv.writer(f).writerow(["iteration", "loss", "mean_dice", *cfg["regions"]])
    val_ids = splits["val"][: cfg["val_cases"]]
    t0, first, losses = time.time(), step, []
    model.train()
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.no_grad():
            x, y = augment(x, y, cfg["spacing"] or [1, 1, 1])
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=device == "cuda"):
            loss = deep_loss(model(x), y)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Loss became {loss.item()} at iteration {step}; lower 'lr'")
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        losses.append(loss.item())
        step += 1
        out_of_time = max_hours and (time.time() - t0) / 3600 > max_hours
        if step % cfg["val_every"] == 0 or step == total or out_of_time:
            d = validate(model, cfg, work, val_ids, device)
            pace = (time.time() - t0) / (step - first)
            print(
                f"iter {step}/{total}  loss {np.mean(losses):.3f}  Dice "
                + "  ".join(f"{r} {v:.3f}" for r, v in zip(cfg["regions"], d))
                + f"  ({(total - step) * pace / 3600:.1f} h left)",
                flush=True,
            )
            with open(log, "a", newline="") as f:
                csv.writer(f).writerow([step, np.mean(losses), d.mean(), *d])
            losses = []
            core = dict(model=model.state_dict(), cfg=cfg, stats=stats, step=step)
            if d.mean() > best:
                best = float(d.mean())
                torch.save(core, out / "best.pt")
            tmp = out / "last.tmp"  # never leave a half-written checkpoint
            torch.save(
                {
                    **core,
                    "best": best,
                    "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(),
                },
                tmp,
            )
            tmp.replace(last)
            if out_of_time and step < total:
                print("Time limit reached. Run the same command again to continue.")
                break
    print(f"Best validation Dice {best:.3f}")
    return best

#!/usr/bin/env python
"""
ACDC cine-MRI segmentation: train, predict, post-process, evaluate -- one script.

Model     : --arch 2d   : 2D U-Net (slice-wise)                      [baseline]
            --arch 2.5d : 2D U-Net, input = slice + both neighbouring slices (3 channels)
            --arch 3d   : 3D U-Net, patch-based training (12 x 176 x 176 patches),
                          in-plane-only pooling for the first 3 levels (anisotropic data),
                          sliding-window inference
            All: in-plane resampled to 1.25 mm, 224x224 crop, same loss / optimiser /
            schedule / augmentation / iteration budget / checkpoint selection.
Training  : 5-fold cross-validation over patients 001-100, stratified by Group.
            In every fold: 20 patients are held out (predicted by that fold's model),
            and 20 of the remaining 80 are a validation set used to pick the best
            epoch by mean validation Dice (RV, MYO, LV). The model trains on the other 60.
Prediction: training patients -> predicted by the fold model that never saw them.
            testing patients 101-150 -> ensemble (mean softmax) of the 5 fold models.
Output    : <pred_root>/{training,testing}/patientXXX/
              Info.cfg                       (copied unchanged)
              patientXXX_frameYY_gt.nii.gz    (predicted ED / ES masks)
              patientXXX_4d_seg.nii.gz        (predicted mask for every cine frame)
            Same shape / affine / header as the source image, dtype uint8, labels {0,1,2,3}.
Post-proc : largest 3D connected component per label, LV cavity hole filling.
Metrics   : Dice + Hausdorff distance (mm) per structure at ED and ES, patients 101-150
            (and, for reference, the cross-validated patients 001-100).

Usage (CPU):
    python acdc_segment.py --data-root . --pred-root ./ACDC_pred --work-dir ./runs/acdc_unet2d
Usage (GPU, e.g. Google Colab): add --device cuda (mixed precision is used automatically).

Stages can be run separately (--stage train | predict | eval | all). Training is
resumable: a fold whose best.pt and done-marker already exist is skipped.
"""
import argparse
import csv
import json
import math
import os
import random
import shutil
import sys
import time
from glob import glob

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage

LABELS = {1: "RV", 2: "MYO", 3: "LV"}
DEVICE = torch.device("cpu")   # set in main() from --device
TARGET_SPACING = 1.25  # mm, in-plane
CROP = 224


# ----------------------------------------------------------------------------- data
def read_info(path):
    info = {}
    with open(path) as f:
        for line in f:
            if ":" in line:
                k, v = line.split(":", 1)
                info[k.strip()] = v.strip()
    return info


def list_patients(split_dir):
    return sorted(d for d in os.listdir(split_dir)
                  if d.startswith("patient") and os.path.isdir(os.path.join(split_dir, d)))


def frame_paths(pdir, pid):
    info = read_info(os.path.join(pdir, "Info.cfg"))
    out = {}
    for phase in ("ED", "ES"):
        fr = int(info[phase])
        out[phase] = (os.path.join(pdir, f"{pid}_frame{fr:02d}.nii.gz"),
                      os.path.join(pdir, f"{pid}_frame{fr:02d}_gt.nii.gz"),
                      f"{pid}_frame{fr:02d}_gt.nii.gz")
    return info, out


def normalize(vol):
    """Per-volume robust z-score. vol: (X, Y, Z)."""
    vol = vol.astype(np.float32)
    lo, hi = np.percentile(vol, (0.5, 99.5))
    vol = np.clip(vol, lo, hi)
    return ((vol - vol.mean()) / (vol.std() + 1e-6)).astype(np.float32)


def crop_or_pad(t, size, fill):
    """t: (C, H, W) tensor -> (C, size, size), centred. Returns tensor and the offsets."""
    _, h, w = t.shape
    out = t.new_full((t.shape[0], size, size), fill) if not isinstance(fill, torch.Tensor) else None
    sh, sw = max(0, (h - size) // 2), max(0, (w - size) // 2)       # source start
    dh, dw = max(0, (size - h) // 2), max(0, (size - w) // 2)       # dest start
    ch, cw = min(h, size), min(w, size)
    out[:, dh:dh + ch, dw:dw + cw] = t[:, sh:sh + ch, sw:sw + cw]
    return out, (sh, sw, dh, dw, ch, cw)


def to_model_space(vol, spacing):
    """vol (X, Y, Z) normalised -> tensor (Z, 1, CROP, CROP) and geometry needed to invert."""
    X, Y, Z = vol.shape
    rx, ry = (max(1, int(round(X * spacing[0] / TARGET_SPACING))),
              max(1, int(round(Y * spacing[1] / TARGET_SPACING))))
    t = torch.from_numpy(np.ascontiguousarray(vol.transpose(2, 0, 1)))[:, None]  # Z,1,X,Y
    t = F.interpolate(t, size=(rx, ry), mode="bilinear", align_corners=False)[:, 0]
    t, off = crop_or_pad(t, CROP, 0.0)
    return t[:, None], (X, Y, rx, ry, off)


def labels_to_model_space(lab, spacing):
    X, Y, Z = lab.shape
    rx, ry = (max(1, int(round(X * spacing[0] / TARGET_SPACING))),
              max(1, int(round(Y * spacing[1] / TARGET_SPACING))))
    oh = F.one_hot(torch.from_numpy(lab.transpose(2, 0, 1).astype(np.int64)), 4)
    oh = oh.permute(0, 3, 1, 2).float()                                   # Z,4,X,Y
    oh = F.interpolate(oh, size=(rx, ry), mode="bilinear", align_corners=False)
    lab_r = oh.argmax(1).to(torch.uint8)                                  # Z,rx,ry
    lab_r, _ = crop_or_pad(lab_r, CROP, 0)
    return lab_r


def probs_to_native(probs, geom):
    """probs (Z, 4, CROP, CROP) -> (4, X, Y, Z) numpy in native grid."""
    X, Y, rx, ry, (sh, sw, dh, dw, ch, cw) = geom
    Z = probs.shape[0]
    full = probs.new_zeros((Z, 4, rx, ry))
    full[:, 0] = 1.0                                                     # outside crop = background
    full[:, :, sh:sh + ch, sw:sw + cw] = probs[:, :, dh:dh + ch, dw:dw + cw]
    full = F.interpolate(full, size=(X, Y), mode="bilinear", align_corners=False)
    return full.permute(1, 2, 3, 0).numpy()


def load_training_slices(root_train, pids):
    """Return images (N,1,CROP,CROP) float32 and labels (N,CROP,CROP) uint8 for ED+ES of pids."""
    imgs, labs = [], []
    for pid in pids:
        pdir = os.path.join(root_train, pid)
        _, fr = frame_paths(pdir, pid)
        for phase in ("ED", "ES"):
            img_p, gt_p, _ = fr[phase]
            im = nib.load(img_p)
            sp = im.header.get_zooms()[:2]
            x, _ = to_model_space(normalize(np.asanyarray(im.dataobj)), sp)
            y = labels_to_model_space(np.asanyarray(nib.load(gt_p).dataobj), sp)
            imgs.append(x)
            labs.append(y)
    return torch.cat(imgs), torch.cat(labs)


def load_val_volumes(root_train, pids):
    vols = []
    for pid in pids:
        pdir = os.path.join(root_train, pid)
        _, fr = frame_paths(pdir, pid)
        for phase in ("ED", "ES"):
            img_p, gt_p, _ = fr[phase]
            im = nib.load(img_p)
            sp = im.header.get_zooms()[:2]
            x, _ = to_model_space(normalize(np.asanyarray(im.dataobj)), sp)
            y = labels_to_model_space(np.asanyarray(nib.load(gt_p).dataobj), sp)
            vols.append((x, y))
    return vols


def neighbours(x):
    """(Z,1,H,W) -> (Z,3,H,W): slices z-1, z, z+1 (edge slices repeated)."""
    xp = torch.cat([x[:1], x, x[-1:]])
    return torch.cat([xp[:-2], xp[1:-1], xp[2:]], 1)


# ---------------------------------------------------------------------------- model
class ConvBlock(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.LeakyReLU(0.01, True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.LeakyReLU(0.01, True))


class UNet(nn.Module):
    def __init__(self, base=32, depth=5, n_classes=4, in_ch=1):
        super().__init__()
        chs = [base * 2 ** i for i in range(depth)]
        self.down = nn.ModuleList()
        cin = in_ch
        for c in chs:
            self.down.append(ConvBlock(cin, c))
            cin = c
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for c in reversed(chs[:-1]):
            self.up.append(nn.ConvTranspose2d(cin, c, 2, stride=2))
            self.dec.append(ConvBlock(2 * c, c))
            cin = c
        self.head = nn.Conv2d(cin, n_classes, 1)

    def forward(self, x):
        skips = []
        for i, blk in enumerate(self.down):
            x = blk(x)
            if i < len(self.down) - 1:
                skips.append(x)
                x = F.max_pool2d(x, 2)
        for up, dec in zip(self.up, self.dec):
            x = up(x)
            x = dec(torch.cat([x, skips.pop()], 1))
        return self.head(x)


class ConvBlock3D(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(
            nn.Conv3d(cin, cout, 3, padding=1, bias=False), nn.InstanceNorm3d(cout, affine=True),
            nn.LeakyReLU(0.01, True),
            nn.Conv3d(cout, cout, 3, padding=1, bias=False), nn.InstanceNorm3d(cout, affine=True),
            nn.LeakyReLU(0.01, True))


class UNet3D(nn.Module):
    """3D U-Net for anisotropic cine-MRI (1.25 x 1.25 x 5-10 mm): the first three poolings are
    in-plane only, the last one also halves the slice axis. InstanceNorm (batch is only 2)."""
    POOLS = [(1, 2, 2), (1, 2, 2), (1, 2, 2), (2, 2, 2)]

    def __init__(self, base=16, n_classes=4):
        super().__init__()
        chs = [base * 2 ** i for i in range(len(self.POOLS) + 1)]
        self.down = nn.ModuleList()
        cin = 1
        for c in chs:
            self.down.append(ConvBlock3D(cin, c))
            cin = c
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for c, p in zip(reversed(chs[:-1]), reversed(self.POOLS)):
            self.up.append(nn.ConvTranspose3d(cin, c, p, stride=p))
            self.dec.append(ConvBlock3D(2 * c, c))
            cin = c
        self.head = nn.Conv3d(cin, n_classes, 1)

    def forward(self, x):
        skips = []
        for i, blk in enumerate(self.down):
            x = blk(x)
            if i < len(self.down) - 1:
                skips.append(x)
                x = F.max_pool3d(x, self.POOLS[i])
        for up, dec in zip(self.up, self.dec):
            x = up(x)
            x = dec(torch.cat([x, skips.pop()], 1))
        return self.head(x)


def build_model(arch, base):
    if arch == "3d":
        m = UNet3D(base=base)
    else:
        m = UNet(base=base, in_ch=3 if arch == "2.5d" else 1)
    m.arch = arch
    return m


def augment(x, y):
    """Batched random in-plane affine (rotation, scale, shift) + gamma + noise.
    x (B,C,H,W), y (B,K,H,W) float labels. Every channel of a sample gets the same transform,
    so the neighbouring slices (2.5D) and all slices of a 3D patch stay aligned."""
    B, d = x.shape[0], x.device
    ang = (torch.rand(B, device=d) * 2 - 1) * math.radians(20)
    sc = torch.exp((torch.rand(B, device=d) * 2 - 1) * math.log(1.2))
    tx, ty = (torch.rand(B, device=d) * 2 - 1) * 0.1, (torch.rand(B, device=d) * 2 - 1) * 0.1
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    x = x.float()
    theta = theta.float()
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    y = F.grid_sample(y.float(), grid, mode="nearest", padding_mode="zeros",
                      align_corners=False).long()
    # gamma on min-max scaled intensities, then restore range
    mn = x.amin((1, 2, 3), keepdim=True)
    mx = x.amax((1, 2, 3), keepdim=True)
    g = torch.exp((torch.rand(B, 1, 1, 1, device=d) * 2 - 1) * math.log(1.5))
    x = ((x - mn) / (mx - mn + 1e-6)) ** g * (mx - mn) + mn
    x = x + torch.randn_like(x) * 0.05 * (torch.rand(B, 1, 1, 1, device=d) < 0.3)
    return x, y


def dice_ce_loss(logits, y):
    logits = logits.float()
    ce = F.cross_entropy(logits, y)
    p = logits.softmax(1)
    oh = F.one_hot(y, 4).movedim(-1, 1).float()
    dims = (0,) + tuple(range(2, logits.ndim))
    inter = (p * oh).sum(dims)
    den = p.sum(dims) + oh.sum(dims)
    dice = (2 * inter + 1e-5) / (den + 1e-5)
    return ce + (1 - dice[1:].mean())


PATCH3D = (12, 176, 176)


def _starts(n, w, step):
    if n <= w:
        return [0]
    s = list(range(0, n - w, step))
    return s + [n - w]


@torch.no_grad()
def predict_3d(m, x):
    """Sliding-window 3D inference. x (Z,1,H,W) -> softmax (Z,4,H,W)."""
    pz, ph, pw = PATCH3D
    Z, _, H, W = x.shape
    vol = x[:, 0]
    Zp = max(Z, pz)
    if Zp > Z:                                             # pad short stacks
        vol = torch.cat([vol, vol.new_zeros((Zp - Z, H, W))])
    acc = torch.zeros((4, Zp, H, W))
    cnt = torch.zeros((1, Zp, H, W))
    for z in _starts(Zp, pz, pz // 2):
        for h in _starts(H, ph, ph // 2):
            for w in _starts(W, pw, pw // 2):
                patch = vol[z:z + pz, h:h + ph, w:w + pw][None, None].to(DEVICE)
                with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
                    p = m(patch).float().softmax(1)[0].cpu()
                acc[:, z:z + pz, h:h + ph, w:w + pw] += p
                cnt[:, z:z + pz, h:h + ph, w:w + pw] += 1
    return (acc / cnt)[:, :Z].permute(1, 0, 2, 3)


@torch.no_grad()
def predict_slices(models, x, batch=32):
    """x (Z,1,H,W) model-space volume -> mean softmax over models (Z,4,H,W)."""
    out = None
    for m in models:
        m.eval()
        arch = getattr(m, "arch", "2d")
        if arch == "3d":
            p = predict_3d(m, x)
        else:
            xi = neighbours(x) if arch == "2.5d" else x
            with torch.autocast(DEVICE.type, enabled=DEVICE.type == "cuda"):
                p = torch.cat([m(xi[i:i + batch].to(DEVICE)).float().softmax(1).cpu()
                               for i in range(0, xi.shape[0], batch)])
        out = p if out is None else out + p
    return out / len(models)


def sample_3d_batch(vols, batch):
    """Random 12x176x176 patches from model-space volumes; short stacks zero-padded."""
    pz, ph, pw = PATCH3D
    xs, ys = [], []
    for i in torch.randint(0, len(vols), (batch,)).tolist():
        x, y = vols[i]
        x, y = x[:, 0], y
        Z, H, W = x.shape
        if Z < pz:
            x = torch.cat([x, x.new_zeros((pz - Z, H, W))])
            y = torch.cat([y, y.new_zeros((pz - Z, H, W))])
            Z = pz
        z = random.randint(0, Z - pz)
        h = random.randint(0, H - ph)
        w = random.randint(0, W - pw)
        xs.append(x[z:z + pz, h:h + ph, w:w + pw])
        ys.append(y[z:z + pz, h:h + ph, w:w + pw])
    return torch.stack(xs), torch.stack(ys)


def volume_dice(pred, gt):
    ds = []
    for c in (1, 2, 3):
        a, b = pred == c, gt == c
        s = a.sum() + b.sum()
        ds.append(1.0 if s == 0 else float(2 * (a & b).sum()) / float(s))
    return ds


# ------------------------------------------------------------------------- training
def make_splits(root_train, seed, n_folds=5, n_val=20):
    pids = list_patients(root_train)
    groups = {}
    for p in pids:
        groups.setdefault(read_info(os.path.join(root_train, p, "Info.cfg"))["Group"], []).append(p)
    rng = random.Random(seed)
    for g in sorted(groups):
        rng.shuffle(groups[g])
    folds = [[] for _ in range(n_folds)]
    for g in sorted(groups):
        for i, p in enumerate(groups[g]):
            folds[i % n_folds].append(p)
    group_of = {p: g for g, ps in groups.items() for p in ps}
    splits = []
    for k in range(n_folds):
        rest = [p for j in range(n_folds) if j != k for p in folds[j]]
        # stratified validation subset of the remaining 80
        by_g = {}
        for p in rest:
            by_g.setdefault(group_of[p], []).append(p)
        val = []
        per_g = max(1, n_val // len(by_g))
        for g in sorted(by_g):
            ps = sorted(by_g[g])
            rng.shuffle(ps)
            val += ps[:per_g]
        train = sorted(p for p in rest if p not in val)
        splits.append({"fold": k, "heldout": sorted(folds[k]), "val": sorted(val), "train": train})
    return splits


def train_fold(args, split, root_train, fold_dir):
    os.makedirs(fold_dir, exist_ok=True)
    done = os.path.join(fold_dir, "done.json")
    if os.path.exists(done) and not args.retrain:
        print(f"[fold {split['fold']}] already trained -> skipping ({done})")
        return
    torch.manual_seed(args.seed + split["fold"])
    np.random.seed(args.seed + split["fold"])
    random.seed(args.seed + split["fold"])
    t0 = time.time()
    if args.arch == "3d":
        trvols = load_val_volumes(root_train, split["train"])
        ntr = f"volumes={len(trvols)}"
    else:
        trvols = load_val_volumes(root_train, split["train"])
        xtr = torch.cat([neighbours(x) if args.arch == "2.5d" else x for x, _ in trvols])
        ytr = torch.cat([y for _, y in trvols])
        del trvols
        ntr = f"slices={len(xtr)} channels={xtr.shape[1]}"
    val = load_val_volumes(root_train, split["val"])
    print(f"[fold {split['fold']}] arch={args.arch} train {ntr}  val volumes={len(val)}  "
          f"(loaded in {time.time() - t0:.0f}s)")

    model = build_model(args.arch, args.base_ch).to(DEVICE)
    use_amp = DEVICE.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total = args.epochs * args.iters
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: (1 - it / total) ** 0.9)
    best, best_ep, log, start = -1.0, -1, [], 1
    last = os.path.join(fold_dir, "last.pt")
    if os.path.exists(last) and not args.retrain:      # resume an interrupted fold
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        best, best_ep, log, start = ck["best"], ck["best_ep"], ck["log"], ck["epoch"] + 1
        torch.set_rng_state(ck["rng"])
        if "py_rng" in ck:
            random.setstate(ck["py_rng"])
        print(f"[fold {split['fold']}] resuming after epoch {ck['epoch']} (best {best:.4f} @ {best_ep})")
    for ep in range(start, args.epochs + 1):
        model.train()
        t0, tl = time.time(), 0.0
        for _ in range(args.iters):
            if args.arch == "3d":
                xb, yb = sample_3d_batch(trvols, args.batch)          # (B,Z,H,W)
                x, y = augment(xb.to(DEVICE), yb.to(DEVICE))
                x = x[:, None]                                          # (B,1,Z,H,W)
            else:
                idx = torch.randint(0, len(xtr), (args.batch,))
                x, y = augment(xtr[idx].to(DEVICE), ytr[idx][:, None].to(DEVICE))
                y = y[:, 0]
            with torch.autocast(DEVICE.type, enabled=use_amp):
                logits = model(x)
            loss = dice_ce_loss(logits, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += loss.item()
        # validation: 3D Dice per volume, mean over RV/MYO/LV
        model.eval()
        ds = []
        for x, y in val:
            pred = predict_slices([model], x).argmax(1).to(torch.uint8)
            ds.append(volume_dice(pred.numpy(), y.numpy()))
        ds = np.array(ds)
        vd = float(ds.mean())
        rec = {"epoch": ep, "loss": tl / args.iters, "val_dice": vd,
               "val_RV": float(ds[:, 0].mean()), "val_MYO": float(ds[:, 1].mean()),
               "val_LV": float(ds[:, 2].mean()), "sec": time.time() - t0}
        log.append(rec)
        flag = ""
        if vd > best:
            best, best_ep = vd, ep
            torch.save({"state_dict": model.state_dict(), "base_ch": args.base_ch, "epoch": ep,
                        "arch": args.arch,
                        "val_dice": vd}, os.path.join(fold_dir, "best.pt"))
            flag = "  *best*"
        print(f"[fold {split['fold']}] ep {ep:3d}/{args.epochs} loss {rec['loss']:.4f} "
              f"val Dice {vd:.4f} (RV {rec['val_RV']:.3f} MYO {rec['val_MYO']:.3f} "
              f"LV {rec['val_LV']:.3f}) {rec['sec']:.0f}s{flag}", flush=True)
        with open(os.path.join(fold_dir, "log.json"), "w") as f:
            json.dump(log, f, indent=1)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "best": best, "best_ep": best_ep, "log": log, "epoch": ep,
                    "rng": torch.get_rng_state(), "py_rng": random.getstate()}, last + ".tmp")
        os.replace(last + ".tmp", last)
    with open(done, "w") as f:
        json.dump({"best_epoch": best_ep, "best_val_dice": best}, f, indent=1)
    print(f"[fold {split['fold']}] best epoch {best_ep}  val Dice {best:.4f}")


def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    m = build_model(ck.get("arch", "2d"), ck["base_ch"])     # old checkpoints = 2d baseline
    m.load_state_dict(ck["state_dict"])
    m.to(DEVICE).eval()
    return m


# --------------------------------------------------------------------- post-process
STRUCT3D = ndimage.generate_binary_structure(3, 3)


def keep_largest(seg):
    out = np.zeros_like(seg)
    for c in (1, 2, 3):
        m = seg == c
        if not m.any():
            continue
        lab, n = ndimage.label(m, structure=STRUCT3D)
        if n > 1:
            sizes = ndimage.sum(m, lab, range(1, n + 1))
            m = lab == (int(np.argmax(sizes)) + 1)
        out[m] = c
    return out


def postprocess(seg):
    """seg (X, Y, Z) uint8. Largest 3D component per label, then fill holes in LV cavity.
    Largest-component is applied again after filling, because filling can cut RV/MYO apart."""
    out = keep_largest(seg)
    lv = out == 3
    if lv.any():
        filled = np.zeros_like(lv)
        for z in range(lv.shape[2]):                      # slice-wise (thick slices, open apex/base)
            filled[:, :, z] = ndimage.binary_fill_holes(lv[:, :, z])
        filled = ndimage.binary_fill_holes(filled)          # plus any fully enclosed 3D holes
        out[filled] = 3
        out = keep_largest(out)
    return out


def segment_volume(models, vol, spacing):
    x, geom = to_model_space(normalize(vol), spacing)
    probs = predict_slices(models, x)
    seg = probs_to_native(probs, geom).argmax(0).astype(np.uint8)
    return postprocess(seg)


def save_like(data, ref_img, path):
    """Write uint8 data with the reference image's affine and header (shape/spacing preserved)."""
    assert data.shape == ref_img.shape, (data.shape, ref_img.shape)
    hdr = ref_img.header.copy()
    hdr.set_data_dtype(np.uint8)
    out = nib.Nifti1Image(data.astype(np.uint8), ref_img.affine, header=hdr)
    out.set_qform(ref_img.get_qform(), code=int(ref_img.header["qform_code"]))
    out.set_sform(ref_img.get_sform(), code=int(ref_img.header["sform_code"]))
    out.header.set_slope_inter(1.0, 0.0)
    tmp = path[:-len(".nii.gz")] + ".tmp.nii.gz"      # atomic write: no half-written files
    nib.save(out, tmp)
    os.replace(tmp, path)


def outputs_complete(src_dir, dst_dir, pid, do_4d):
    """True if this patient's outputs already exist and pass the format checks (resume)."""
    _, fr = frame_paths(src_dir, pid)
    need = [os.path.join(dst_dir, fr[ph][2]) for ph in ("ED", "ES")] + [os.path.join(dst_dir, "Info.cfg")]
    if do_4d:
        need.append(os.path.join(dst_dir, f"{pid}_4d_seg.nii.gz"))
    if not all(os.path.exists(f) for f in need):
        return False
    try:
        verify_output(src_dir, dst_dir, pid)
        return True
    except Exception:
        return False


def predict_patient(models, src_dir, dst_dir, pid, do_4d=True, copy_images=False):
    if outputs_complete(src_dir, dst_dir, pid, do_4d):
        return
    os.makedirs(dst_dir, exist_ok=True)
    shutil.copy2(os.path.join(src_dir, "Info.cfg"), os.path.join(dst_dir, "Info.cfg"))
    info, fr = frame_paths(src_dir, pid)
    for phase in ("ED", "ES"):
        img_p, _, out_name = fr[phase]
        dst = os.path.join(dst_dir, out_name)
        if os.path.abspath(dst) == os.path.abspath(os.path.join(src_dir, out_name)):
            raise RuntimeError("Refusing to overwrite ground truth: pred_root equals data_root")
        im = nib.load(img_p)
        seg = segment_volume(models, np.asanyarray(im.dataobj), im.header.get_zooms()[:2])
        save_like(seg, im, dst)
        if copy_images:
            shutil.copy2(img_p, os.path.join(dst_dir, os.path.basename(img_p)))
    if do_4d:
        p4 = os.path.join(src_dir, f"{pid}_4d.nii.gz")
        im4 = nib.load(p4)
        data4 = np.asanyarray(im4.dataobj)
        sp = im4.header.get_zooms()[:2]
        seg4 = np.zeros(data4.shape, np.uint8)
        for t in range(data4.shape[3]):
            seg4[..., t] = segment_volume(models, data4[..., t], sp)
        save_like(seg4, im4, os.path.join(dst_dir, f"{pid}_4d_seg.nii.gz"))
        if copy_images:
            shutil.copy2(p4, os.path.join(dst_dir, os.path.basename(p4)))


def verify_output(src_dir, dst_dir, pid):
    """Check the strict output contract for one patient."""
    _, fr = frame_paths(src_dir, pid)
    pairs = [(fr[ph][0], os.path.join(dst_dir, fr[ph][2])) for ph in ("ED", "ES")]
    p4 = os.path.join(dst_dir, f"{pid}_4d_seg.nii.gz")
    if os.path.exists(p4):
        pairs.append((os.path.join(src_dir, f"{pid}_4d.nii.gz"), p4))
    for src, dst in pairs:
        a, b = nib.load(src), nib.load(dst)
        d = np.asanyarray(b.dataobj)
        assert a.shape == b.shape, f"shape {dst}"
        assert np.allclose(a.affine, b.affine), f"affine {dst}"
        assert np.allclose(a.header.get_zooms(), b.header.get_zooms()), f"spacing {dst}"
        assert d.dtype == np.uint8 and b.get_data_dtype() == np.uint8, f"dtype {dst}"
        assert set(np.unique(d)).issubset({0, 1, 2, 3}), f"labels {dst}"
    with open(os.path.join(src_dir, "Info.cfg"), "rb") as f1, \
            open(os.path.join(dst_dir, "Info.cfg"), "rb") as f2:
        assert f1.read() == f2.read(), "Info.cfg differs"


# ------------------------------------------------------------------------- metrics
def surface_distances(a, b, spacing):
    """Distances (mm) from surface voxels of a to surface of b."""
    sa = a ^ ndimage.binary_erosion(a, structure=ndimage.generate_binary_structure(3, 1))
    sb = b ^ ndimage.binary_erosion(b, structure=ndimage.generate_binary_structure(3, 1))
    dt = ndimage.distance_transform_edt(~sb, sampling=spacing)
    return dt[sa]


def hausdorff(pred, gt, spacing):
    if not pred.any() and not gt.any():
        return 0.0, 0.0
    if not pred.any() or not gt.any():
        return float("nan"), float("nan")
    d = np.concatenate([surface_distances(pred, gt, spacing), surface_distances(gt, pred, spacing)])
    return float(d.max()), float(np.percentile(d, 95))


def evaluate(src_split, pred_split, pids, out_csv):
    rows = []
    for pid in pids:
        _, fr = frame_paths(os.path.join(src_split, pid), pid)
        for phase in ("ED", "ES"):
            _, gt_p, name = fr[phase]
            if not os.path.exists(gt_p):
                continue
            g = nib.load(gt_p)
            gt = np.asanyarray(g.dataobj).astype(np.uint8)
            pr = np.asanyarray(nib.load(os.path.join(pred_split, pid, name)).dataobj)
            sp = tuple(float(s) for s in g.header.get_zooms()[:3])
            for c, sname in LABELS.items():
                a, b = pr == c, gt == c
                s = a.sum() + b.sum()
                dice = 1.0 if s == 0 else 2.0 * (a & b).sum() / s
                hd, hd95 = hausdorff(a, b, sp)
                rows.append({"patient": pid, "phase": phase, "structure": sname,
                             "dice": float(dice), "hd_mm": hd, "hd95_mm": hd95})
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summary = []
    for phase in ("ED", "ES"):
        for sname in LABELS.values():
            r = [x for x in rows if x["phase"] == phase and x["structure"] == sname]
            dv = np.array([x["dice"] for x in r])
            hv = np.array([x["hd_mm"] for x in r])
            h9 = np.array([x["hd95_mm"] for x in r])
            summary.append({"phase": phase, "structure": sname, "n": len(r),
                            "dice_mean": np.mean(dv), "dice_std": np.std(dv),
                            "hd_mean": np.nanmean(hv), "hd_std": np.nanstd(hv),
                            "hd95_mean": np.nanmean(h9)})
    return rows, summary


def print_summary(title, summary, path):
    lines = [f"## {title}", "",
             "| Phase | Structure | n | Dice (mean +/- sd) | HD mm (mean +/- sd) | HD95 mm |",
             "|---|---|---|---|---|---|"]
    for s in summary:
        lines.append(f"| {s['phase']} | {s['structure']} | {s['n']} | "
                     f"{s['dice_mean']:.3f} +/- {s['dice_std']:.3f} | "
                     f"{s['hd_mean']:.2f} +/- {s['hd_std']:.2f} | {s['hd95_mean']:.2f} |")
    text = "\n".join(lines) + "\n"
    print(text)
    with open(path, "a", encoding="utf-8") as f:
        f.write(text + "\n")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=".", help="folder containing training/ and testing/")
    ap.add_argument("--pred-root", default="./ACDC_pred", help="NEW folder for predicted masks")
    ap.add_argument("--work-dir", default="./runs/acdc_unet2d", help="checkpoints, logs, metrics")
    ap.add_argument("--stage", default="all", choices=["all", "train", "predict", "eval"])
    ap.add_argument("--arch", default="2d", choices=["2d", "2.5d", "3d"],
                    help="2d (baseline), 2.5d (neighbouring slices as channels), 3d (patch-based)")
    ap.add_argument("--splits", default=None,
                    help="use this splits.json (so every model shares the same folds)")
    ap.add_argument("--folds", default="0,1,2,3,4", help="folds to train (others must exist to predict)")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--iters", type=int, default=100, help="iterations per epoch")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--base-ch", type=int, default=32)
    ap.add_argument("--n-val", type=int, default=20, help="validation patients per fold")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"],
                    help="cpu (default), cuda (NVIDIA GPU, e.g. Colab) or auto")
    ap.add_argument("--no-4d", action="store_true", help="skip the 4D cine segmentation")
    ap.add_argument("--copy-images", action="store_true",
                    help="also copy the ED/ES images and 4D cine into pred_root")
    ap.add_argument("--retrain", action="store_true", help="retrain folds even if done")
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N patients per split")
    args = ap.parse_args()

    global DEVICE
    torch.set_num_threads(args.threads)
    dev = args.device
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cuda" and not torch.cuda.is_available():
        sys.exit("--device cuda requested but no CUDA GPU is available")
    DEVICE = torch.device(dev)
    if dev == "cuda":
        torch.backends.cudnn.benchmark = True
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"device={dev}  arch={args.arch}  threads={torch.get_num_threads()}  torch={torch.__version__}")

    root_train = os.path.join(args.data_root, "training")
    root_test = os.path.join(args.data_root, "testing")
    if os.path.abspath(args.pred_root) == os.path.abspath(args.data_root):
        sys.exit("pred-root must differ from data-root (ground truth must never be overwritten)")
    os.makedirs(args.work_dir, exist_ok=True)

    split_file = os.path.join(args.work_dir, "splits.json")
    if args.splits:
        if os.path.exists(split_file) and json.load(open(split_file)) != json.load(open(args.splits)):
            sys.exit(f"{split_file} differs from --splits {args.splits}")
        shutil.copy2(args.splits, split_file)
    if os.path.exists(split_file):
        splits = json.load(open(split_file))
    else:
        splits = make_splits(root_train, args.seed, n_val=args.n_val)
        json.dump(splits, open(split_file, "w"), indent=1)
    for s in splits:   # sanity: no leakage
        assert not set(s["heldout"]) & set(s["train"] + s["val"])
        assert not set(s["val"]) & set(s["train"])
    lim = (lambda xs: xs[:args.limit]) if args.limit else (lambda xs: xs)

    # ---- train
    if args.stage in ("all", "train"):
        for k in [int(f) for f in args.folds.split(",")]:
            s = splits[k]
            if args.limit:
                s = {**s, "train": lim(s["train"]), "val": lim(s["val"])}
            train_fold(args, s, root_train, os.path.join(args.work_dir, f"fold_{k}"))

    # ---- predict
    if args.stage in ("all", "predict"):
        models = {k: load_model(os.path.join(args.work_dir, f"fold_{k}", "best.pt"))
                  for k in range(len(splits))
                  if os.path.exists(os.path.join(args.work_dir, f"fold_{k}", "best.pt"))}
        if len(models) != len(splits):
            sys.exit(f"Need all {len(splits)} fold models to predict; found folds {sorted(models)}")
        # training patients: each by the model that did not see it
        t0 = time.time()
        for s in splits:
            for pid in lim(s["heldout"]):
                predict_patient([models[s["fold"]]], os.path.join(root_train, pid),
                                os.path.join(args.pred_root, "training", pid), pid,
                                not args.no_4d, args.copy_images)
                verify_output(os.path.join(root_train, pid),
                              os.path.join(args.pred_root, "training", pid), pid)
                print(f"[predict] training/{pid} (fold {s['fold']} model)  {time.time() - t0:.0f}s",
                      flush=True)
        # testing patients: ensemble of the 5 fold models
        ens = [models[k] for k in sorted(models)]
        for pid in lim(list_patients(root_test)):
            predict_patient(ens, os.path.join(root_test, pid),
                            os.path.join(args.pred_root, "testing", pid), pid,
                            not args.no_4d, args.copy_images)
            verify_output(os.path.join(root_test, pid),
                          os.path.join(args.pred_root, "testing", pid), pid)
            print(f"[predict] testing/{pid} (5-fold ensemble)  {time.time() - t0:.0f}s", flush=True)

    # ---- evaluate
    if args.stage in ("all", "eval", "predict"):
        rep = os.path.join(args.work_dir, "metrics_summary.md")
        open(rep, "w").close()
        test_pids = [p for p in lim(list_patients(root_test))
                     if os.path.isdir(os.path.join(args.pred_root, "testing", p))]
        if test_pids:
            _, summ = evaluate(root_test, os.path.join(args.pred_root, "testing"), test_pids,
                               os.path.join(args.work_dir, "metrics_testing_per_patient.csv"))
            print_summary(f"Testing patients ({len(test_pids)}) - 5-fold ensemble", summ, rep)
        tr_pids = [p for p in list_patients(root_train)
                   if os.path.isdir(os.path.join(args.pred_root, "training", p))]
        if tr_pids:
            _, summ = evaluate(root_train, os.path.join(args.pred_root, "training"), tr_pids,
                               os.path.join(args.work_dir, "metrics_training_cv_per_patient.csv"))
            print_summary(f"Training patients ({len(tr_pids)}) - out-of-fold (5-fold CV)", summ, rep)
        print(f"Metrics written to {args.work_dir}")


if __name__ == "__main__":
    main()

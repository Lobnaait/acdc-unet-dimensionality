"""Test-time check of the positional-shortcut hypothesis for the 3D U-Net.

The 3D U-Net was trained with stacks of at most 12 slices zero-padded on the apical side, so the first
(most basal) slice of such a stack always occupied the first position of the 12-slice patch. If the
network learned to label the ventricles at that position regardless of the image content, then

  DUP-k   (k copies of the first slice placed before it, native space): the copy at the first position
          should be labelled, whereas the original first slice, now at position k, should be labelled
          less often, although copy and original have the same content;
  ZERO-k  (k zero slices placed before the stack, model space, as the apical padding in training):
          the original first slice should be labelled less often.

BASE is read from the published predictions (bench/pred/unet3d), which this harness reproduces
exactly (checked on patient 101, ED and ES). Test patients only (101-150); each condition uses the
5-fold ensemble and the paper's post-processing; the added slices are removed before computing the
clinical indices. Reads the original images and reference masks, writes only to verification/.

Outputs: verification/shortcut_test.csv (one row per volume and condition) and
         verification/shortcut_test.json (summary).
Run:     python paper_conference/shortcut_test.py [--limit N]
"""
import argparse
import json
import os
import sys
import time

import nibabel as nib
import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import acdc_segment as S  # noqa: E402

OUT = os.path.join(ROOT, "paper_conference", "verification")
TEST = os.path.join(ROOT, "testing")
FOLDS = [os.path.join(ROOT, "bench", "runs", "unet3d", f"fold_{k}", "best.pt") for k in range(5)]
CONDITIONS = [("BASE", 0), ("DUP", 1), ("ZERO", 1)]
PUBLISHED = os.path.join(ROOT, "bench", "pred", "unet3d", "testing")
LAB = {"RV": 1, "MYO": 2, "LV": 3}

_predict_3d = S.predict_3d
ZERO_K = 0


def predict_3d_zero(m, x):
    """S.predict_3d with ZERO_K zero slices (model space) placed before the stack, then removed."""
    if ZERO_K == 0:
        return _predict_3d(m, x)
    pad = x.new_zeros((ZERO_K,) + tuple(x.shape[1:]))
    return _predict_3d(m, torch.cat([pad, x]))[ZERO_K:]


S.predict_3d = predict_3d_zero          # predict_slices looks the name up at call time


def segment(models, vol, spacing, mode, k):
    """Returns (seg of the original slices, seg of the added slices or None)."""
    global ZERO_K
    if mode == "DUP" and k:
        vol = np.concatenate([np.repeat(vol[:, :, :1], k, axis=2), vol], axis=2)
    ZERO_K = k if mode == "ZERO" else 0
    try:
        seg = S.segment_volume(models, vol, spacing)
    finally:
        ZERO_K = 0
    if mode == "DUP" and k:
        return seg[:, :, k:], seg[:, :, :k]
    return seg, None


def dice(a, b):
    s = a.sum() + b.sum()
    return float(2.0 * np.logical_and(a, b).sum() / s) if s else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only the first N test patients (timing)")
    args = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    models = [S.load_model(p) for p in FOLDS]
    assert all(getattr(m, "arch", "") == "3d" for m in models), "expected five 3D U-Net folds"
    pids = S.list_patients(TEST)
    if args.limit:
        pids = pids[:args.limit]
    rows, t0 = [], time.time()
    for i, pid in enumerate(pids):
        pdir = os.path.join(TEST, pid)
        _, fr = S.frame_paths(pdir, pid)
        for phase in ("ED", "ES"):
            img_p, gt_p, _ = fr[phase]
            im = nib.load(img_p)
            vol = np.asanyarray(im.dataobj).astype(np.float32)
            gt = np.asanyarray(nib.load(gt_p).dataobj).astype(np.uint8)
            zooms = im.header.get_zooms()[:3]
            vox_ml = float(np.prod(zooms)) / 1000.0
            for mode, k in CONDITIONS:
                if mode == "BASE":
                    seg = np.asanyarray(nib.load(os.path.join(PUBLISHED, pid, os.path.basename(gt_p))).dataobj)
                    added = None
                else:
                    seg, added = segment(models, vol, zooms[:2], mode, k)
                row = {"patient": pid, "phase": phase, "condition": f"{mode}-{k}" if k else mode,
                       "n_slices": int(vol.shape[2])}
                for name, c in LAB.items():
                    row[f"ref_{name}_first"] = bool((gt[:, :, 0] == c).any())
                    row[f"pred_{name}_first"] = bool((seg[:, :, 0] == c).any())
                    row[f"copy_{name}_first"] = bool((added[:, :, 0] == c).any()) if added is not None else None
                    row[f"vol_ref_{name}"] = float((gt == c).sum() * vox_ml)
                    row[f"vol_pred_{name}"] = float((seg == c).sum() * vox_ml)
                    row[f"dice_{name}"] = dice(seg == c, gt == c)
                rows.append(row)
        el = time.time() - t0
        print(f"{i + 1}/{len(pids)} {pid}  {el / 60:.1f} min elapsed, "
              f"~{el / (i + 1) * (len(pids) - i - 1) / 60:.1f} min left", flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    suffix = f"_limit{args.limit}" if args.limit else ""
    df.to_csv(os.path.join(OUT, f"shortcut_test{suffix}.csv"), index=False)

    summary = {}
    for cond, g in df.groupby("condition", sort=False):
        ed = g[g.phase == "ED"].set_index("patient")
        es = g[g.phase == "ES"].set_index("patient")
        s = {}
        for name in ("LV", "RV"):
            sel = es[~es[f"ref_{name}_first"]]                       # first ES slice not annotated
            s[f"ES_unannotated_first_{name}_n"] = int(len(sel))
            s[f"ES_unannotated_first_{name}_labelled_original"] = float(sel[f"pred_{name}_first"].mean())
            if cond.startswith("DUP"):
                s[f"ES_unannotated_first_{name}_labelled_copy"] = float(sel[f"copy_{name}_first"].astype(bool).mean())
            ef_ref = 100 * (ed[f"vol_ref_{name}"] - es[f"vol_ref_{name}"]) / ed[f"vol_ref_{name}"]
            ef_pred = 100 * (ed[f"vol_pred_{name}"] - es[f"vol_pred_{name}"]) / ed[f"vol_pred_{name}"]
            err = ef_pred - ef_ref
            s[f"{name}_EF_bias"] = float(err.mean())
            s[f"{name}_EF_MAE"] = float(err.abs().mean())
            s[f"{name}_ESV_bias"] = float((es[f"vol_pred_{name}"] - es[f"vol_ref_{name}"]).mean())
        for name in LAB:
            for ph, gg in (("ED", ed), ("ES", es)):
                s[f"{ph}_{name}_dice"] = float(gg[f"dice_{name}"].mean())
        s["ED_LV_first_labelled_original"] = float(ed["pred_LV_first"].mean())
        summary[cond] = s
    with open(os.path.join(OUT, f"shortcut_test{suffix}.json"), "w") as f:
        json.dump({"n_patients": len(pids), "folds": [os.path.relpath(p, ROOT) for p in FOLDS],
                   "conditions": summary, "minutes": (time.time() - t0) / 60}, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

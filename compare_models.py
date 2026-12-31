#!/usr/bin/env python
"""
Benchmark report for the ACDC segmentation models (paper tables).

For every model whose predictions exist it computes, on the SAME patients with the SAME code:
  1. Dice, Hausdorff distance (HD) and HD95 per structure (RV, MYO, LV) at ED and ES
       - patients 101-150 (5-fold ensemble), and
       - patients 001-100 (out-of-fold: each predicted by the fold model that never saw it)
  2. Paired comparison with the 2D baseline: Wilcoxon signed-rank test per structure/phase,
     Holm-corrected within each table, and a bootstrap 95% CI of the mean difference.
  3. Clinical indices derived from the masks vs. the same indices from the ground truth:
     LV/RV EDV, ESV, EF and myocardial mass (ED, 1.05 g/mL): Pearson r, bias,
     95% limits of agreement (Bland-Altman) and mean absolute error.
  4. Model facts: parameters, training steps, voxels per step, training time, best epochs.

Usage:  python compare_models.py            (writes bench/results/)
"""
import csv
import json
import os
import sys

import nibabel as nib
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import acdc_segment as A  # noqa: E402

# name, prediction root, work dir (logs/checkpoints)
MODELS = [
    ("2D U-Net (baseline)", "ACDC_pred", "runs/acdc_unet2d"),
    ("2.5D U-Net", "bench/pred/unet25d", "bench/runs/unet25d"),
    ("3D U-Net (patch)", "bench/pred/unet3d", "bench/runs/unet3d"),
    ("nnU-Net 2D", "bench/pred/nnunet_2d", "bench/runs/nnunet_2d"),
    ("nnU-Net 3D full-res", "bench/pred/nnunet_3d_fullres", "bench/runs/nnunet_3d_fullres"),
]
OUT = os.path.join(HERE, "bench", "results")
SPLITS = {"testing": "Patients 101-150 (5-fold ensemble, n=50)",
          "training": "Patients 001-100 (out-of-fold 5-fold CV, n=100)"}
STRUCTS = ["RV", "MYO", "LV"]
PHASES = ["ED", "ES"]
METRICS = [("dice", "Dice", "{:.3f}", True), ("hd_mm", "HD (mm)", "{:.2f}", False),
           ("hd95_mm", "HD95 (mm)", "{:.2f}", False)]
rng = np.random.default_rng(0)


def available(root, split):
    d = os.path.join(HERE, root, split)
    if not os.path.isdir(d):
        return False
    n = len(A.list_patients(os.path.join(HERE, split)))
    return len([p for p in os.listdir(d) if p.startswith("patient")]) == n


def per_patient(name, root, split):
    """Per-patient metric rows, cached as CSV."""
    os.makedirs(OUT, exist_ok=True)
    safe = "".join(c if c.isalnum() else "_" for c in name)
    cache = os.path.join(OUT, f"per_patient_{safe}_{split}.csv")
    pred = os.path.join(HERE, root, split)
    src = os.path.join(HERE, split)
    if os.path.exists(cache) and os.path.getmtime(cache) > max(
            os.path.getmtime(os.path.join(pred, p)) for p in os.listdir(pred)):
        rows = list(csv.DictReader(open(cache)))
        for r in rows:
            for k, *_ in METRICS:
                r[k] = float(r[k])
        return rows
    rows, _ = A.evaluate(src, pred, A.list_patients(src), cache)
    return rows


def table(rows, phase, struct, key):
    r = sorted((x for x in rows if x["phase"] == phase and x["structure"] == struct),
               key=lambda x: x["patient"])
    return np.array([x[key] for x in r])


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def boot_ci(d, n=5000):
    d = d[~np.isnan(d)]
    idx = rng.integers(0, len(d), (n, len(d)))
    m = d[idx].mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


# ---------------------------------------------------------------- clinical indices
def indices(src_split, pred_split, pid):
    """LV/RV EDV, ESV, EF (mL, %), MYO mass at ED (g) from GT and from prediction."""
    _, fr = A.frame_paths(os.path.join(src_split, pid), pid)
    out = {"gt": {}, "pred": {}}
    for ph in PHASES:
        _, gt_p, name = fr[ph]
        g = nib.load(gt_p)
        vox_ml = float(np.prod(g.header.get_zooms()[:3])) / 1000.0
        for key, path in (("gt", gt_p), ("pred", os.path.join(pred_split, pid, name))):
            m = np.asanyarray(nib.load(path).dataobj)
            out[key][f"LV_{ph}V"] = (m == 3).sum() * vox_ml
            out[key][f"RV_{ph}V"] = (m == 1).sum() * vox_ml
            if ph == "ED":
                out[key]["MYO_mass"] = (m == 2).sum() * vox_ml * 1.05
    for key in out:
        d = out[key]
        d["LV_EF"] = 100 * (d["LV_EDV"] - d["LV_ESV"]) / d["LV_EDV"] if d["LV_EDV"] else np.nan
        d["RV_EF"] = 100 * (d["RV_EDV"] - d["RV_ESV"]) / d["RV_EDV"] if d["RV_EDV"] else np.nan
    return out


CLIN = [("LV_EDV", "LV EDV (mL)"), ("LV_ESV", "LV ESV (mL)"), ("LV_EF", "LV EF (%)"),
        ("RV_EDV", "RV EDV (mL)"), ("RV_ESV", "RV ESV (mL)"), ("RV_EF", "RV EF (%)"),
        ("MYO_mass", "MYO mass (g)")]


NNUNET_RESULTS = os.path.join(os.path.expanduser("~"), "ACDC_bench_nnunet", "nnUNet_results",
                              "Dataset027_ACDC")


def nnunet_facts(cfg):
    """Training time / best epoch / parameters from nnU-Net's own logs and checkpoints."""
    import glob
    import re
    import torch
    d = os.path.join(NNUNET_RESULTS, f"nnUNetTrainer_Bench__nnUNetPlans_bench__{cfg}")
    facts, hours, best = {}, 0.0, []
    for k in range(5):
        logs = sorted(glob.glob(os.path.join(d, f"fold_{k}", "training_log_*.txt")))
        if not logs:
            return facts
        txt = "".join(open(p, encoding="utf-8", errors="ignore").read() for p in logs)
        times = [float(t) for t in re.findall(r"Epoch time: ([\d.]+) s", txt)]
        hours += np.median(times) * len(times) / 3600 if times else np.nan
        ep, b = None, None
        for line in txt.splitlines():
            m = re.search(r"Epoch (\d+)\s*$", line)
            if m:
                ep = int(m.group(1))
            if "New best EMA pseudo Dice" in line:
                b = ep
        best.append(None if b is None else b + 1)   # nnU-Net counts epochs from 0
    facts["train_h"], facts["best_epochs"] = hours, best
    ck = torch.load(os.path.join(d, "fold_0", "checkpoint_best.pth"), map_location="cpu",
                    weights_only=False)
    # nnU-Net's state_dict lists shared weights several times: count every tensor storage once
    facts["params_M"] = sum({v.untyped_storage().data_ptr(): v.numel()
                             for v in ck["network_weights"].values()
                             if v.dtype.is_floating_point}.values()) / 1e6
    return facts


def model_facts(work):
    """Training time = median epoch time x epochs (robust to pauses such as the laptop sleeping)."""
    if os.path.basename(work).startswith("nnunet_"):
        return nnunet_facts(os.path.basename(work)[len("nnunet_"):])
    w = os.path.join(HERE, work)
    facts = {}
    logs = [os.path.join(w, f"fold_{k}", "log.json") for k in range(5)]
    if all(os.path.exists(p) for p in logs):
        L = [json.load(open(p)) for p in logs]
        facts["train_h"] = sum(np.median([r["sec"] for r in lg]) * len(lg) for lg in L) / 3600
        facts["best_epochs"] = [json.load(open(os.path.join(w, f"fold_{k}", "done.json")))["best_epoch"]
                                for k in range(5)]
        ck = __import__("torch").load(os.path.join(w, "fold_0", "best.pt"), map_location="cpu",
                                      weights_only=True)
        facts["params_M"] = sum(v.numel() for k, v in ck["state_dict"].items()
                                if "running" not in k and "num_batches" not in k) / 1e6
    return facts


def main():
    os.makedirs(OUT, exist_ok=True)
    present = []
    for name, root, work in MODELS:
        if all(available(root, s) for s in SPLITS):
            present.append((name, root, work))
        else:
            print(f"skipping {name}: predictions not complete in {root}")
    if not present:
        sys.exit("no model predictions found")
    base = present[0][0]
    rows = {(n, s): per_patient(n, r, s) for n, r, _ in present for s in SPLITS}

    md = ["# ACDC segmentation benchmark", "",
          "All models: same folds (60 train / 20 validation / 20 held-out per fold), same "
          "checkpoint-selection patients, same number of optimiser steps (30 x 50 = 1500 per "
          "fold), no test-time augmentation, same post-processing and the same metric code. "
          "Values are mean +/- SD over patients.", ""]

    # ---- 1. segmentation metrics
    for split, title in SPLITS.items():
        for key, label, fmt, higher in METRICS:
            md += [f"## {label} - {title}", "",
                   "| Model | " + " | ".join(f"{p} {s}" for p in PHASES for s in STRUCTS) + " |",
                   "|---|" + "---|" * 6]
            for n, _, _ in present:
                cells = []
                for p in PHASES:
                    for s in STRUCTS:
                        v = table(rows[(n, split)], p, s, key)
                        cells.append(f"{fmt.format(np.nanmean(v))} +/- {fmt.format(np.nanstd(v))}")
                md.append(f"| {n} | " + " | ".join(cells) + " |")
            md.append("")

    # ---- 2. paired tests vs baseline
    stat_rows = []
    for split, title in SPLITS.items():
        for key, label, fmt, higher in METRICS:
            block = []
            for n, _, _ in present[1:]:
                for p in PHASES:
                    for s in STRUCTS:
                        a = table(rows[(n, split)], p, s, key)
                        b = table(rows[(base, split)], p, s, key)
                        ok = ~(np.isnan(a) | np.isnan(b))
                        d = a[ok] - b[ok]
                        pv = stats.wilcoxon(a[ok], b[ok]).pvalue if np.any(d != 0) else 1.0
                        lo, hi = boot_ci(d)
                        block.append({"split": split, "metric": label, "model": n, "phase": p,
                                      "structure": s, "mean_diff": float(d.mean()), "ci_lo": lo,
                                      "ci_hi": hi, "p": pv})
            if block:
                for r, pa in zip(block, holm([r["p"] for r in block])):
                    r["p_holm"] = pa
                stat_rows += block
    if stat_rows:
        md += [f"## Paired comparison with the {base}", "",
               "Mean per-patient difference (model - baseline) with bootstrap 95% CI; "
               "Wilcoxon signed-rank p-value, Holm-corrected within each split x metric. "
               "For Dice positive is better, for HD negative is better.", "",
               "| Split | Metric | Model | Phase | Structure | Diff [95% CI] | p (Holm) |",
               "|---|---|---|---|---|---|---|"]
        for r in stat_rows:
            f = "{:+.3f}" if r["metric"] == "Dice" else "{:+.2f}"
            md.append(f"| {r['split']} | {r['metric']} | {r['model']} | {r['phase']} | {r['structure']} | "
                      f"{f.format(r['mean_diff'])} [{f.format(r['ci_lo'])}, {f.format(r['ci_hi'])}] | "
                      f"{r['p_holm']:.3g}{' *' if r['p_holm'] < 0.05 else ''} |")
        md.append("")
        with open(os.path.join(OUT, "paired_tests.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(stat_rows[0].keys()))
            w.writeheader()
            w.writerows(stat_rows)

    # ---- 3. clinical indices
    clin_rows = []
    for split, title in SPLITS.items():
        src = os.path.join(HERE, split)
        md += [f"## Clinical indices vs ground truth - {title}", "",
               "r = Pearson correlation; bias = mean(pred - GT); LoA = bias +/- 1.96 SD; "
               "MAE = mean absolute error.", "",
               "| Index | Model | r | Bias | 95% LoA | MAE |", "|---|---|---|---|---|---|"]
        for n, root, _ in present:
            per = {pid: indices(src, os.path.join(HERE, root, split), pid)
                   for pid in A.list_patients(src)}
            for pid, v in per.items():
                clin_rows.append({"split": split, "model": n, "patient": pid,
                                  **{f"gt_{k}": v["gt"][k] for k, _ in CLIN},
                                  **{f"pred_{k}": v["pred"][k] for k, _ in CLIN}})
            for k, label in CLIN:
                g = np.array([per[p]["gt"][k] for p in per])
                q = np.array([per[p]["pred"][k] for p in per])
                ok = ~(np.isnan(g) | np.isnan(q))
                d = q[ok] - g[ok]
                r = stats.pearsonr(g[ok], q[ok])[0]
                md.append(f"| {label} | {n} | {r:.3f} | {d.mean():+.2f} | "
                          f"[{d.mean() - 1.96 * d.std(ddof=1):+.2f}, {d.mean() + 1.96 * d.std(ddof=1):+.2f}] | "
                          f"{np.abs(d).mean():.2f} |")
        md.append("")
    with open(os.path.join(OUT, "clinical_indices_per_patient.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(clin_rows[0].keys()))
        w.writeheader()
        w.writerows(clin_rows)

    # ---- 4. model facts
    md += ["## Training set-up", "",
           "| Model | Parameters (M) | Steps / fold | Voxels / step | Training time, 5 folds (h, CPU; median epoch x epochs) | Best epochs |",
           "|---|---|---|---|---|---|"]
    vox = {"2D U-Net (baseline)": "16 x 224 x 224 = 0.80 M", "2.5D U-Net": "16 x 3 x 224 x 224 (0.80 M labelled)",
           "3D U-Net (patch)": "2 x 12 x 176 x 176 = 0.74 M",
           "nnU-Net 2D": "14 x 256 x 224 = 0.80 M", "nnU-Net 3D full-res": "1 x 20 x 256 x 224 = 1.15 M"}
    for n, _, work in present:
        f = model_facts(work)
        md.append(f"| {n} | {f.get('params_M', float('nan')):.2f} | 1500 | {vox.get(n, 'nnU-Net plan')} | "
                  f"{f.get('train_h', float('nan')):.1f} | {f.get('best_epochs', '-')} |")
    md.append("")
    path = os.path.join(OUT, "benchmark_report.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))
    print("\n".join(md))
    print(f"\nwritten: {path}")


if __name__ == "__main__":
    main()

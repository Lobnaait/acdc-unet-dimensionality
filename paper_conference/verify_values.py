#!/usr/bin/env python
"""
Independent re-computation of every number used in the conference paper.

Everything is recomputed from the NIfTI files (reference masks and the predictions of the
four models) with code written separately from acdc_segment.py / compare_models.py, and then
compared with the values those scripts wrote (bench/results). Surface distances use a k-d tree
on surface-voxel coordinates in mm instead of a distance transform, so the Hausdorff check is
an independent implementation of the same definition.

Run from the SEGMENTATION folder with the nnU-Net environment (numpy, scipy, nibabel, pandas,
torch):
    python paper_conference/verify_values.py
Writes paper_conference/verification/{values.json, per_volume.csv, verification_report.md}.
"""
import glob
import json
import os
import sys

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "paper_conference", "verification")
sys.path.insert(0, ROOT)
import acdc_segment as A  # noqa: E402  (only for the output-contract check and post-processing)

MODELS = ["2D", "2.5D", "nnU-Net", "3D"]
PRED = {"2D": "ACDC_pred", "2.5D": "bench/pred/unet25d", "nnU-Net": "bench/pred/nnunet_2d",
        "3D": "bench/pred/unet3d"}
CSV_STEM = {"2D": "2D_U_Net__baseline_", "2.5D": "2_5D_U_Net", "nnU-Net": "nnU_Net_2D",
            "3D": "3D_U_Net__patch_"}
PIPE_NAME = {"2D": "2D U-Net (baseline)", "2.5D": "2.5D U-Net", "nnU-Net": "nnU-Net 2D",
             "3D": "3D U-Net (patch)"}
WORK = {"2D": "runs/acdc_unet2d", "2.5D": "bench/runs/unet25d", "3D": "bench/runs/unet3d"}
LAB = {"RV": 1, "MYO": 2, "LV": 3}
PHASES = ["ED", "ES"]
SPLITS = ["testing", "training"]
GROUPS = ["NOR", "DCM", "HCM", "MINF", "RV"]
rng = np.random.default_rng(20261231)


def info(pdir):
    d = {}
    for line in open(os.path.join(pdir, "Info.cfg")):
        if ":" in line:
            k, v = line.split(":", 1)
            d[k.strip()] = v.strip()
    return d


def surface(m):
    """Voxels of m with at least one 6-neighbour outside m (outside the array counts as outside)."""
    p = np.pad(m, 1)
    inner = p.copy()
    for ax in range(3):
        for sh in (1, -1):
            inner &= np.roll(p, sh, axis=ax)
    return m & ~inner[1:-1, 1:-1, 1:-1]


def hd_hd95(a, b, sp):
    if not a.any() and not b.any():
        return 0.0, 0.0
    if not a.any() or not b.any():
        return np.nan, np.nan
    pa = np.argwhere(surface(a)) * sp
    pb = np.argwhere(surface(b)) * sp
    d = np.concatenate([cKDTree(pb).query(pa)[0], cKDTree(pa).query(pb)[0]])
    return float(d.max()), float(np.percentile(d, 95))


def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * (a & b).sum() / s


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj, run = np.empty_like(p), 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def boot(d, n=5000):
    d = d[~np.isnan(d)]
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def thirds(z0, z1):
    """Split the slice range z0..z1 (inclusive) into three nearly equal parts."""
    return [list(map(int, x)) for x in np.array_split(np.arange(z0, z1 + 1), 3)]


def main():
    os.makedirs(OUT, exist_ok=True)
    V = {}            # values for the paper
    checks = []       # (check, result)

    # ------------------------------------------------------------------ dataset facts
    pat = []
    for split in SPLITS:
        for pdir in sorted(glob.glob(os.path.join(ROOT, split, "patient*"))):
            pid = os.path.basename(pdir)
            inf = info(pdir)
            ed = nib.load(os.path.join(pdir, f"{pid}_frame{int(inf['ED']):02d}.nii.gz"))
            c4 = nib.load(os.path.join(pdir, f"{pid}_4d.nii.gz"))
            z = ed.header.get_zooms()
            pat.append({"split": split, "patient": pid, "group": inf["Group"], "X": ed.shape[0],
                        "Y": ed.shape[1], "Z": ed.shape[2], "frames": c4.shape[3], "nbframe": int(inf["NbFrame"]),
                        "sx": float(z[0]), "sy": float(z[1]), "sz": float(z[2])})
    P = pd.DataFrame(pat)
    grp = P.set_index("patient")["group"].to_dict()
    V["dataset"] = {
        "n_patients": {s: int((P.split == s).sum()) for s in SPLITS},
        "groups": {s: P[P.split == s].group.value_counts().to_dict() for s in SPLITS},
        "inplane_spacing_mm": [float(min(P.sx.min(), P.sy.min())), float(max(P.sx.max(), P.sy.max()))],
        "slice_spacing_mm": [float(P.sz.min()), float(P.sz.max())],
        "slice_spacing_values": sorted(set(np.round(P.sz, 2).tolist())),
        "slices": [int(P.Z.min()), int(P.Z.max())], "slices_median": float(P.Z.median()),
        "frames": [int(P.frames.min()), int(P.frames.max())],
        "matrix_X": [int(P.X.min()), int(P.X.max())], "matrix_Y": [int(P.Y.min()), int(P.Y.max())],
        "inplane_median": float(np.median(np.r_[P.sx, P.sy])), "slice_spacing_median": float(P.sz.median()),
    }
    checks.append(("NbFrame in Info.cfg equals 4D frame count", bool((P.frames == P.nbframe).all())))

    # ------------------------------------------------------------------ splits
    sp = json.load(open(os.path.join(ROOT, "runs/acdc_unet2d/splits.json")))
    held = sorted(p for s in sp for p in s["heldout"])
    checks.append(("held-out sets partition patients 001-100",
                   held == sorted(P[P.split == "training"].patient)))
    V["splits"] = []
    for s in sp:
        V["splits"].append({k: {"n": len(s[k]), "groups": pd.Series([grp[p] for p in s[k]]).value_counts().to_dict()}
                            for k in ("train", "val", "heldout")})
        checks.append((f"fold {s['fold']}: no overlap train/val/held-out",
                       not (set(s["train"]) & set(s["val"]) or set(s["heldout"]) & set(s["train"] + s["val"]))))
    for m, w in list(WORK.items()) + [("nnU-Net", "bench/runs/nnunet_2d")]:
        checks.append((f"{m}: same splits.json as the 2D baseline",
                       json.load(open(os.path.join(ROOT, w, "splits.json"))) == sp))

    # ------------------------------------------------------------------ per-volume recomputation
    rows, slab = [], []
    contract_ok, pp_changed = {m: 0 for m in MODELS}, {m: 0 for m in MODELS}
    for split in SPLITS:
        for pid in sorted(P[P.split == split].patient):
            pdir = os.path.join(ROOT, split, pid)
            inf = info(pdir)
            for m in MODELS:
                try:
                    A.verify_output(pdir, os.path.join(ROOT, PRED[m], split, pid), pid)
                    contract_ok[m] += 1
                except AssertionError as e:
                    print("contract failure", m, pid, e)
            for ph in PHASES:
                fr = int(inf[ph])
                g = nib.load(os.path.join(pdir, f"{pid}_frame{fr:02d}_gt.nii.gz"))
                gt = np.asanyarray(g.dataobj).astype(np.uint8)
                spc = np.array(g.header.get_zooms()[:3], float)
                vox_ml = float(np.prod(spc)) / 1000.0
                for m in MODELS:
                    pr = np.asanyarray(nib.load(os.path.join(ROOT, PRED[m], split, pid,
                                                             f"{pid}_frame{fr:02d}_gt.nii.gz")).dataobj).astype(np.uint8)
                    if not np.array_equal(A.postprocess(pr), pr):
                        pp_changed[m] += 1
                    for s, c in LAB.items():
                        a, b = pr == c, gt == c
                        hd, hd95 = hd_hd95(a, b, spc)
                        za, zb = a.any((0, 1)), b.any((0, 1))
                        gz = np.flatnonzero(zb)
                        r = {"split": split, "patient": pid, "group": grp[pid], "model": m, "phase": ph,
                             "structure": s, "dice": dice(a, b), "hd": hd, "hd95": hd95,
                             "vol_pred": a.sum() * vox_ml, "vol_gt": b.sum() * vox_ml,
                             "n_gt_slices": int(zb.sum()), "n_pred_slices": int(za.sum()),
                             "extra": int((za & ~zb).sum()), "missed": int((zb & ~za).sum())}
                        if len(gz):
                            lo, hi = gz.min(), gz.max()
                            zz = np.arange(len(za))
                            r["extra_low"] = int((za & (zz < lo)).sum())     # beyond the first annotated slice
                            r["extra_high"] = int((za & (zz > hi)).sum())    # beyond the last annotated slice
                            r["extra_inside"] = r["extra"] - r["extra_low"] - r["extra_high"]
                            r["vol_pred_in_gt_slices"] = a[:, :, zb].sum() * vox_ml
                            # regional Dice: thirds of the annotated extent, out-of-extent slices
                            # attached to the nearest end region
                            parts = thirds(lo, hi)
                            parts[0] = list(range(0, lo)) + parts[0]
                            parts[2] = parts[2] + list(range(hi + 1, len(za)))
                            for name, zs in zip(("low", "mid", "high"), parts):
                                if not zs:
                                    r[f"dice_{name}"] = np.nan
                                    continue
                                aa, bb = a[:, :, zs], b[:, :, zs]
                                r[f"dice_{name}"] = dice(aa, bb) if bb.any() else np.nan
                        rows.append(r)
                # orientation evidence from the reference only (once per volume)
                lvz = np.flatnonzero(np.isin(gt, (2, 3)).any((0, 1)))
                rvz = np.flatnonzero((gt == 1).any((0, 1)))
                if len(lvz) and len(rvz):
                    area = np.isin(gt, (1, 2, 3)).sum((0, 1))
                    slab.append({"split": split, "patient": pid, "phase": ph,
                                 "lv_beyond_rv_high": int(lvz.max() > rvz.max()),
                                 "lv_beyond_rv_low": int(lvz.min() < rvz.min()),
                                 "area_first_gt_last": int(area[lvz.min()] > area[lvz.max()])})
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(OUT, "per_volume.csv"), index=False)
    O = pd.DataFrame(slab)
    V["orientation"] = {"volumes": len(O), "LV extends past RV at high z": int(O.lv_beyond_rv_high.sum()),
                        "LV extends past RV at low z": int(O.lv_beyond_rv_low.sum()),
                        "heart cross-section larger at first than at last annotated slice": int(O.area_first_gt_last.sum())}
    for m in MODELS:
        checks.append((f"{m}: output contract (shape, affine, spacing, uint8, labels, Info.cfg) for 150 patients",
                       contract_ok[m] == 150))
        checks.append((f"{m}: predictions unchanged by the common post-processing (300 volumes)",
                       pp_changed[m] == 0))

    # ------------------------------------------------------------------ compare with pipeline CSVs
    for m in MODELS:
        for split in SPLITS:
            c = pd.read_csv(os.path.join(ROOT, "bench/results", f"per_patient_{CSV_STEM[m]}_{split}.csv"))
            mine = R[(R.model == m) & (R.split == split)].set_index(["patient", "phase", "structure"])
            c = c.set_index(["patient", "phase", "structure"]).loc[mine.index]
            dd = np.abs(c.dice.values - mine.dice.values).max()
            dh = np.nanmax(np.abs(c.hd_mm.values - mine.hd.values))
            d9 = np.nanmax(np.abs(c.hd95_mm.values - mine.hd95.values))
            nan_same = bool((np.isnan(c.hd_mm.values) == np.isnan(mine.hd.values)).all())
            checks.append((f"{m} {split}: pipeline vs independent max |diff| Dice {dd:.2e}, HD {dh:.2e} mm, "
                           f"HD95 {d9:.2e} mm, same undefined cases {nan_same}",
                           bool(dd < 1e-9 and dh < 1e-6 and d9 < 1e-6 and nan_same)))

    # ------------------------------------------------------------------ segmentation summaries
    V["seg"] = {}
    for split in SPLITS:
        for m in MODELS:
            X = R[(R.model == m) & (R.split == split)]
            e = {}
            for ph in PHASES:
                for s in LAB:
                    x = X[(X.phase == ph) & (X.structure == s)]
                    e[f"{ph}_{s}"] = {"dice_mean": x.dice.mean(), "dice_sd": x.dice.std(ddof=0),
                                      "hd_mean": np.nanmean(x.hd), "hd_sd": np.nanstd(x.hd),
                                      "hd95_mean": np.nanmean(x.hd95), "hd95_sd": np.nanstd(x.hd95),
                                      "hd95_median": float(np.nanmedian(x.hd95)),
                                      "n_undefined": int(x.hd.isna().sum()), "n_dice0": int((x.dice == 0).sum())}
            e["avg"] = {k: float(np.mean([e[f"{ph}_{s}"][k] for ph in PHASES for s in LAB]))
                        for k in ("dice_mean", "hd_mean", "hd95_mean")}
            V["seg"][f"{split}|{m}"] = e
        # best model per patient (mean Dice over the six structure-phase pairs)
        pm = R[R.split == split].groupby(["patient", "model"]).dice.mean().unstack()[MODELS]
        V["seg"][f"{split}|best_counts"] = pm.idxmax(axis=1).value_counts().reindex(MODELS, fill_value=0).to_dict()
        V["seg"][f"{split}|undefined_cases"] = R[(R.split == split) & R.hd.isna()][
            ["model", "patient", "phase", "structure", "vol_pred", "vol_gt"]].to_dict("records")

    # ------------------------------------------------------------------ paired tests vs 2D
    pipe = pd.read_csv(os.path.join(ROOT, "bench/results/paired_tests.csv"))
    V["paired"] = []
    for split in SPLITS:
        for key, label in (("dice", "Dice"), ("hd", "HD (mm)"), ("hd95", "HD95 (mm)")):
            block = []
            for m in MODELS[1:]:
                for ph in PHASES:
                    for s in LAB:
                        def col(mm):
                            return R[(R.split == split) & (R.model == mm) & (R.phase == ph) & (R.structure == s)] \
                                .sort_values("patient")[key].values
                        a, b = col(m), col("2D")
                        ok = ~(np.isnan(a) | np.isnan(b))
                        d = a[ok] - b[ok]
                        p = stats.wilcoxon(a[ok], b[ok]).pvalue if np.any(d != 0) else 1.0
                        lo, hi = boot(d)
                        block.append({"split": split, "metric": label, "model": m, "phase": ph, "structure": s,
                                      "n": int(ok.sum()), "diff": float(d.mean()), "lo": lo, "hi": hi, "p": float(p)})
            for r, pa in zip(block, holm([r["p"] for r in block])):
                r["p_holm"] = float(pa)
                q = pipe[(pipe.split == split) & (pipe.metric == label) & (pipe.model == PIPE_NAME[r["model"]])
                         & (pipe.phase == r["phase"]) & (pipe.structure == r["structure"])].iloc[0]
                r["pipe_p_holm"] = float(q.p_holm)
                r["pipe_lo"], r["pipe_hi"] = float(q.ci_lo), float(q.ci_hi)
                r["diff_match"] = bool(abs(q.mean_diff - r["diff"]) < 1e-9)
                r["p_match"] = bool(abs(q.p_holm - r["p_holm"]) <= 1e-9 * max(1.0, q.p_holm))
                r["sig_match"] = bool((q.p_holm < 0.05) == (r["p_holm"] < 0.05))
            V["paired"] += block
    Pd = pd.DataFrame(V["paired"])
    checks.append(("paired tests: mean differences identical to pipeline", bool(Pd.diff_match.all())))
    checks.append(("paired tests: Holm p-values identical to pipeline", bool(Pd.p_match.all())))
    checks.append(("paired tests: same significant/non-significant decisions", bool(Pd.sig_match.all())))
    w = max(np.abs(Pd.lo - Pd.pipe_lo).max(), np.abs(Pd.hi - Pd.pipe_hi).max())
    rel = (np.maximum(np.abs(Pd.lo - Pd.pipe_lo), np.abs(Pd.hi - Pd.pipe_hi)) / (Pd.pipe_hi - Pd.pipe_lo)).max()
    checks.append((f"bootstrap CIs (new seed) vs pipeline: max |diff| {w:.3g}, max {100 * rel:.1f}% of CI width",
                   bool(rel < 0.15)))

    # ------------------------------------------------------------------ clinical indices
    def clin(X):
        out = {}
        for pid, x in X.groupby("patient"):
            v = {}
            for k in ("pred", "gt"):
                g = lambda ph, s: float(x[(x.phase == ph) & (x.structure == s)][f"vol_{k}"].iloc[0])  # noqa: E731
                d = {"LV_EDV": g("ED", "LV"), "LV_ESV": g("ES", "LV"), "RV_EDV": g("ED", "RV"),
                     "RV_ESV": g("ES", "RV"), "MYO_mass": 1.05 * g("ED", "MYO")}
                d["LV_EF"] = 100 * (d["LV_EDV"] - d["LV_ESV"]) / d["LV_EDV"] if d["LV_EDV"] else np.nan
                d["RV_EF"] = 100 * (d["RV_EDV"] - d["RV_ESV"]) / d["RV_EDV"] if d["RV_EDV"] else np.nan
                v[k] = d
            # oracle: prediction restricted to the annotated slices of each structure
            g2 = lambda ph, s: float(x[(x.phase == ph) & (x.structure == s)]["vol_pred_in_gt_slices"].iloc[0])  # noqa: E731
            o = {"LV_EDV": g2("ED", "LV"), "LV_ESV": g2("ES", "LV"), "RV_EDV": g2("ED", "RV"), "RV_ESV": g2("ES", "RV")}
            o["LV_EF"] = 100 * (o["LV_EDV"] - o["LV_ESV"]) / o["LV_EDV"] if o["LV_EDV"] else np.nan
            o["RV_EF"] = 100 * (o["RV_EDV"] - o["RV_ESV"]) / o["RV_EDV"] if o["RV_EDV"] else np.nan
            v["restricted"] = o
            out[pid] = v
        return out

    pipe_c = pd.read_csv(os.path.join(ROOT, "bench/results/clinical_indices_per_patient.csv"))
    V["clinical"], V["clinical_restricted"], V["clinical_per_patient"] = {}, {}, []
    maxdiff = 0.0
    for split in SPLITS:
        for m in MODELS:
            C = clin(R[(R.split == split) & (R.model == m)])
            for pid, v in C.items():
                q = pipe_c[(pipe_c.split == split) & (pipe_c.model == PIPE_NAME[m]) & (pipe_c.patient == pid)].iloc[0]
                for k in v["gt"]:
                    maxdiff = max(maxdiff, abs(q[f"gt_{k}"] - v["gt"][k]), abs(q[f"pred_{k}"] - v["pred"][k]))
                V["clinical_per_patient"].append({"split": split, "model": m, "patient": pid, "group": grp[pid],
                                                  **{f"gt_{k}": v["gt"][k] for k in v["gt"]},
                                                  **{f"pred_{k}": v["pred"][k] for k in v["pred"]},
                                                  **{f"res_{k}": v["restricted"][k] for k in v["restricted"]}})
            for k in ("LV_EDV", "LV_ESV", "LV_EF", "RV_EDV", "RV_ESV", "RV_EF", "MYO_mass"):
                g = np.array([C[p]["gt"][k] for p in C])
                q = np.array([C[p]["pred"][k] for p in C])
                d = q - g
                e = {"r": float(stats.pearsonr(g, q)[0]), "bias": float(d.mean()), "sd": float(d.std(ddof=1)),
                     "loa": [float(d.mean() - 1.96 * d.std(ddof=1)), float(d.mean() + 1.96 * d.std(ddof=1))],
                     "mae": float(np.abs(d).mean())}
                if k.endswith("EF"):
                    e["n_abs_gt10"] = int((np.abs(d) > 10).sum())
                    e["n_abs_gt5"] = int((np.abs(d) > 5).sum())
                V["clinical"][f"{split}|{m}|{k}"] = e
                if k in ("LV_ESV", "LV_EF", "RV_ESV", "RV_EF", "LV_EDV", "RV_EDV"):
                    q2 = np.array([C[p]["restricted"][k] for p in C])
                    d2 = q2 - g
                    V["clinical_restricted"][f"{split}|{m}|{k}"] = {"bias": float(np.nanmean(d2)),
                                                                     "mae": float(np.nanmean(np.abs(d2)))}
    # the pipeline multiplies float32 voxel sizes, so agreement is to float32 precision (~1e-7 relative)
    checks.append((f"clinical indices: max |pipeline - independent| = {maxdiff:.2e} (float32 rounding)",
                   bool(maxdiff < 1e-3)))
    pd.DataFrame(V["clinical_per_patient"]).to_csv(os.path.join(OUT, "clinical_per_patient.csv"), index=False)

    # ------------------------------------------------------------------ groups, slice extent, regions
    V["groups"] = {}
    for split in SPLITS:
        for m in MODELS:
            for gname in GROUPS:
                X = R[(R.split == split) & (R.model == m) & (R.group == gname)]
                V["groups"][f"{split}|{m}|{gname}"] = {
                    **{f"dice_{s}": float(X[X.structure == s].dice.mean()) for s in LAB},
                    "hd95": float(np.nanmean(X.hd95))}
    V["extent"] = {}
    for split in SPLITS:
        for m in MODELS:
            for ph in PHASES:
                for s in LAB:
                    X = R[(R.split == split) & (R.model == m) & (R.phase == ph) & (R.structure == s)]
                    V["extent"][f"{split}|{m}|{ph}|{s}"] = {
                        "extra": float(X.extra.mean()), "missed": float(X.missed.mean()),
                        "extra_low": float(X.extra_low.mean()), "extra_high": float(X.extra_high.mean()),
                        "extra_inside": float(X.extra_inside.mean()),
                        "frac_vol_with_extra": float((X.extra > 0).mean()),
                        "vol_ratio_median": float(np.median(X.vol_pred / X.vol_gt)),
                        "vol_bias_ml": float((X.vol_pred - X.vol_gt).mean()),
                        "vol_extra_slices_ml": float((X.vol_pred - X.vol_pred_in_gt_slices).mean()),
                        "dice_low": float(np.nanmean(X.dice_low)), "dice_mid": float(np.nanmean(X.dice_mid)),
                        "dice_high": float(np.nanmean(X.dice_high))}
    # paired regional comparison vs 2D (Wilcoxon, Holm over models x phases x structures x regions)
    reg = []
    for split in SPLITS:
        for m in MODELS[1:]:
            for ph in PHASES:
                for s in LAB:
                    for rg in ("low", "mid", "high"):
                        def col(mm):
                            return R[(R.split == split) & (R.model == mm) & (R.phase == ph) & (R.structure == s)] \
                                .sort_values("patient")[f"dice_{rg}"].values
                        a, b = col(m), col("2D")
                        ok = ~(np.isnan(a) | np.isnan(b))
                        d = a[ok] - b[ok]
                        p = stats.wilcoxon(a[ok], b[ok]).pvalue if np.any(d != 0) else 1.0
                        reg.append({"split": split, "model": m, "phase": ph, "structure": s, "region": rg,
                                    "n": int(ok.sum()), "diff": float(d.mean()), "p": float(p)})
    Rg = pd.DataFrame(reg)
    Rg["p_holm"] = np.nan
    for split in SPLITS:
        idx = Rg.split == split
        Rg.loc[idx, "p_holm"] = holm(Rg[idx].p.values)
    V["regional_paired"] = Rg.to_dict("records")

    # ------------------------------------------------------------------ training facts
    import torch
    V["training"] = {}
    for m, w in WORK.items():
        L = [json.load(open(os.path.join(ROOT, w, f"fold_{k}", "log.json"))) for k in range(5)]
        D = [json.load(open(os.path.join(ROOT, w, f"fold_{k}", "done.json"))) for k in range(5)]
        best_from_log = [int(lg[int(np.argmax([r["val_dice"] for r in lg]))]["epoch"]) for lg in L]
        net = A.build_model({"2D": "2d", "2.5D": "2.5d", "3D": "3d"}[m], 16)
        V["training"][m] = {"epochs": [len(lg) for lg in L], "best_epoch": [d["best_epoch"] for d in D],
                            "best_val_dice": [round(d["best_val_dice"], 4) for d in D],
                            "median_epoch_s": [float(np.median([r["sec"] for r in lg])) for lg in L],
                            "train_h": float(sum(np.median([r["sec"] for r in lg]) * len(lg) for lg in L) / 3600),
                            "params_M": sum(p.numel() for p in net.parameters()) / 1e6,
                            "last_val_dice": [round(lg[-1]["val_dice"], 4) for lg in L]}
        checks.append((f"{m}: 30 epochs in every fold", all(len(lg) == 30 for lg in L)))
        checks.append((f"{m}: best epoch in done.json = argmax of logged validation Dice",
                       best_from_log == [d["best_epoch"] for d in D]))
        ck = torch.load(os.path.join(ROOT, w, "fold_0", "best.pt"), map_location="cpu", weights_only=True)
        checks.append((f"{m}: checkpoint base channels 16 and architecture tag",
                       ck["base_ch"] == 16 and ck.get("arch", "2d") == {"2D": "2d", "2.5D": "2.5d", "3D": "3d"}[m]))
    nn_dir = os.path.join(os.path.expanduser("~"), "ACDC_bench_nnunet", "nnUNet_results", "Dataset027_ACDC",
                          "nnUNetTrainer_Bench__nnUNetPlans_bench__2d")
    eps, best, med, emas = [], [], [], []
    for k in range(5):
        ck = torch.load(os.path.join(nn_dir, f"fold_{k}", "checkpoint_final.pth"), map_location="cpu",
                        weights_only=False)
        lg = ck["logging"]
        ema = np.array(lg["ema_fg_dice"])
        dur = np.array(lg["epoch_end_timestamps"]) - np.array(lg["epoch_start_timestamps"])
        eps.append(int(ck["current_epoch"]))
        best.append(int(np.argmax(ema)) + 1)
        med.append(float(np.median(dur)))
        emas.append(bool(np.all(np.diff(ema[-5:]) > 0)))
        dbg = json.load(open(os.path.join(nn_dir, f"fold_{k}", "debug.json")))
        checks.append((f"nnU-Net fold {k}: 30 epochs x 50 iterations, batch 14, val iterations 20",
                       int(dbg["num_epochs"]) == 30 and int(dbg["num_iterations_per_epoch"]) == 50
                       and int(dbg["batch_size"]) == 14 and int(dbg["num_val_iterations_per_epoch"]) == 20))
    from dynamic_network_architectures.architectures.unet import PlainConvUNet
    pl = json.load(open(os.path.join(os.path.expanduser("~"), "ACDC_bench_nnunet", "nnUNet_preprocessed",
                                     "Dataset027_ACDC", "nnUNetPlans_bench.json")))
    cf = pl["configurations"]["2d"]
    kw = dict(cf["architecture"]["arch_kwargs"])
    kw.update(conv_op=torch.nn.Conv2d, norm_op=torch.nn.InstanceNorm2d, nonlin=torch.nn.LeakyReLU, dropout_op=None)
    net = PlainConvUNet(input_channels=1, num_classes=4, deep_supervision=True, **kw)
    V["training"]["nnU-Net"] = {"epochs": eps, "best_epoch": best, "median_epoch_s": med,
                                "train_h": float(sum(m_ * 30 for m_ in med) / 3600),
                                "params_M": sum(p.numel() for p in net.parameters()) / 1e6,
                                "ema_rising_last5": emas, "batch": cf["batch_size"], "patch": cf["patch_size"],
                                "spacing": cf["spacing"], "stages": kw["n_stages"],
                                "features": kw["features_per_stage"],
                                "default_batch": json.load(open(os.path.join(os.path.dirname(
                                    os.path.dirname(os.path.dirname(nn_dir))), "nnUNet_preprocessed",
                                    "Dataset027_ACDC", "nnUNetPlans.json")))["configurations"]["2d"]["batch_size"]}
    # labelled pixels per optimiser step
    V["pixels_per_step"] = {"2D": 16 * 224 * 224, "2.5D": 16 * 224 * 224, "nnU-Net": 14 * 256 * 224,
                            "3D": 2 * 12 * 176 * 176}
    # training slices per fold (2D / 2.5D) and volumes (3D)
    nsl = []
    zmap = P.set_index("patient").Z.to_dict()
    for s in sp:
        nsl.append(int(sum(2 * zmap[p] for p in s["train"])))
    V["training_slices_per_fold"] = nsl

    # ------------------------------------------------------------------ write
    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating, float)):
            return None if np.isnan(o) else float(o)
        if isinstance(o, np.bool_):
            return bool(o)
        return o
    json.dump(clean(V), open(os.path.join(OUT, "values.json"), "w"), indent=1)
    lines = ["# Verification of the paper's numbers", "",
             "Every value is recomputed from the NIfTI masks with independent code and compared with the",
             "pipeline outputs (acdc_segment.py / compare_models.py).", "", "| Check | Result |", "|---|---|"]
    for c, ok in checks:
        lines.append(f"| {c} | {'PASS' if ok else 'FAIL'} |")
    open(os.path.join(OUT, "verification_report.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("FAILED:", [c for c, ok in checks if not ok])


if __name__ == "__main__":
    main()

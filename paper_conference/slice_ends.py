#!/usr/bin/env python
"""
Slice-level analysis at the two ends of the ventricles (paper, Section III-C).

For every volume (ED and ES) and structure, the reference extent is the range of slices that
contain the structure in the reference mask. Low slice index = base (verify_values.py checks the
orientation). For each model this script counts the image slices outside the extent in which
the model labels the structure, at the basal and at the apical end, and, at ES, how many of
those basal slices contain the structure in the ED reference of the same patient.

Run from the SEGMENTATION folder:
    python paper_conference/slice_ends.py
Writes paper_conference/verification/slice_ends.csv and slice_ends_summary.json.
"""
import glob
import json
import os

import nibabel as nib
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "paper_conference", "verification")
MODELS = ["2D", "2.5D", "nnU-Net", "3D"]
PRED = {"2D": "ACDC_pred", "2.5D": "bench/pred/unet25d", "nnU-Net": "bench/pred/nnunet_2d",
        "3D": "bench/pred/unet3d"}
LAB = {"LV": 3, "RV": 1, "MYO": 2}


def info(pdir):
    return dict(line.strip().split(": ", 1) for line in open(os.path.join(pdir, "Info.cfg")) if ": " in line)


def load(path):
    return np.asanyarray(nib.load(path).dataobj)


rows = []
for split in ["testing", "training"]:
    for pdir in sorted(glob.glob(os.path.join(ROOT, split, "patient*"))):
        pid = os.path.basename(pdir)
        inf = info(pdir)
        fr = {ph: int(inf[ph]) for ph in ("ED", "ES")}
        gt = {ph: load(os.path.join(pdir, f"{pid}_frame{fr[ph]:02d}_gt.nii.gz")) for ph in fr}
        for ph in ("ED", "ES"):
            preds = {m: load(os.path.join(ROOT, PRED[m], split, pid, f"{pid}_frame{fr[ph]:02d}_gt.nii.gz"))
                     for m in MODELS}
            for s, c in LAB.items():
                zg = (gt[ph] == c).any((0, 1))
                zed = (gt["ED"] == c).any((0, 1))
                idx = np.flatnonzero(zg)
                first, last = int(idx.min()), int(idx.max())
                z = np.arange(len(zg))
                r = {"split": split, "patient": pid, "group": inf["Group"], "phase": ph, "s": s, "Z": len(zg),
                     "first": first, "last": last, "n_above": first, "n_below": len(zg) - 1 - last,
                     "first_ED": int(np.flatnonzero(zed).min()), "last_ED": int(np.flatnonzero(zed).max())}
                for m, p in preds.items():
                    zp = (p == c).any((0, 1))
                    base = zp & (z < first)
                    r[f"{m}_above"] = int(base.sum())
                    r[f"{m}_below"] = int((zp & (z > last)).sum())
                    r[f"{m}_above_in_ED"] = int((base & zed).sum())
                    r[f"{m}_first"] = int(np.flatnonzero(zp).min()) if zp.any() else -1
                    r[f"{m}_last"] = int(np.flatnonzero(zp).max()) if zp.any() else -1
                rows.append(r)
D = pd.DataFrame(rows)
D.to_csv(os.path.join(OUT, "slice_ends.csv"), index=False)

S = {}
for split in ["testing", "training"]:
    for ph in ("ED", "ES"):
        for s in LAB:
            X = D[(D.split == split) & (D.phase == ph) & (D.s == s)]
            na, nb = int(X.n_above.sum()), int(X.n_below.sum())
            e = {"n_volumes": len(X), "unannotated_basal_mean": float(X.n_above.mean()),
                 "volumes_with_unannotated_basal": int((X.n_above > 0).sum()),
                 "unannotated_apical_mean": float(X.n_below.mean()),
                 "volumes_with_unannotated_apical": int((X.n_below > 0).sum())}
            for m in MODELS:
                e[m] = {"pct_basal_labelled": 100 * X[f"{m}_above"].sum() / na if na else None,
                        "pct_apical_labelled": 100 * X[f"{m}_below"].sum() / nb if nb else None,
                        "extra_basal_mean": float(X[f"{m}_above"].mean()),
                        "extra_apical_mean": float(X[f"{m}_below"].mean()),
                        "extra_basal_in_ED_extent_mean": float(X[f"{m}_above_in_ED"].mean()),
                        "pct_extra_basal_in_ED_extent": (100 * X[f"{m}_above_in_ED"].sum() / X[f"{m}_above"].sum()
                                                         if X[f"{m}_above"].sum() else None)}
            # does the labelled structure start at the first slice of the stack / end at the last one?
            e["reference_starts_at_slice1"] = int((X["first"] == 0).sum())
            e["reference_ends_at_last_slice"] = int((X["last"] == X.Z - 1).sum())
            for m in MODELS:
                e[m]["starts_at_slice1"] = int((X[f"{m}_first"] == 0).sum())
                e[m]["ends_at_last_slice"] = int((X[f"{m}_last"] == X.Z - 1).sum())
            S[f"{split}|{ph}|{s}"] = e
# shift of the annotated extent between ED and ES (all 150 patients), overall and per group
E = D[D.phase == "ES"]
for s in LAB:
    X = E[E.s == s]
    sh = X["first"] - X.first_ED
    S[f"shift|{s}"] = {"first_ES_minus_ED_mean": float(sh.mean()),
                       "n_first_later_at_ES": int((sh > 0).sum()),
                       "pct_first_later_at_ES": float(100 * (sh > 0).mean()),
                       "n_first_earlier_at_ES": int((sh < 0).sum()),
                       "last_ES_minus_ED_mean": float((X["last"] - X.last_ED).mean()),
                       "n": len(X),
                       "n_first_later_by_group": {g: int((x["first"] - x.first_ED > 0).sum())
                                                  for g, x in X.groupby("group")},
                       "n_by_group": {g: len(x) for g, x in X.groupby("group")}}
json.dump(S, open(os.path.join(OUT, "slice_ends_summary.json"), "w"), indent=1)

for k, v in S.items():
    if k.startswith("shift"):
        print(k, {a: (round(b, 2) if isinstance(b, float) else b) for a, b in v.items()})
for split in ["testing", "training"]:
    for s in ["LV", "RV"]:
        e = S[f"{split}|ES|{s}"]
        print(f"{split} ES {s}: unannotated basal slices {e['unannotated_basal_mean']:.2f}/volume "
              f"({e['volumes_with_unannotated_basal']}/{e['n_volumes']} volumes) | "
              + " ".join(f"{m} {e[m]['pct_basal_labelled']:.0f}% (in ED extent {e[m]['pct_extra_basal_in_ED_extent'] or 0:.0f}%)"
                         for m in MODELS))

#!/usr/bin/env python
"""
Figures and LaTeX tables of the conference paper (paper_conference/paper.tex).

Every value comes from paper_conference/verification/, written by verify_values.py, which
recomputes all metrics from the NIfTI masks with code independent of the pipeline and checks
them against bench/results. No number is typed by hand here; the script also asserts that the
statistics it recomputes for the figures equal the verified ones.

Run from the SEGMENTATION folder with the nnU-Net environment (torch is needed once, to read
the nnU-Net training logs from the checkpoints; they are then cached in verification/):
    python paper_conference/make_paper_figures.py
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import acdc_segment as A  # noqa: E402

VER = os.path.join(HERE, "verification")
FIG = os.path.join(HERE, "figures")
TAB = os.path.join(HERE, "tables")

MODELS = ["2D", "2.5D", "nnU-Net", "3D"]
NAME = {"2D": "2D U-Net", "2.5D": "2.5D U-Net", "nnU-Net": "nnU-Net 2D", "3D": "3D U-Net"}
# categorical slots 1-4 in fixed order; the colour follows the model in every figure
COL = {"2D": "#257de0", "2.5D": "#f47230", "nnU-Net": "#00b894", "3D": "#f2a600"}
MARK = {"2D": "o", "2.5D": "s", "nnU-Net": "^", "3D": "D"}          # secondary encoding
LSTY = {"2D": "-", "2.5D": "--", "nnU-Net": "-.", "3D": ":"}
PRED = {"2D": "ACDC_pred", "2.5D": "bench/pred/unet25d", "nnU-Net": "bench/pred/nnunet_2d",
        "3D": "bench/pred/unet3d"}
WORK = {"2D": "runs/acdc_unet2d", "2.5D": "bench/runs/unet25d", "3D": "bench/runs/unet3d"}
NN_DIR = os.path.join(os.path.expanduser("~"), "ACDC_bench_nnunet", "nnUNet_results", "Dataset027_ACDC",
                      "nnUNetTrainer_Bench__nnUNetPlans_bench__2d")
PAIRS = [(ph, s) for ph in ("ED", "ES") for s in ("LV", "MYO", "RV")]
LABCOL = {1: (0.90, 0.33, 0.13), 2: (0.20, 0.65, 0.30), 3: (0.15, 0.45, 0.85)}   # RV, MYO, LV overlay
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COLW, TEXTW = 3.5, 7.16          # IEEE column and text width, inches

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})

R = pd.read_csv(os.path.join(VER, "per_volume.csv"))
C = pd.read_csv(os.path.join(VER, "clinical_per_patient.csv"))
V = json.load(open(os.path.join(VER, "values.json")))
P = pd.DataFrame(V["paired"])


def shade(h, f=0.72):
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))
    return (r * f, g * f, b * f)


def tidy(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(True, axis=grid, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)


def panel(ax, s, x=-0.02, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, ha="right", va="bottom", fontsize=8, fontweight="bold")


def model_legend(fig_or_ax, models=MODELS, marker=False, **kw):
    if marker:
        h = [Line2D([], [], color=COL[m], marker=MARK[m], ls="none", ms=4, mec=shade(COL[m]), label=NAME[m])
             for m in models]
    else:
        h = [Patch(facecolor=COL[m], edgecolor=shade(COL[m]), linewidth=0.6, label=NAME[m]) for m in models]
    return fig_or_ax.legend(handles=h, frameon=False, **kw)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".pdf"), dpi=300)  # raster parts (MRI tiles) at 300 dpi
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=220)
    plt.close(fig)


# ===================================================================== Fig.: qualitative slices
def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * (a & b).sum() / s


def load_case(split, pid, phase):
    pdir = os.path.join(ROOT, split, pid)
    info, fr = A.frame_paths(pdir, pid)
    img_p, gt_p, name = fr[phase]
    img = np.asanyarray(nib.load(img_p).dataobj).astype(np.float32)
    gt = np.asanyarray(nib.load(gt_p).dataobj).astype(np.uint8)
    pr = {m: np.asanyarray(nib.load(os.path.join(ROOT, PRED[m], split, pid, name)).dataobj).astype(np.uint8)
          for m in MODELS}
    return info, img, gt, pr


def overlay(g, lab, alpha=0.45):
    rgb = np.stack([g] * 3, -1)
    for c, col in LABCOL.items():
        m = lab == c
        rgb[m] = (1 - alpha) * rgb[m] + alpha * np.array(col)
    return rgb


def fig_slices(pid, split="testing", name="fig_slices"):
    """All slices of one test patient: reference at ED and ES, the four models at ES."""
    _, img_ed, gt_ed, _ = load_case(split, pid, "ED")
    info, img, gt, pr = load_case(split, pid, "ES")
    norm = []
    for im in (img_ed, img):
        lo, hi = np.percentile(im, (1, 99.5))
        norm.append(np.clip((im - lo) / (hi - lo), 0, 1))
    g_ed, g = norm
    anyl = (gt > 0) | (gt_ed > 0) | np.any([p > 0 for p in pr.values()], axis=0)
    zz = np.flatnonzero(anyl.any((0, 1)))
    zs = np.arange(zz.min(), zz.max() + 1)
    ii, jj = np.nonzero(anyl.any(2))
    size = max(ii.max() - ii.min(), jj.max() - jj.min()) + 12          # square crop, same for all tiles
    i0 = int(np.clip((ii.min() + ii.max() - size) // 2, 0, gt.shape[0] - size))
    j0 = int(np.clip((jj.min() + jj.max() - size) // 2, 0, gt.shape[1] - size))
    crop = (slice(i0, i0 + size), slice(j0, j0 + size))
    rows = [("Reference\n(ED)", g_ed, gt_ed), ("Reference\n(ES)", g, gt)] + [(NAME[m], g, pr[m]) for m in MODELS]
    nc, nr = len(zs), len(rows)
    W, lab_w, head, foot = TEXTW, 0.95, 0.16, 0.36
    tile = (W - lab_w - 0.02) / nc
    H = head + foot + tile * nr
    fig, axes = plt.subplots(nr, nc, figsize=(W, H), squeeze=False)
    fig.subplots_adjust(left=lab_w / W, right=1 - 0.02 / W, top=1 - head / H, bottom=foot / H,
                        wspace=0.025, hspace=0.025)
    for r, (lab, gg, vol) in enumerate(rows):
        for c, z in enumerate(zs):
            ax = axes[r, c]
            ax.imshow(np.rot90(overlay(gg[crop + (z,)], vol[crop + (z,)])), interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(f"{z + 1}", fontsize=7, pad=2)
            if r == 1 and not (gt[..., z] > 0).any():
                ax.text(0.5, 0.06, "not annotated", transform=ax.transAxes, ha="center", va="bottom",
                        fontsize=6, color="white")
        if r < 2:
            txt = lab
        else:
            d = [dice(gt == c, vol == c) for c in (3, 2, 1)]
            txt = f"{lab} (ES)\nLV {d[0]:.2f}, MYO {d[1]:.2f}\nRV {d[2]:.2f}"
        axes[r, 0].set_ylabel(txt, rotation=0, ha="right", va="center", fontsize=7, labelpad=3)
    xc = (lab_w + (W - lab_w) / 2) / W
    fig.text(xc, (foot - 0.06) / H, "slice (1 = most basal; base \u2192 apex)", ha="center", va="top",
             fontsize=7, color=INK2)
    fig.legend(handles=[Patch(color=LABCOL[3], label="LV cavity"), Patch(color=LABCOL[2], label="Myocardium"),
                        Patch(color=LABCOL[1], label="RV cavity")],
               loc="lower center", bbox_to_anchor=(xc, 0.0), ncol=3, frameon=False, fontsize=7)
    save(fig, name)
    return info, len(zs), gt.shape[2], [round(dice(gt == c, pr["3D"] == c), 3) for c in (3, 2, 1)]


# ===================================================================== Fig.: Dice / HD95 boxes
def fig_box():
    T = R[R.split == "testing"]
    fig, axes = plt.subplots(2, 1, figsize=(TEXTW, 3.5), sharex=True, gridspec_kw=dict(hspace=0.12))
    w = 0.19
    for ax, metric, lab in zip(axes, ["dice", "hd95"], ["Dice", "HD95 (mm)"]):
        for i, (ph, s) in enumerate(PAIRS):
            for j, m in enumerate(MODELS):
                v = T[(T.model == m) & (T.phase == ph) & (T.structure == s)][metric].dropna().values
                assert len(v) == 50
                ax.boxplot(v, positions=[i + (j - 1.5) * w], widths=w * 0.78, patch_artist=True, whis=1.5,
                           boxprops=dict(facecolor=COL[m], edgecolor=shade(COL[m]), linewidth=0.6),
                           medianprops=dict(color=INK, linewidth=1.0),
                           whiskerprops=dict(color=shade(COL[m]), linewidth=0.7),
                           capprops=dict(color=shade(COL[m]), linewidth=0.7),
                           flierprops=dict(marker="o", markersize=2.2, markerfacecolor="white",
                                           markeredgecolor=shade(COL[m]), markeredgewidth=0.6))
        ax.set_ylabel(lab)
        tidy(ax)
        for i in range(1, len(PAIRS)):
            ax.axvline(i - 0.5, color=GRID, linewidth=0.6)
    axes[0].set_ylim(0.35, 1.0)
    axes[1].set_ylim(0, 42)
    axes[1].set_xticks(range(len(PAIRS)))
    axes[1].set_xticklabels([f"{ph} {s}" for ph, s in PAIRS], fontsize=7.5)
    axes[1].set_xlim(-0.5, len(PAIRS) - 0.5)
    panel(axes[0], "(a)", x=-0.045)
    panel(axes[1], "(b)", x=-0.045)
    model_legend(axes[0], loc="lower left", ncol=4, bbox_to_anchor=(0.0, -0.02), handlelength=1.2)
    save(fig, "fig_box")


# ===================================================================== Fig.: paired differences
def fig_forest():
    comps = ["2.5D", "nnU-Net", "3D"]
    D = P[P.metric == "Dice"]
    fig, axes = plt.subplots(1, 2, figsize=(COLW, 2.75), sharey=True, gridspec_kw=dict(wspace=0.08))
    for ax, split, title in zip(axes, ["testing", "training"], ["Test set (n = 50)", "Cross-validation (n = 100)"]):
        for i, (ph, s) in enumerate(PAIRS):
            for j, m in enumerate(comps):
                r = D[(D.split == split) & (D.model == m) & (D.phase == ph) & (D.structure == s)]
                assert len(r) == 1
                r = r.iloc[0]
                y = i + (j - 1) * 0.24
                sig = r.p_holm < 0.05
                ax.plot([r.pipe_lo, r.pipe_hi], [y, y], color=shade(COL[m], 0.85), lw=1.0, solid_capstyle="butt")
                ax.plot(r["diff"], y, MARK[m], ms=3.6, mfc=COL[m] if sig else "white", mec=shade(COL[m]), mew=0.8)
        ax.axvline(0, color=INK2, lw=0.6)
        ax.set_title(title, fontsize=7.5, pad=3)
        ax.set_xlim(-0.175, 0.012)
        ax.set_xticks([-0.15, -0.10, -0.05, 0.0])
        ax.set_xticklabels(["\u22120.15", "\u22120.10", "\u22120.05", "0"])
        tidy(ax, grid="x")
        for i in range(1, len(PAIRS)):
            ax.axhline(i - 0.5, color=GRID, lw=0.6)
    axes[0].set_yticks(range(len(PAIRS)))
    axes[0].set_yticklabels([f"{ph} {s}" for ph, s in PAIRS])
    axes[0].set_ylim(len(PAIRS) - 0.5, -0.5)
    fig.text(0.55, -0.01, "Dice difference vs. 2D U-Net (mean, 95% bootstrap CI)", ha="center", va="top", fontsize=7.5)
    h = [Line2D([], [], color=shade(COL[m], 0.85), marker=MARK[m], ms=3.6, mfc=COL[m], mec=shade(COL[m]),
                label=NAME[m]) for m in comps]
    h.append(Line2D([], [], color=INK2, marker="o", ms=3.6, mfc="white", mec=INK2, ls="none",
                    label="hollow: n.s. (Holm)"))
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.55, -0.16), ncol=2, frameon=False,
               fontsize=7, handlelength=1.6, columnspacing=1.0)
    save(fig, "fig_forest")


# ===================================================================== Fig.: Bland-Altman EF
def fig_ba():
    T = C[C.split == "testing"]
    fig, axes = plt.subplots(2, 4, figsize=(TEXTW, 3.6), sharex="row", sharey="row",
                             gridspec_kw=dict(wspace=0.08, hspace=0.75))
    lims = []
    for r, (idx, lab) in enumerate([("LV_EF", "LV EF"), ("RV_EF", "RV EF")]):
        for c, m in enumerate(MODELS):
            ax = axes[r, c]
            X = T[T.model == m]
            ref, auto = X[f"gt_{idx}"].values, X[f"pred_{idx}"].values
            assert len(ref) == 50
            mean, diff = (ref + auto) / 2, auto - ref
            bias, sd = diff.mean(), diff.std(ddof=1)
            lo, hi = bias - 1.96 * sd, bias + 1.96 * sd
            ver = V["clinical"][f"testing|{m}|{idx}"]
            assert abs(bias - ver["bias"]) < 1e-3 and abs(lo - ver["loa"][0]) < 1e-3, (m, idx)
            ax.axhline(0, color=INK2, lw=0.5)
            ax.axhline(bias, color=INK, lw=0.9)
            for v in (lo, hi):
                ax.axhline(v, color=INK, lw=0.7, ls=(0, (3, 2)))
            ax.scatter(mean, diff, s=11, color=COL[m], edgecolor="white", linewidth=0.4, zorder=3)
            ax.set_title(f"{NAME[m]}, {lab}\n" + f"bias {bias:+.1f}, LoA [{lo:.1f}, {hi:+.1f}]".replace("-", "\u2212"),
                         fontsize=7, pad=3, linespacing=1.25)
            tidy(ax, grid=None)
            if c == 0:
                ax.set_ylabel("auto \u2212 reference\n(EF points)")
            lims.append((diff.min(), diff.max(), lo, hi))
        lo_ = min(min(a, c_) for a, _, c_, _ in lims[-4:])
        hi_ = max(max(b, d_) for _, b, _, d_ in lims[-4:])
        axes[r, 0].set_ylim(lo_ - 3, hi_ + 3)
        fig.text(0.5, axes[r, 0].get_position().y0 - 0.085, "mean of automatic and reference EF (%)",
                 ha="center", va="top", fontsize=7.5)
    save(fig, "fig_ba")


# ===================================================================== Fig.: slice extent
def fig_extent():
    T = R[R.split == "testing"]
    fig = plt.figure(figsize=(TEXTW, 3.75))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.95], wspace=0.36, hspace=0.62,
                          left=0.06, right=0.99, top=0.86, bottom=0.10)
    # (a), (b): predicted slices outside the reference extent, per volume
    w = 0.19
    for k, s in enumerate(["LV", "RV"]):
        ax = fig.add_subplot(gs[0, k])
        groups = [("ED", "extra_low"), ("ES", "extra_low"), ("ED", "extra_high"), ("ES", "extra_high")]
        for i, (ph, col) in enumerate(groups):
            for j, m in enumerate(MODELS):
                v = T[(T.model == m) & (T.phase == ph) & (T.structure == s)][col].mean()
                ref = V["extent"][f"testing|{m}|{ph}|{s}"][col]
                assert abs(v - ref) < 1e-9
                x = i + (j - 1.5) * w
                ax.bar(x, v, width=w * 0.86, color=COL[m], edgecolor=shade(COL[m]), linewidth=0.5)
                if m == "3D" and ph == "ES" and col == "extra_low":
                    ax.text(x, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, color=INK)
        ax.set_xticks(range(4))
        ax.set_xticklabels(["ED\nbase", "ES\nbase", "ED\napex", "ES\napex"], fontsize=7)
        ax.set_ylim(0, 1.65)
        ax.set_ylabel("slices per volume")
        ax.set_title(f"{s} labelled outside the reference extent", fontsize=7.5, pad=3)
        tidy(ax)
        panel(ax, "(a)" if k == 0 else "(b)", x=-0.13)
    # (c), (d): regional Dice at ES
    for k, s in enumerate(["LV", "RV"]):
        ax = fig.add_subplot(gs[1, k])
        for j, m in enumerate(MODELS):
            e = V["extent"][f"testing|{m}|ES|{s}"]
            y = [e["dice_low"], e["dice_mid"], e["dice_high"]]
            x = np.arange(3) + (j - 1.5) * 0.07
            ax.plot(x, y, color=COL[m], lw=0.9, ls=LSTY[m], marker=MARK[m], ms=3.6, mfc=COL[m],
                    mec=shade(COL[m]), mew=0.6)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["basal third", "mid third", "apical third"])
        ax.set_xlim(-0.35, 2.35)
        ax.set_ylim(0.55, 0.95) if s == "RV" else ax.set_ylim(0.75, 0.95)
        ax.set_ylabel("Dice")
        ax.set_title(f"{s} Dice by region, ES", fontsize=7.5, pad=3)
        tidy(ax)
        panel(ax, "(c)" if k == 0 else "(d)", x=-0.13)
    # (e): EF bias as segmented vs. restricted to the annotated slices (oracle)
    ax = fig.add_subplot(gs[:, 2])
    ticks, labs, y = [], [], 0.0
    for idx, lab in [("LV_EF", "LV EF"), ("RV_EF", "RV EF")]:
        ax.text(-13.3, y - 0.75, lab, fontsize=7.5, fontweight="bold", va="center", ha="left")
        for m in MODELS:
            a = V["clinical"][f"testing|{m}|{idx}"]["bias"]
            b = V["clinical_restricted"][f"testing|{m}|{idx}"]["bias"]
            ax.plot([a, b], [y, y], color=shade(COL[m], 0.9), lw=1.0)
            ax.plot(a, y, MARK[m], ms=4.2, mfc=COL[m], mec=shade(COL[m]), mew=0.7)
            ax.plot(b, y, MARK[m], ms=4.2, mfc="white", mec=shade(COL[m]), mew=0.8)
            ticks.append(y)
            labs.append(m)
            y += 1
        y += 1.0
    ax.set_yticks(ticks)
    ax.set_yticklabels(labs, fontsize=7)
    ax.set_ylim(ticks[-1] + 0.7, -1.4)
    ax.axvline(0, color=INK2, lw=0.6)
    ax.set_xlim(-13.5, 3.5)
    ax.set_xlabel("EF bias, auto \u2212 reference (points)")
    ax.set_title("EF bias as segmented (filled) and\nrestricted to reference slices (hollow)", fontsize=7.5, pad=3)
    tidy(ax, grid="x")
    panel(ax, "(e)", x=-0.10)
    h = [Line2D([], [], color=COL[m], ls=LSTY[m], lw=0.9, marker=MARK[m], ms=3.6, mec=shade(COL[m]),
                label=NAME[m]) for m in MODELS]
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False, fontsize=7.5,
               handlelength=2.2, columnspacing=1.6)
    save(fig, "fig_extent")


# ===================================================================== Fig.: learning curves
def nnunet_logs():
    cache = os.path.join(VER, "nnunet_logging.json")
    if not os.path.exists(cache):
        import torch
        out = {}
        for k in range(5):
            ck = torch.load(os.path.join(NN_DIR, f"fold_{k}", "checkpoint_final.pth"), map_location="cpu",
                            weights_only=False)
            lg = ck["logging"]
            out[k] = {key: [float(x) for x in lg[key]] for key in ("mean_fg_dice", "ema_fg_dice", "train_losses",
                                                                   "val_losses")}
        json.dump(out, open(cache, "w"))
    return json.load(open(cache))


def fig_curves():
    fig, axes = plt.subplots(1, 2, figsize=(COLW, 1.75), gridspec_kw=dict(wspace=0.55))
    ax = axes[0]
    ep = np.arange(1, 31)
    for m in ["2D", "2.5D", "3D"]:
        L = [json.load(open(os.path.join(ROOT, WORK[m], f"fold_{k}", "log.json"))) for k in range(5)]
        Y = np.array([[r["val_dice"] for r in lg] for lg in L])
        assert Y.shape == (5, 30)
        ax.fill_between(ep, Y.min(0), Y.max(0), color=COL[m], alpha=0.18, lw=0)
        ax.plot(ep, Y.mean(0), color=shade(COL[m], 0.9), lw=1.1, ls=LSTY[m])
        ax.text(30.6, Y.mean(0)[-1] + {"2D": 0.012, "2.5D": -0.012, "3D": 0.0}[m], NAME[m].replace(" U-Net", ""),
                fontsize=6.5, va="center", color=INK)
    ax.set_xlim(1, 30)
    ax.set_ylim(0.5, 0.92)
    ax.set_xlabel("epoch (50 iterations)")
    ax.set_ylabel("validation Dice")
    ax.set_title("U-Nets (40 val. volumes)", fontsize=7.5, pad=3)
    tidy(ax)
    panel(ax, "(a)", x=-0.2)
    ax = axes[1]
    lg = nnunet_logs()
    raw = np.array([lg[str(k)]["mean_fg_dice"] for k in range(5)])
    ema = np.array([lg[str(k)]["ema_fg_dice"] for k in range(5)])
    assert raw.shape == (5, 30)
    ax.fill_between(ep, ema.min(0), ema.max(0), color=COL["nnU-Net"], alpha=0.18, lw=0)
    ax.plot(ep, raw.mean(0), color=COL["nnU-Net"], lw=0.7, ls=":")
    ax.plot(ep, ema.mean(0), color=shade(COL["nnU-Net"], 0.9), lw=1.1, ls=LSTY["nnU-Net"])
    ax.text(29.5, ema.mean(0)[-1] - 0.06, "EMA", fontsize=6.5, ha="right", color=INK)
    ax.text(13, raw.mean(0)[12] + 0.035, "per epoch", fontsize=6.5, ha="left", color=INK)
    ax.set_xlim(1, 30)
    ax.set_ylim(0.5, 0.92)
    ax.set_xlabel("epoch (50 iterations)")
    ax.set_ylabel("pseudo-Dice")
    ax.set_title("nnU-Net 2D (internal)", fontsize=7.5, pad=3)
    tidy(ax)
    panel(ax, "(b)", x=-0.2)
    save(fig, "fig_curves")
    unet = {}
    for m in ["2D", "2.5D", "3D"]:
        L = [json.load(open(os.path.join(ROOT, WORK[m], f"fold_{k}", "log.json"))) for k in range(5)]
        Y = np.array([[r["val_dice"] for r in lg] for lg in L]).mean(0)
        unet[m] = {"ep20": round(float(Y[19]), 4), "ep25": round(float(Y[24]), 4), "ep30": round(float(Y[29]), 4)}
    return {"nn_ema": [round(float(ema.mean(0)[i]), 4) for i in (19, 24, 29)],
            "nn_raw": [round(float(raw.mean(0)[i]), 4) for i in (19, 24, 29)],
            "nn_raw_last5": [round(float(x), 4) for x in raw.mean(0)[-5:]], "unet_val": unet}


# ===================================================================== tables
def fmt(x, nd, signed=False):
    s = f"{x:+.{nd}f}" if signed else f"{x:.{nd}f}"
    return s.replace("-", "$-$").replace("+", "$+$")


def tab_seg():
    lines = [r"\begin{table*}[!t]", r"\centering",
             r"\caption{Segmentation accuracy per structure and phase (mean $\pm$ SD over patients). Test set: "
             r"ensemble of the five fold models; cross-validation (CV): each training patient predicted by the fold "
             r"model that never saw it. Best mean per row in bold; $^{\dagger}$: different from the 2D U-Net "
             r"(paired Wilcoxon signed-rank test, Holm-adjusted $p<0.05$ within each set and metric). The mean row "
             r"averages the six structure--phase values. HD95: 95th-percentile symmetric Hausdorff distance; one "
             r"CV case (nnU-Net, ES RV, empty prediction) has no HD95 and is excluded.}",
             r"\label{tab:seg}", r"\footnotesize", r"\setlength{\tabcolsep}{3.6pt}",
             r"\begin{tabular}{@{}ll cccc cccc@{}}", r"\toprule",
             r" & & \multicolumn{4}{c}{Dice $\uparrow$} & \multicolumn{4}{c}{HD95 (mm) $\downarrow$} \\",
             r"\cmidrule(lr){3-6}\cmidrule(l){7-10}",
             r"Set & Pair & 2D & 2.5D & nnU-Net 2D & 3D & 2D & 2.5D & nnU-Net 2D & 3D \\", r"\midrule"]
    for split, lab in [("testing", r"\shortstack[l]{Test\\$n=50$}"), ("training", r"\shortstack[l]{CV\\$n=100$}")]:
        rows = []
        for ph, s in PAIRS:
            cells = []
            for metric, key, nd, best in [("Dice", "dice", 3, max), ("HD95 (mm)", "hd95", 2, min)]:
                means = {m: V["seg"][f"{split}|{m}"][f"{ph}_{s}"][f"{key}_mean"] for m in MODELS}
                sds = {m: V["seg"][f"{split}|{m}"][f"{ph}_{s}"][f"{key}_sd"] for m in MODELS}
                b = best(means.values())
                for m in MODELS:
                    v = fmt(means[m], nd)
                    if means[m] == b:
                        v = r"\textbf{" + v + "}"
                    v += r"$\pm$" + fmt(sds[m], nd)
                    if m != "2D":
                        r_ = P[(P.split == split) & (P.metric == metric) & (P.model == m) & (P.phase == ph)
                               & (P.structure == s)]
                        assert len(r_) == 1
                        if r_.iloc[0].p_holm < 0.05:
                            v += r"$^{\dagger}$"
                        else:
                            v += r"$^{\phantom{\dagger}}$"
                    cells.append(v)
            rows.append(f"& {ph} {s} & " + " & ".join(cells) + r" \\")
        cells = []
        for key, nd, best in [("dice", 3, max), ("hd95", 2, min)]:
            means = {m: V["seg"][f"{split}|{m}"]["avg"][f"{key}_mean"] for m in MODELS}
            b = best(means.values())
            for m in MODELS:
                v = fmt(means[m], nd)
                cells.append(r"\textbf{" + v + "}" if means[m] == b else v)
        rows.append(r"\cmidrule(l){2-10}")
        rows.append(r"& Mean & " + " & ".join(cells) + r" \\")
        rows[0] = r"\multirow{8}{*}{" + lab + "} " + rows[0]
        lines += rows
        lines.append(r"\midrule" if split == "testing" else r"\bottomrule")
    lines += [r"\end{tabular}", r"\end{table*}"]
    open(os.path.join(TAB, "tab_seg.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


def tab_clin():
    idx = [("LV_EDV", "LV EDV (mL)"), ("LV_ESV", "LV ESV (mL)"), ("LV_EF", "LV EF (\\%)"),
           ("RV_EDV", "RV EDV (mL)"), ("RV_ESV", "RV ESV (mL)"), ("RV_EF", "RV EF (\\%)"),
           ("MYO_mass", "Myo.\\ mass (g)")]
    lines = [r"\begin{table}[!t]", r"\centering",
             r"\caption{Agreement of the clinical indices with the reference on the test set ($n=50$): Pearson "
             r"$r$, bias (auto $-$ reference), 95\% limits of agreement (LoA, bias $\pm 1.96$\,SD) and mean "
             r"absolute error (MAE). EF in percentage points. Myocardial mass $=1.05$\,g/mL $\times$ ED volume.}",
             r"\label{tab:clin}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{@{}llcrcr@{}}", r"\toprule",
             r"Index & Model & $r$ & Bias & 95\% LoA & MAE \\", r"\midrule"]
    for k, (key, lab) in enumerate(idx):
        for j, m in enumerate(MODELS):
            c = V["clinical"][f"testing|{m}|{key}"]
            first = r"\multirow{4}{*}{" + lab + "}" if j == 0 else ""
            lines.append(f"{first} & {NAME[m]} & {c['r']:.3f} & {fmt(c['bias'], 1, signed=True)} & "
                         f"[{fmt(c['loa'][0], 1)}, {fmt(c['loa'][1], 1)}] & {c['mae']:.1f} \\\\")
        lines.append(r"\midrule" if k < len(idx) - 1 else r"\bottomrule")
    lines += [r"\end{tabular}", r"\end{table}"]
    open(os.path.join(TAB, "tab_clin.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


# ===================================================================== numbers quoted in the text
def text_numbers(curves):
    """Derived numbers quoted in the text that are not already in values.json."""
    from scipy import stats
    out = {"curves": curves}
    for split in ["testing", "training"]:
        for m in MODELS:
            X = C[(C.split == split) & (C.model == m)]
            for idx in ["LV_EF", "RV_EF"]:
                e = (X[f"pred_{idx}"] - X[f"gt_{idx}"]).abs()
                out[f"{split}|{m}|{idx}|n_abs_err_gt10"] = int((e > 10).sum())
                out[f"{split}|{m}|{idx}|n_abs_err_gt5"] = int((e > 5).sum())
            e = X.pred_LV_EF - X.gt_LV_EF
            r, p = stats.pearsonr(X.gt_LV_EF, e)
            out[f"{split}|{m}|LV_EF_err_vs_ref_EF"] = {"pearson_r": float(r), "p": float(p)}
            hi = X.gt_LV_EF >= 50
            out[f"{split}|{m}|LV_EF_bias_refEF_ge50"] = {"bias": float(e[hi].mean()), "n": int(hi.sum())}
            out[f"{split}|{m}|LV_EF_bias_refEF_lt50"] = {"bias": float(e[~hi].mean()), "n": int((~hi).sum())}
            out[f"{split}|{m}|LV_EF_bias_by_group"] = {g: float(x.mean()) for g, x in e.groupby(X.group)}
        T = R[R.split == split]
        out[f"{split}|ES_HD95_median"] = {m: {s: float(T[(T.model == m) & (T.phase == "ES") & (T.structure == s)]
                                                  .hd95.median()) for s in ("LV", "MYO", "RV")} for m in MODELS}
        out[f"{split}|dice0_cases"] = T[T.dice == 0][["patient", "model", "phase", "structure", "vol_pred",
                                                     "vol_gt"]].to_dict("records")
    D = P[P.metric == "Dice"]
    for split in ["testing", "training"]:
        for m in ["2.5D", "nnU-Net", "3D"]:
            Y = D[(D.split == split) & (D.model == m)]
            out[f"{split}|{m}|Dice_diff_range"] = [float(Y["diff"].min()), float(Y["diff"].max())]
            out[f"{split}|{m}|Dice_n_sig"] = int((Y.p_holm < 0.05).sum())
            Yh = P[(P.metric == "HD95 (mm)") & (P.split == split) & (P.model == m)]
            out[f"{split}|{m}|HD95_n_sig"] = int((Yh.p_holm < 0.05).sum())
    json.dump(out, open(os.path.join(VER, "text_numbers.json"), "w"), indent=1)
    return out


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(TAB, exist_ok=True)
    which = sys.argv[1:] or ["slices", "box", "forest", "ba", "extent", "curves", "tables"]
    if "slices" in which:
        print("slices:", fig_slices("patient121"))
    if "box" in which:
        fig_box()
    if "forest" in which:
        fig_forest()
    if "ba" in which:
        fig_ba()
    if "extent" in which:
        fig_extent()
    if "curves" in which:
        cur = fig_curves()
        print("curves:", cur)
        text_numbers(cur)
    if "tables" in which:
        tab_seg()
        tab_clin()
    print("written:", FIG, TAB)

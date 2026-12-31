#!/usr/bin/env python
"""
nnU-Net v2 benchmark on ACDC, run under the SAME protocol as acdc_segment.py so the
results are directly comparable with the 2D / 2.5D / 3D U-Nets.

Shared with the other models
  - folds: the same splits.json (60 train / 20 validation / 20 held-out patients per fold)
  - training budget: the same number of optimiser steps per fold (default 30 x 50 = 1500)
  - checkpoint selection on the same 20 validation patients of each fold
    (nnU-Net's own criterion: EMA of the validation pseudo-Dice, checked every epoch)
  - held-out training patients predicted by the fold model that never saw them;
    patients 101-150 predicted by the 5-fold ensemble (mean softmax)
  - no test-time augmentation (the other models use none)
  - the same post-processing (largest 3D component per label, LV hole filling)
  - the same output contract (ACDC layout, *_gt.nii.gz, source affine/header, uint8)
  - the same Dice / Hausdorff code
nnU-Net's own (self-configured): preprocessing/resampling, architecture, patch size,
optimiser (SGD + poly LR), data augmentation (incl. mirroring), deep supervision.
Batch size: reduced (plans "nnUNetPlans_bench") so the voxels per optimiser step are close
to the other models (~0.8 M): 2d 14 x 256 x 224 = 0.80 M; 3d_fullres 1 x 20 x 256 x 224 = 1.15 M
(nnU-Net's defaults are 56 and 4, i.e. 3.2 M and 4.6 M voxels per step).
Use --plans nnUNetPlans to train with nnU-Net's original batch sizes instead.

Run with the Python of the nnU-Net environment, e.g.
    python run_nnunet.py --configs 2d,3d_fullres
Stages: prepare | train | predict | eval | all. Everything is resumable.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import nibabel as nib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import acdc_segment as A  # noqa: E402  (shared post-processing, I/O contract, metrics)

DATASET_ID, DATASET_NAME = 27, "Dataset027_ACDC"
TRAINER = "nnUNetTrainer_Bench"

TRAINER_SRC = '''import os
import torch
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class nnUNetTrainer_Bench(nnUNetTrainer):
    """Benchmark budget: same number of optimiser steps as the other ACDC models.
    Checkpoint every epoch (resumable); nnU-Net's own final validation is skipped because
    all models are evaluated with the same external code."""

    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = int(os.environ.get("BENCH_EPOCHS", 30))
        self.num_iterations_per_epoch = int(os.environ.get("BENCH_ITERS", 50))
        self.num_val_iterations_per_epoch = int(os.environ.get("BENCH_VAL_ITERS", 20))
        self.save_every = 1

    def perform_actual_validation(self, save_probabilities: bool = False):
        self.print_to_log_file("nnU-Net final validation skipped (evaluated externally)")
'''


def sh(cmd, env):
    print(">>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


def tool(name):
    return os.path.join(os.path.dirname(sys.executable), name + (".exe" if os.name == "nt" else ""))


def case_ids(root_split, pid):
    _, fr = A.frame_paths(os.path.join(root_split, pid), pid)
    return {ph: os.path.basename(fr[ph][0])[:-len(".nii.gz")] for ph in ("ED", "ES")}, fr


def prepare(args, env, splits):
    raw = os.path.join(env["nnUNet_raw"], DATASET_NAME)
    for d in ("imagesTr", "labelsTr", "imagesTs"):
        os.makedirs(os.path.join(raw, d), exist_ok=True)
    root_train = os.path.join(args.data_root, "training")
    n = 0
    for pid in A.list_patients(root_train):
        ids, fr = case_ids(root_train, pid)
        for ph in ("ED", "ES"):
            img, gt, _ = fr[ph]
            dst_i = os.path.join(raw, "imagesTr", ids[ph] + "_0000.nii.gz")
            dst_l = os.path.join(raw, "labelsTr", ids[ph] + ".nii.gz")
            if not os.path.exists(dst_i):
                shutil.copy2(img, dst_i)
            if not os.path.exists(dst_l):
                shutil.copy2(gt, dst_l)
            n += 1
    with open(os.path.join(raw, "dataset.json"), "w") as f:
        json.dump({"channel_names": {"0": "cineMRI"},
                   "labels": {"background": 0, "RV": 1, "MYO": 2, "LV": 3},
                   "numTraining": n, "file_ending": ".nii.gz"}, f, indent=1)
    pre = os.path.join(env["nnUNet_preprocessed"], DATASET_NAME)
    if not os.path.exists(os.path.join(pre, "nnUNetPlans.json")):
        sh([tool("nnUNetv2_plan_and_preprocess"), "-d", str(DATASET_ID), "--verify_dataset_integrity",
            "-c", *args.configs, "-np", str(args.np)], env)
    # the SAME folds as every other model: train on 60, select on 20 (held-out 20 untouched)
    nn_splits = []
    for s in splits:
        tr = [c for p in s["train"] for c in case_ids(root_train, p)[0].values()]
        va = [c for p in s["val"] for c in case_ids(root_train, p)[0].values()]
        nn_splits.append({"train": sorted(tr), "val": sorted(va)})
    with open(os.path.join(pre, "splits_final.json"), "w") as f:
        json.dump(nn_splits, f, indent=1)
    make_bench_plans(args, env)
    import nnunetv2
    dst = os.path.join(os.path.dirname(nnunetv2.__file__), "training", "nnUNetTrainer", "variants",
                       "nnUNetTrainer_Bench.py")
    with open(dst, "w") as f:
        f.write(TRAINER_SRC)
    print(f"prepared {n} training cases, splits_final.json and {TRAINER}")


def make_bench_plans(args, env):
    """Copy of nnU-Net's plans with only the batch size changed (same preprocessed data)."""
    pre = os.path.join(env["nnUNet_preprocessed"], DATASET_NAME)
    plans = json.load(open(os.path.join(pre, "nnUNetPlans.json")))
    if args.plans == "nnUNetPlans":
        return
    plans["plans_name"] = args.plans
    for cfg, bs in (("2d", args.batch_2d), ("3d_fullres", args.batch_3d)):
        c = plans["configurations"][cfg]
        print(f"{args.plans} {cfg}: batch {c['batch_size']} -> {bs}, patch {c['patch_size']}")
        c["batch_size"] = bs
    with open(os.path.join(pre, args.plans + ".json"), "w") as f:
        json.dump(plans, f, indent=1)


def result_dir(env, cfg, plans):
    return os.path.join(env["nnUNet_results"], DATASET_NAME, f"{TRAINER}__{plans}__{cfg}")


def train(args, env, cfg, folds):
    for k in folds:
        fd = os.path.join(result_dir(env, cfg, args.plans), f"fold_{k}")
        if os.path.exists(os.path.join(fd, "checkpoint_final.pth")):
            print(f"[{cfg} fold {k}] already trained -> skipping")
            continue
        cmd = [tool("nnUNetv2_train"), str(DATASET_ID), cfg, str(k), "-tr", TRAINER, "-p", args.plans,
               "-device", args.device]
        if os.path.exists(os.path.join(fd, "checkpoint_latest.pth")):
            cmd.append("--c")
        t0 = time.time()
        sh(cmd, env)
        print(f"[{cfg} fold {k}] trained in {(time.time() - t0) / 3600:.2f} h", flush=True)


def nn_predict(args, env, cfg, folds, pids, root_split, tmp):
    """Run nnUNetv2_predict for ED/ES of pids; returns {case_id: path of raw nnU-Net seg}."""
    inp, out = os.path.join(tmp, "in"), os.path.join(tmp, "out")
    os.makedirs(inp, exist_ok=True)
    os.makedirs(out, exist_ok=True)
    cases = {}
    for pid in pids:
        ids, fr = case_ids(root_split, pid)
        for ph in ("ED", "ES"):
            cases[ids[ph]] = os.path.join(out, ids[ph] + ".nii.gz")
            dst = os.path.join(inp, ids[ph] + "_0000.nii.gz")
            if not os.path.exists(dst):
                shutil.copy2(fr[ph][0], dst)
    if not all(os.path.exists(p) for p in cases.values()):
        sh([tool("nnUNetv2_predict"), "-i", inp, "-o", out, "-d", str(DATASET_ID), "-c", cfg,
            "-tr", TRAINER, "-p", args.plans, "-f", *[str(f) for f in folds], "-chk", "checkpoint_best.pth",
            "--disable_tta", "-device", args.device, "-npp", "1", "-nps", "1"], env)
    return cases


def write_outputs(raw_cases, root_split, pred_split, pids):
    """Post-process nnU-Net's raw masks exactly like the other models and write them in the
    ACDC layout with the source image's affine/header."""
    for pid in pids:
        src = os.path.join(root_split, pid)
        dst = os.path.join(pred_split, pid)
        os.makedirs(dst, exist_ok=True)
        shutil.copy2(os.path.join(src, "Info.cfg"), os.path.join(dst, "Info.cfg"))
        ids, fr = case_ids(root_split, pid)
        for ph in ("ED", "ES"):
            img_p, _, out_name = fr[ph]
            im = nib.load(img_p)
            seg_img = nib.load(raw_cases[ids[ph]])
            # ACDC files store a unit-scale sform (spacing only in pixdim) while nnU-Net's
            # SimpleITK writer puts the spacing into the affine, so compare the voxel grid
            # (shape, spacing, axis directions/orientation) rather than the raw affine.
            dir_src = im.affine[:3, :3] / np.linalg.norm(im.affine[:3, :3], axis=0)
            dir_seg = seg_img.affine[:3, :3] / np.linalg.norm(seg_img.affine[:3, :3], axis=0)
            if (seg_img.shape != im.shape or not np.allclose(dir_src, dir_seg, atol=1e-3)
                    or not np.allclose(im.header.get_zooms()[:3], seg_img.header.get_zooms()[:3], atol=1e-3)):
                raise RuntimeError(f"nnU-Net output grid differs from source for {ids[ph]}")
            seg = np.asanyarray(seg_img.dataobj).astype(np.uint8)
            A.save_like(A.postprocess(seg), im, os.path.join(dst, out_name))
        A.verify_output(src, dst, pid)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", default=HERE)
    ap.add_argument("--splits", default=os.path.join(HERE, "runs", "acdc_unet2d", "splits.json"))
    ap.add_argument("--nnunet-dir", default=os.path.join(os.path.expanduser("~"), "ACDC_bench_nnunet"),
                    help="nnUNet_raw / _preprocessed / _results (kept outside synced folders)")
    ap.add_argument("--pred-root", default=os.path.join(HERE, "bench", "pred"),
                    help="predictions go to <pred-root>/nnunet_<config>/")
    ap.add_argument("--work-root", default=os.path.join(HERE, "bench", "runs"))
    ap.add_argument("--configs", default="2d,3d_fullres")
    ap.add_argument("--stage", default="all", choices=["all", "prepare", "train", "predict", "eval"])
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--val-iters", type=int, default=20)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--plans", default="nnUNetPlans_bench",
                    help="nnUNetPlans_bench (batch reduced to ~0.8M voxels/step) or nnUNetPlans")
    ap.add_argument("--batch-2d", type=int, default=14)
    ap.add_argument("--batch-3d", type=int, default=1)
    ap.add_argument("--np", type=int, default=2, help="preprocessing processes (RAM is limited)")
    ap.add_argument("--da-procs", type=int, default=3, help="nnU-Net augmentation worker processes")
    args = ap.parse_args()
    args.configs = args.configs.split(",")
    folds = [int(f) for f in args.folds.split(",")]

    env = dict(os.environ)
    for k in ("raw", "preprocessed", "results"):
        env[f"nnUNet_{k}"] = os.path.join(args.nnunet_dir, f"nnUNet_{k}")
        os.makedirs(env[f"nnUNet_{k}"], exist_ok=True)
    env.update(BENCH_EPOCHS=str(args.epochs), BENCH_ITERS=str(args.iters),
               BENCH_VAL_ITERS=str(args.val_iters), nnUNet_n_proc_DA=str(args.da_procs),
               nnUNet_compile="f", PYTHONIOENCODING="utf-8")
    splits = json.load(open(args.splits))
    root_train = os.path.join(args.data_root, "training")
    root_test = os.path.join(args.data_root, "testing")

    if args.stage in ("all", "prepare"):
        prepare(args, env, splits)
    make_bench_plans(args, env)
    for cfg in args.configs:
        name = f"nnunet_{cfg}"
        pred, work = os.path.join(args.pred_root, name), os.path.join(args.work_root, name)
        os.makedirs(work, exist_ok=True)
        shutil.copy2(args.splits, os.path.join(work, "splits.json"))
        if args.stage in ("all", "train"):
            train(args, env, cfg, folds)
        if args.stage in ("all", "predict"):
            tmp = os.path.join(args.nnunet_dir, "predict_tmp", cfg)
            for s in splits:                      # held-out patients: model that never saw them
                raw = nn_predict(args, env, cfg, [s["fold"]], s["heldout"], root_train,
                                 os.path.join(tmp, f"heldout_fold{s['fold']}"))
                write_outputs(raw, root_train, os.path.join(pred, "training"), s["heldout"])
            test = A.list_patients(root_test)       # 101-150: 5-fold ensemble
            raw = nn_predict(args, env, cfg, [s["fold"] for s in splits], test, root_test,
                             os.path.join(tmp, "testing"))
            write_outputs(raw, root_test, os.path.join(pred, "testing"), test)
        if args.stage in ("all", "predict", "eval"):
            rep = os.path.join(work, "metrics_summary.md")
            open(rep, "w").close()
            for split, root, title in (("testing", root_test, "Testing patients - 5-fold ensemble"),
                                       ("training", root_train, "Training patients - out-of-fold")):
                d = os.path.join(pred, split)
                if os.path.isdir(d):
                    pids = sorted(os.listdir(d))
                    _, summ = A.evaluate(root, d, pids,
                                         os.path.join(work, f"metrics_{split}_per_patient.csv"))
                    A.print_summary(f"nnU-Net {cfg}: {title} ({len(pids)})", summ, rep)


if __name__ == "__main__":
    main()

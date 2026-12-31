# 2D, 2.5D or 3D? Budget-matched U-Nets and nnU-Net on ACDC

Code, fold assignment and per-patient results for the paper

> L. Ait Tghjdin, *2D, 2.5D or 3D? A Budget-Matched Comparison of U-Nets and nnU-Net for Cardiac
> Cine-MRI Segmentation* (manuscript, 2026).

Four models segment the left-ventricular cavity (LV), the myocardium (MYO) and the right-ventricular
cavity (RV) in the short-axis cine MRI of the ACDC dataset under the same training budget on a CPU:
a 2D U-Net, a 2.5D U-Net (three adjacent slices as channels), a patch-based 3D U-Net and the 2D
configuration of nnU-Net v2. All models share the five cross-validation folds, 1500 optimizer steps
with 0.74–0.80 million labelled pixels per step and the post-processing.

## Main results (test set, 50 patients)

| Model | Mean Dice | HD95 (mm) | HD (mm) | CV mean Dice | LV EF bias (points) |
|---|---|---|---|---|---|
| 2D U-Net | 0.919 | 3.18 | 9.66 | 0.901 | +0.1 |
| 2.5D U-Net | 0.911 | 3.50 | 9.96 | 0.897 | −0.2 |
| nnU-Net 2D (1500 steps) | 0.889 | 4.59 | 11.68 | 0.864 | −1.2 |
| 3D U-Net (patches) | 0.833 | 8.05 | 14.92 | 0.828 | −9.8 |

The 3D U-Net labels the ventricles in basal slices at end-systole that the reference leaves
unannotated. `paper_conference/shortcut_test.py` shifts every test stack by one slice (a copy of the
first slice, or a zero slice, placed before it): the first slice stays labelled in all 32 ES volumes
without reference LV there, so the error does not depend on the slice occupying the first position of
the 3D patch (`paper_conference/verification/shortcut_test.json`).

## Contents

| Path | What it is |
|---|---|
| `acdc_segment.py` | 2D / 2.5D / 3D U-Net: training, prediction, post-processing, evaluation |
| `run_nnunet.py` | nnU-Net v2 under the same folds, budget, post-processing and output format |
| `compare_models.py` | metrics, paired tests and clinical indices for all models (`bench/results/`) |
| `splits/splits.json` | the five folds (60 training / 20 validation / 20 held-out patients each) used by every model |
| `paper_conference/verify_values.py` | recomputes every metric, test and index from the saved masks with independent code |
| `paper_conference/slice_ends.py` | slice-level analysis (labelled slices outside the reference extent, regional Dice) |
| `paper_conference/make_paper_figures.py` | figures and tables of the paper |
| `paper_conference/shortcut_test.py` | shift test of the 3D U-Net (one slice placed before every test stack) |
| `paper_conference/verification/` | per-volume metrics, clinical indices and all values quoted in the paper |
| `paper_conference/paper.tex` | LaTeX source of the paper (IEEE conference format) |

## Data

ACDC is not redistributed here. Download it from the organisers
(<https://www.creatis.insa-lyon.fr/Challenge/acdc/>) and place `training/` (patients 001–100) and
`testing/` (patients 101–150) in the repository root, or pass `--data-root`. Please cite
O. Bernard et al., IEEE Trans. Med. Imaging 37(11):2514–2525, 2018, when you use the data.

## Environment

Python 3.14 on a CPU (Intel Core i5-1135G7, 8 GB RAM, no GPU); package versions in `requirements.txt`.

## Reproducing the paper

```bash
# 2D U-Net (baseline): predictions in ACDC_pred/
python acdc_segment.py --arch 2d   --splits splits/splits.json --work-dir runs/acdc_unet2d --pred-root ACDC_pred \
       --epochs 30 --iters 50 --batch 16 --base-ch 16
# 2.5D and 3D U-Nets
python acdc_segment.py --arch 2.5d --splits splits/splits.json --work-dir bench/runs/unet25d --pred-root bench/pred/unet25d \
       --epochs 30 --iters 50 --batch 16 --base-ch 16 --no-4d
python acdc_segment.py --arch 3d   --splits splits/splits.json --work-dir bench/runs/unet3d --pred-root bench/pred/unet3d \
       --epochs 30 --iters 50 --batch 2 --base-ch 16 --no-4d
# nnU-Net 2D (nnU-Net folders are created outside the repository, see --nnunet-dir)
python run_nnunet.py --configs 2d --splits splits/splits.json
# metrics and statistics, then the numbers, figures and tables of the paper
python compare_models.py
python paper_conference/verify_values.py
python paper_conference/slice_ends.py
python paper_conference/make_paper_figures.py
python paper_conference/shortcut_test.py
```

Training the five folds took about 9 h (2D), 8 h (2.5D), 15 h (3D) and 22 h (nnU-Net 2D) on the
CPU above. Each patient of 001–100 is predicted by the fold model that never saw it; patients
101–150 by the ensemble of the five fold models.

## Output format

Predictions mirror the ACDC layout: `<pred-root>/{training,testing}/patientXXX/` with `Info.cfg`
(copied unchanged), `patientXXX_frameYY_gt.nii.gz` for the ED and ES frames and
`patientXXX_4d_seg.nii.gz` for the whole cine sequence. Masks keep the shape, affine and header of
the source image, as `uint8` with 0 = background, 1 = RV, 2 = MYO, 3 = LV. The ground truth is never
overwritten: `acdc_segment.py` stops if the prediction folder is the data folder.

## License

Code: MIT (see `LICENSE`). The ACDC data and anything derived from them remain subject to the
terms of the ACDC organisers.

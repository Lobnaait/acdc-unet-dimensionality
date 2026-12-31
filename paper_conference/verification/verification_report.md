# Verification of the paper's numbers

Every value is recomputed from the NIfTI masks with independent code and compared with the
pipeline outputs (acdc_segment.py / compare_models.py).

| Check | Result |
|---|---|
| NbFrame in Info.cfg equals 4D frame count | PASS |
| held-out sets partition patients 001-100 | PASS |
| fold 0: no overlap train/val/held-out | PASS |
| fold 1: no overlap train/val/held-out | PASS |
| fold 2: no overlap train/val/held-out | PASS |
| fold 3: no overlap train/val/held-out | PASS |
| fold 4: no overlap train/val/held-out | PASS |
| 2D: same splits.json as the 2D baseline | PASS |
| 2.5D: same splits.json as the 2D baseline | PASS |
| 3D: same splits.json as the 2D baseline | PASS |
| nnU-Net: same splits.json as the 2D baseline | PASS |
| 2D: output contract (shape, affine, spacing, uint8, labels, Info.cfg) for 150 patients | PASS |
| 2D: predictions unchanged by the common post-processing (300 volumes) | PASS |
| 2.5D: output contract (shape, affine, spacing, uint8, labels, Info.cfg) for 150 patients | PASS |
| 2.5D: predictions unchanged by the common post-processing (300 volumes) | PASS |
| nnU-Net: output contract (shape, affine, spacing, uint8, labels, Info.cfg) for 150 patients | PASS |
| nnU-Net: predictions unchanged by the common post-processing (300 volumes) | PASS |
| 3D: output contract (shape, affine, spacing, uint8, labels, Info.cfg) for 150 patients | PASS |
| 3D: predictions unchanged by the common post-processing (300 volumes) | PASS |
| 2D testing: pipeline vs independent max |diff| Dice 1.11e-16, HD 3.55e-15 mm, HD95 8.88e-16 mm, same undefined cases True | PASS |
| 2D training: pipeline vs independent max |diff| Dice 1.11e-16, HD 3.55e-15 mm, HD95 3.55e-15 mm, same undefined cases True | PASS |
| 2.5D testing: pipeline vs independent max |diff| Dice 1.11e-16, HD 3.55e-15 mm, HD95 3.55e-15 mm, same undefined cases True | PASS |
| 2.5D training: pipeline vs independent max |diff| Dice 1.11e-16, HD 3.55e-15 mm, HD95 1.78e-15 mm, same undefined cases True | PASS |
| nnU-Net testing: pipeline vs independent max |diff| Dice 1.11e-16, HD 3.55e-15 mm, HD95 1.78e-15 mm, same undefined cases True | PASS |
| nnU-Net training: pipeline vs independent max |diff| Dice 1.11e-16, HD 7.11e-15 mm, HD95 3.55e-15 mm, same undefined cases True | PASS |
| 3D testing: pipeline vs independent max |diff| Dice 1.11e-16, HD 7.11e-15 mm, HD95 1.78e-15 mm, same undefined cases True | PASS |
| 3D training: pipeline vs independent max |diff| Dice 1.11e-16, HD 7.11e-15 mm, HD95 7.11e-15 mm, same undefined cases True | PASS |
| paired tests: mean differences identical to pipeline | PASS |
| paired tests: Holm p-values identical to pipeline | PASS |
| paired tests: same significant/non-significant decisions | PASS |
| bootstrap CIs (new seed) vs pipeline: max |diff| 0.222, max 3.5% of CI width | PASS |
| clinical indices: max |pipeline - independent| = 1.32e-05 (float32 rounding) | PASS |
| 2D: 30 epochs in every fold | PASS |
| 2D: best epoch in done.json = argmax of logged validation Dice | PASS |
| 2D: checkpoint base channels 16 and architecture tag | PASS |
| 2.5D: 30 epochs in every fold | PASS |
| 2.5D: best epoch in done.json = argmax of logged validation Dice | PASS |
| 2.5D: checkpoint base channels 16 and architecture tag | PASS |
| 3D: 30 epochs in every fold | PASS |
| 3D: best epoch in done.json = argmax of logged validation Dice | PASS |
| 3D: checkpoint base channels 16 and architecture tag | PASS |
| nnU-Net fold 0: 30 epochs x 50 iterations, batch 14, val iterations 20 | PASS |
| nnU-Net fold 1: 30 epochs x 50 iterations, batch 14, val iterations 20 | PASS |
| nnU-Net fold 2: 30 epochs x 50 iterations, batch 14, val iterations 20 | PASS |
| nnU-Net fold 3: 30 epochs x 50 iterations, batch 14, val iterations 20 | PASS |
| nnU-Net fold 4: 30 epochs x 50 iterations, batch 14, val iterations 20 | PASS |

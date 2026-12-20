# Frozen seed-42 ablation and REFUGE evaluation

This experiment asks whether predicted CDR adds information beyond the same frozen global backbone. It also measures transfer to REFUGE without target-domain fitting. It does not rerun the image models or establish stability across training seeds.

Run from the repository root with the completed clinical OOF v2 source run available:

```bash
NO_ALBUMENTATIONS_UPDATE=1 HF_HUB_OFFLINE=1 PYTHONHASHSEED=42 \
venv/bin/python -u src/run_frozen_ablation.py \
  --source-run outputs/clinical_oof_v2_seed42_20261015_run02 \
  --output-dir outputs/frozen_ablation_seed42_20261015 \
  --device cuda --workers 2 --threads 2 --bootstrap 2000
```

Choose an empty output directory for each new run. The runner verifies source roles, OOF/final CDR assignment, global checkpoint provenance and cached feature alignment. The existing fusion must replay its saved source predictions within floating-point tolerance before external evaluation proceeds.

| Mode | Inputs | Head | Selection |
| --- | --- | --- | --- |
| `global` | 1024 frozen global features | LayerNorm, dropout 0.2, linear | Source validation AUC; BCE breaks ties |
| `cdr` | One standardized predicted CDR | Dropout 0.2, scalar linear | Same epoch/optimizer budget |
| `global_constant` | Global features + constant zero | Same 1025-input head as fusion | Same epoch/optimizer budget |
| `global_cdr` | Global features + standardized predicted CDR | Existing 1025-input fusion | Frozen checkpoint from completed source run |

The scalar head deliberately omits LayerNorm: normalizing a single scalar would discard its information. It has two parameters, so it is a low-capacity CDR baseline. The constant control and fusion have identical architecture, parameter count and seed initialization; their best epochs may differ under the shared selection rule. New heads use exactly the source bundle's head configuration: weighted BCE, AdamW, cosine schedule, batch size and seed. Training CDR is OOF; validation/calibration/test CDR comes from the final source segmenter. All image weights remain frozen.

Each head uses its own Platt calibration on the reserved source calibration role and its own finite Youden threshold on source validation raw probabilities. Thresholds are not adjusted to equalize sensitivity or specificity. Compare AUC directly; operating points show the behavior of these frozen source-selected thresholds. Calibration-role diagnostics are not independent evaluation results.

Before REFUGE inference, `source_models_frozen_before_refuge.json` records checkpoint hashes, selected epochs, parameter counts, calibrators and thresholds. All four models then share one extraction of REFUGE global features and predicted CDR, using the bundle's separate 224/256 preprocessing. Native REFUGE annotation masks are opened for morphometry evaluation only after all model predictions have been saved. All 1200 images are external to PAPILA; the three original REFUGE partitions are reported separately as well as pooled. REFUGE labels and masks are never used to update a model, scaler, calibrator, threshold or checkpoint selection.

The runner reports paired percentile bootstrap confidence intervals for AUC and differences against the retrained global head, plus fusion versus constant. PAPILA resamples whole patients, keeping their eyes together. REFUGE resamples images because patient grouping is unavailable. Degenerate draws with one class are excluded and counted. These intervals describe sampling uncertainty conditional on this training seed; they do not estimate variability across independently trained pipelines. Pooled REFUGE AUC also includes differences between its acquisition partitions; use per-partition results when interpreting transfer.

Raw per-image outputs and checkpoints stay in ignored `outputs/`. The shareable report and `results/frozen_ablation_seed42_20261015/summary.json` contain aggregate metrics only. The experiment saves protocol/code/data/checkpoint hashes for traceability.

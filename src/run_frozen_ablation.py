"""Source-only head ablation, followed by a frozen REFUGE evaluation.

Raw identifiers, checkpoints and predictions are saved under ignored outputs/.
REFUGE annotations never participate in fitting, calibration or threshold selection.
"""

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from scipy.stats import pearsonr, rankdata

from src.clinical_protocol import (
    PREPROCESS,
    ClinicalBundle,
    aligned_features,
    calibrated_probability,
    cpu_state,
    environment_info,
    sha256_file,
    validate_roles,
    write_json,
)
from src.clinical_training import (
    fit_fusion,
    head_inputs,
    image_loader,
    make_head,
    metrics,
    seed_run,
)
from src.evaluate_zero_shot_refuge import find_refuge_gt_mask, native_cdr
from src.train_segmenter import compute_predicted_cdr

MODES = ("global", "cdr", "global_constant", "global_cdr")


def score_head(artifact, features, cdr, device):
    normalized = torch.tensor(
        (np.asarray(cdr) - artifact["scaler"]["mean"]) / artifact["scaler"]["scale"],
        dtype=torch.float32,
    )[:, None]
    x = head_inputs(features.cpu(), normalized, artifact["mode"])
    head = make_head(x.shape[1], artifact["mode"]).to(device).eval()
    head.load_state_dict(artifact["head_state"])
    with torch.inference_mode():
        logits = head(x.to(device)).flatten().cpu().numpy()
    return pd.DataFrame(
        {
            "logit": logits,
            "prob_raw": expit(logits),
            "prob_calibrated": calibrated_probability(logits, artifact["calibrator"]),
            "threshold_applied": artifact["threshold"],
            "prediction_binary": (expit(logits) >= artifact["threshold"]).astype(int),
        }
    )


def auc(y, scores):
    positive = y == 1
    npos, nneg = positive.sum(), (~positive).sum()
    return float((rankdata(scores)[positive].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def paired_bootstrap(frame, predictions, replicates=2000, seed=42, cluster=None):
    """Paired percentile CIs; patient blocks on PAPILA, images on REFUGE."""
    y = frame.label.to_numpy()
    scores = {mode: pred.prob_raw.to_numpy() for mode, pred in predictions.items()}
    groups = (
        [
            np.asarray(indices)
            for indices in frame.reset_index(drop=True).groupby(cluster).indices.values()
        ]
        if cluster
        else None
    )
    rng, samples = np.random.default_rng(seed), []
    for _ in range(replicates):
        indices = (
            np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
            if groups
            else rng.integers(len(y), size=len(y))
        )
        if len(np.unique(y[indices])) < 2:
            continue
        samples.append([auc(y[indices], scores[mode][indices]) for mode in MODES])
    values = np.asarray(samples)
    baseline = MODES.index("global")
    result = {
        "method": "paired_percentile_bootstrap",
        "unit": cluster or "image",
        "requested_replicates": replicates,
        "valid_replicates": len(values),
        "seed": seed,
        "confidence": 0.95,
        "models": {},
    }
    for i, mode in enumerate(MODES):
        result["models"][mode] = {
            "auc_ci95": np.quantile(values[:, i], [0.025, 0.975]).tolist(),
            "delta_auc_vs_global": auc(y, scores[mode]) - auc(y, scores["global"]),
            "delta_auc_vs_global_ci95": np.quantile(
                values[:, i] - values[:, baseline], [0.025, 0.975]
            ).tolist(),
        }
    # This contrast exactly matches the fusion head's input dimension and initialization.
    fusion, constant = MODES.index("global_cdr"), MODES.index("global_constant")
    result["fusion_vs_constant"] = {
        "delta_auc": auc(y, scores["global_cdr"]) - auc(y, scores["global_constant"]),
        "ci95": np.quantile(values[:, fusion] - values[:, constant], [0.025, 0.975]).tolist(),
    }
    return result


def detailed_metrics(frame):
    values = metrics(frame)
    y, p = frame.label.to_numpy(), frame.prediction_binary.to_numpy()
    values.update(
        {
            "positives": int(y.sum()),
            "tp": int(((y == 1) & (p == 1)).sum()),
            "fn": int(((y == 1) & (p == 0)).sum()),
            "tn": int(((y == 0) & (p == 0)).sum()),
            "fp": int(((y == 0) & (p == 1)).sum()),
        }
    )
    return values


def summarize(frame, predictions, replicates, source=False):
    parts = (
        [("test", frame.index[frame.role == "test"]), ("val", frame.index[frame.role == "val"])]
        if source
        else [
            ("all", frame.index),
            *[(name, part.index) for name, part in frame.groupby("subfolder")],
        ]
    )
    result = {}
    for name, indices in parts:
        part = frame.loc[indices].reset_index(drop=True)
        scores = {
            mode: pred.loc[indices].reset_index(drop=True) for mode, pred in predictions.items()
        }
        result[name] = {
            "models": {
                mode: detailed_metrics(pd.concat([part[["label"]], pred], axis=1))
                for mode, pred in scores.items()
            },
            "paired_comparison": paired_bootstrap(
                part, scores, replicates, cluster="patient_id" if source else None
            ),
        }
    return result


@torch.inference_mode()
def refuge_features(bundle, frame, config, output):
    global_loader = image_loader(frame, "global", config)
    seg_loader = image_loader(frame, "segmenter", config)
    features, records = [], []
    for batch_index, (g, s) in enumerate(zip(global_loader, seg_loader)):
        if g["image_id"] != s["image_id"]:
            raise ValueError("REFUGE branch IDs differ")
        features.append(bundle.global_model.extract_features(g["image"].to(config["device"])).cpu())
        probs = torch.sigmoid(bundle.segmenter(s["image"].to(config["device"]))).cpu().numpy()
        for image_id, prob in zip(g["image_id"], probs):
            cdr, disc_h, cup_h = compute_predicted_cdr(prob[0] >= 0.5, prob[1] >= 0.5)
            records.append(
                {
                    "image_id": image_id,
                    "cdr_pred": cdr,
                    "disc_height_pred": disc_h,
                    "cup_height_pred": cup_h,
                }
            )
        if batch_index % 5 == 0:
            print(f"REFUGE inference {len(records)}/{len(frame)}", flush=True)
    cdr = pd.DataFrame(records)
    if cdr.image_id.tolist() != frame.image_id.tolist():
        raise ValueError("REFUGE features not aligned")
    features = torch.cat(features)
    torch.save(
        {"features": features, "image_ids": frame.image_id.tolist(), "preprocessing": PREPROCESS},
        output / "refuge_features.pt",
    )
    cdr.to_csv(output / "refuge_cdr.csv", index=False)
    return features, cdr


def run(args):
    started = time.monotonic()
    output, run_dir = args.output_dir, args.source_run
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Choose a new, empty ablation output directory")
    output.mkdir(parents=True, exist_ok=True)
    seed_run(42)
    torch.set_num_threads(args.threads)
    seed_dir = run_dir / "seed_42"
    bundle_path = seed_dir / "bundle.pt"
    bundle = ClinicalBundle.load(bundle_path, args.device)
    if bundle.payload["metadata"]["seed"] != 42:
        raise ValueError("This prespecified ablation requires seed 42")
    config = {
        **bundle.payload["metadata"]["config"],
        "device": args.device,
        "workers": args.workers,
        "threads": args.threads,
    }
    frame = pd.read_csv(run_dir / "roles.csv")
    validate_roles(frame)
    for role, record in bundle.payload["metadata"]["roles"].items():
        if set(frame.loc[frame.role == role, "image_id"]) != set(record["image_ids"]):
            raise ValueError("Source role IDs differ from frozen bundle")
    cdr = pd.read_csv(seed_dir / "cdr_predictions.csv")
    cdr = cdr.set_index("image_id").loc[frame.image_id].reset_index()
    if (cdr.loc[frame.role.to_numpy() == "train", "fold"] < 0).any() or (
        cdr.loc[frame.role.to_numpy() != "train", "fold"] != -1
    ).any():
        raise ValueError("Expected OOF training CDR and final-model non-training CDR")
    global_sha = sha256_file(seed_dir / "global.pt")
    if global_sha != bundle.payload["metadata"]["component_checkpoints"]["global"]["sha256"]:
        raise ValueError("Global checkpoint differs from frozen bundle")
    features = aligned_features(
        torch.load(seed_dir / "global_features.pt", weights_only=True), frame, global_sha
    )
    manifest_sha = sha256_file(args.manifest)
    protocol = {
        "seed": 42,
        "modes": list(MODES),
        "config": config,
        "preprocessing": PREPROCESS,
        "source_bundle_sha256": sha256_file(bundle_path),
        "source_roles_sha256": sha256_file(run_dir / "roles.csv"),
        "source_cdr_sha256": sha256_file(seed_dir / "cdr_predictions.csv"),
        "source_features_sha256": sha256_file(seed_dir / "global_features.pt"),
        "refuge_manifest_sha256": manifest_sha,
        "bootstrap_replicates": args.bootstrap,
        "selection": "40 epochs per new head; source val AUC, tie-break BCE; existing fusion reused",
        "calibration": "separate source calibration role; Platt logistic regression",
        "threshold": "source validation finite Youden threshold on raw probability",
        "cdr_head": "Dropout(0.2), Linear(1,1); no LayerNorm(1), which erases scalar input",
        "constant_control": "Global features plus zero standardized CDR; same architecture and initialization as fusion",
        "external_fit": False,
        "environment": environment_info(),
        "code_sha256": {
            str(p): sha256_file(p) for p in [Path(__file__), Path("src/clinical_training.py")]
        },
    }
    write_json(output / "protocol.json", protocol)
    artifacts, source_predictions = {}, {}
    for mode in MODES:
        if mode == "global_cdr":
            artifact = {
                "mode": mode,
                "head_state": bundle.payload["head_state"],
                "scaler": bundle.payload["scaler"],
                "calibrator": bundle.payload["calibrator"],
                "threshold": bundle.payload["threshold"]["value"],
                "evidence": torch.load(seed_dir / "head.pt", weights_only=True)["metadata"],
            }
        else:
            print(f"Fitting source-only ablation: {mode}", flush=True)
            head, scaler, calibrator, threshold, _, evidence = fit_fusion(
                frame, features, cdr, config, 42, mode=mode
            )
            artifact = {
                "mode": mode,
                "head_state": cpu_state(head),
                "scaler": scaler,
                "calibrator": calibrator,
                "threshold": threshold,
                "evidence": evidence,
            }
        artifact["source_bundle_sha256"] = protocol["source_bundle_sha256"]
        artifact_path = output / f"{mode}_head.pt"
        torch.save(artifact, artifact_path)
        reloaded = torch.load(artifact_path, weights_only=True)
        scores = score_head(reloaded, features, cdr.cdr_pred, args.device)
        source_predictions[mode] = scores
        pd.concat([frame, scores], axis=1).to_csv(
            output / f"papila_{mode}_predictions.csv", index=False
        )
        artifacts[mode] = reloaded
    original = (
        pd.read_csv(seed_dir / "predictions.csv")
        .set_index("image_id")
        .loc[frame.image_id]
        .reset_index()
    )
    replay = source_predictions["global_cdr"]
    np.testing.assert_allclose(replay.prob_raw, original.prob_raw, atol=1e-6, rtol=1e-6)
    np.testing.assert_array_equal(replay.prediction_binary, original.prediction_binary)
    frozen = {
        mode: {
            "checkpoint_sha256": sha256_file(output / f"{mode}_head.pt"),
            "threshold": artifacts[mode]["threshold"],
            "selected_epoch": artifacts[mode]["evidence"]["selected_epoch"],
            "trainable_parameters": sum(v.numel() for v in artifacts[mode]["head_state"].values()),
            "calibrator_coefficient": artifacts[mode]["calibrator"]["coefficient"],
            "calibrator_intercept": artifacts[mode]["calibrator"]["intercept"],
        }
        for mode in MODES
    }
    write_json(output / "source_models_frozen_before_refuge.json", frozen)
    source_summary = summarize(frame, source_predictions, args.bootstrap, source=True)
    write_json(output / "papila_metrics.json", source_summary)
    print("All source models/scalers/calibrators/thresholds frozen; starting REFUGE", flush=True)
    target = pd.read_csv(args.manifest).query("domain == 'REFUGE'").reset_index(drop=True)
    target["subfolder"] = target.image_path.map(lambda p: Path(p).parts[2])
    target["image_id"] = target.image_path.map(lambda p: Path(p).stem)
    target["path"] = target.image_path.map(lambda p: str(args.data_root / p))
    if len(target) != 1200 or target.image_id.duplicated().any():
        raise ValueError("Expected 1200 unique REFUGE images")
    if set(target.image_id) & set(frame.image_id):
        raise ValueError("Source/target image IDs overlap")
    target_features, target_cdr = refuge_features(bundle, target, config, output)
    target_predictions = {
        mode: score_head(artifact, target_features, target_cdr.cdr_pred, args.device)
        for mode, artifact in artifacts.items()
    }
    for mode, scores in target_predictions.items():
        pd.concat([target, target_cdr.drop(columns="image_id"), scores], axis=1).to_csv(
            output / f"refuge_{mode}_predictions.csv", index=False
        )
    # Predictions have been frozen on disk before annotations are opened.
    gt = []
    for i, row in target.iterrows():
        path = find_refuge_gt_mask(row, args.data_root)
        if path is None:
            raise ValueError(f"Missing native REFUGE mask: {row.image_id}")
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None or set(np.flatnonzero(np.bincount(mask.ravel(), minlength=256))) - {
            0,
            128,
            255,
        }:
            raise ValueError(f"Invalid native mask: {path}")
        gt.append(native_cdr(mask))
        if i % 200 == 0:
            print(f"REFUGE mask evaluation {i}/{len(target)}", flush=True)
    target["gt_cdr_native"] = gt
    target["cdr_pred"] = target_cdr.cdr_pred
    target.to_csv(output / "refuge_morphometry.csv", index=False)
    target_summary = summarize(target, target_predictions, args.bootstrap)
    for name, part in [("all", target), *target.groupby("subfolder")]:
        target_summary[name]["morphometry"] = {
            "n": len(part),
            "mae_native": float(np.abs(part.cdr_pred - part.gt_cdr_native).mean()),
            "pearson_r_native": float(pearsonr(part.cdr_pred, part.gt_cdr_native).statistic),
            "empty_disc_n": int((target_cdr.loc[part.index, "disc_height_pred"] == 0).sum()),
            "zero_cup_n": int((target_cdr.loc[part.index, "cup_height_pred"] == 0).sum()),
            "pred_mean": float(part.cdr_pred.mean()),
            "gt_mean": float(part.gt_cdr_native.mean()),
        }
    for mode in MODES:
        if frozen[mode]["checkpoint_sha256"] != sha256_file(output / f"{mode}_head.pt"):
            raise ValueError("A frozen source checkpoint changed during target evaluation")
    summary = {
        "protocol": protocol,
        "frozen_models": frozen,
        "papila": source_summary,
        "refuge": target_summary,
        "runtime_seconds": time.monotonic() - started,
        "source_fusion_replay_passed": True,
        "limitations": [
            "One fixed training seed; bootstrap CIs do not quantify training randomness",
            "PAPILA test contains only 13 positive images",
            "REFUGE bootstrap is image-level; patient grouping unavailable",
            "Source val metrics reflect model and threshold selection",
            "CDR-only uses scalar logistic head with two parameters",
        ],
    }
    write_json(output / "summary.json", summary)
    print(
        {
            "output": str(output),
            "seconds": summary["runtime_seconds"],
            "papila_test": source_summary["test"]["models"],
            "refuge_all": target_summary["all"]["models"],
        },
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/all_public.csv"))
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--bootstrap", type=int, default=2000)
    run(parser.parse_args())

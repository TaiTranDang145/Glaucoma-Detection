import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from src.clinical_protocol import cpu_state
from src.clinical_training import fit_fusion, head_inputs, make_head
from src.run_frozen_ablation import MODES, auc, paired_bootstrap, score_head


class FrozenAblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_cdr_scalar_retains_signal_and_global_controls_ignore_cdr(self):
        features = torch.arange(12.0, dtype=torch.float32).reshape(4, 3)
        cdr = torch.arange(4.0, dtype=torch.float32)[:, None]
        head = make_head(1, "cdr").eval()
        with torch.no_grad():
            head[1].weight.fill_(1.0)
            head[1].bias.zero_()
        torch.testing.assert_close(head(head_inputs(features, cdr, "cdr")), cdr)
        for mode in ["global", "global_constant"]:
            torch.testing.assert_close(
                head_inputs(features, cdr, mode), head_inputs(features, cdr + 5.0, mode)
            )
        self.assertEqual(
            head_inputs(features, cdr, "global_cdr").shape[1],
            head_inputs(features, cdr, "global_constant").shape[1],
        )

    def test_source_test_labels_do_not_affect_fitting_and_saved_heads_replay(self):
        rows = [
            {
                "image_id": f"{role}{i}",
                "patient_id": f"{role}{i}",
                "label": i % 2,
                "split": "train" if role == "calibration" else role,
                "role": role,
            }
            for role in ["train", "calibration", "val", "test"]
            for i in range(8)
        ]
        frame = pd.DataFrame(rows)
        features = torch.tensor(
            np.random.default_rng(3).normal(size=(len(frame), 4)), dtype=torch.float32
        )
        cdr = pd.DataFrame({"image_id": frame.image_id, "cdr_pred": 0.3 + 0.3 * frame.label})
        changed = frame.copy()
        changed.loc[changed.role == "test", "label"] = (
            1 - changed.loc[changed.role == "test", "label"]
        )
        config = {
            "device": "cpu",
            "batch_size": 4,
            "head_lr": 0.001,
            "head_epochs": 3,
            "weight_decay": 0.01,
        }
        for mode in MODES:
            with self.subTest(mode=mode), contextlib.redirect_stdout(io.StringIO()):
                first = fit_fusion(frame, features, cdr, config, 42, mode=mode)
                second = fit_fusion(changed, features, cdr, config, 42, mode=mode)
                for a, b in zip(first[0].parameters(), second[0].parameters()):
                    torch.testing.assert_close(a, b, atol=0, rtol=0)
                self.assertEqual(first[2], second[2])
                self.assertEqual(first[3], second[3])
                artifact = {
                    "mode": mode,
                    "head_state": cpu_state(first[0]),
                    "scaler": first[1],
                    "calibrator": first[2],
                    "threshold": first[3],
                }
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "head.pt"
                    torch.save(artifact, path)
                    replay = score_head(
                        torch.load(path, weights_only=True), features, cdr.cdr_pred, "cpu"
                    )
                np.testing.assert_allclose(replay.prob_raw, first[4].prob_raw, rtol=1e-6)
                np.testing.assert_allclose(
                    replay.prob_calibrated, first[4].prob_calibrated, rtol=1e-6
                )

    def test_paired_bootstrap_keeps_identical_models_identical_with_clusters_and_ties(self):
        frame = pd.DataFrame(
            {"label": [0, 0, 1, 1, 0, 0, 1, 1], "patient_id": np.repeat(np.arange(4), 2)}
        )
        scores = expit(np.array([1.0, 1.0, 2.0, 2.0, -1.0, 0.0, 0.0, 1.0]))
        self.assertAlmostEqual(
            auc(frame.label.to_numpy(), scores), roc_auc_score(frame.label, scores)
        )
        predictions = {mode: pd.DataFrame({"prob_raw": scores}) for mode in MODES}
        result = paired_bootstrap(frame, predictions, replicates=100, cluster="patient_id")
        self.assertLess(result["valid_replicates"], 100)
        for mode in MODES:
            self.assertEqual(result["models"][mode]["delta_auc_vs_global_ci95"], [0.0, 0.0])
        self.assertEqual(result["fusion_vs_constant"]["ci95"], [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()

"""Exercise target evaluation in both standalone source trees without model downloads."""

import json
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import pandas as pd


class TargetEvaluationTests(unittest.TestCase):
    def test_both_engines_evaluate_only_target_images_using_configured_loader(self):
        repository = Path(__file__).resolve().parents[1]
        script = textwrap.dedent("""
            import logging
            import sys
            import time
            from pathlib import Path

            import pandas as pd
            import torch
            from omegaconf import OmegaConf
            from PIL import Image

            sys.path.insert(0, sys.argv[1])
            from dinov2_engine import evaluate_target_checkpoint

            class TinyModel(torch.nn.Module):
                def forward(self, images):
                    assert images.shape == (1, 3, 32, 32), images.shape
                    return images.mean(dim=(1, 2, 3)).unsqueeze(1)

            output = Path(sys.argv[2])
            rows = [{"image_path": "missing-source.png", "domain": "SOURCE",
                     "label": 0, "patient_id": "source-patient"}]
            for label in (0, 1):
                name = f"target-{label}.png"
                Image.new("RGB", (20, 30), (255 * label,) * 3).save(output / name)
                rows.append({"image_path": name, "domain": "TARGET", "label": label,
                             "patient_id": f"target-patient-{label}"})
            config = OmegaConf.create({
                "dataset": {"image_size": 32},
                "training": {"batch_size": 1, "num_workers": 0},
                "evaluation": {"bootstrap_repetitions": 20, "bootstrap_fraction": 0.95},
            })
            context = {
                "cfg": config, "frame": pd.DataFrame(rows), "data_root": output,
                "device": torch.device("cpu"), "output_dir": output, "seed": 42,
                "mode": "ssd", "source_domains": ["SOURCE"], "target_domain": "TARGET",
                "best_epoch": 1, "best_loss": 0.5, "trainable_count": 0,
                "total_count": 0, "use_amp": False, "split_audit": {},
                "start_time": time.time(), "checkpoint_path": output / "selected.pt",
                "logger": logging.getLogger("test"), "max_samples_per_split": None,
            }
            evaluate_target_checkpoint(TinyModel(), context)
        """)
        for source in (repository / "src", repository / "kaggle_package" / "src"):
            with self.subTest(source=source), tempfile.TemporaryDirectory() as directory:
                result = subprocess.run(
                    [sys.executable, "-c", script, str(source), directory],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                metrics = json.loads((Path(directory) / "metrics.json").read_text())
                self.assertEqual(metrics["n_target"], 2)
                self.assertEqual(metrics["roc_auc"], 1.0)
                predictions = pd.read_csv(Path(directory) / "predictions.csv")
                self.assertEqual(predictions["dataset"].tolist(), ["TARGET", "TARGET"])
                self.assertEqual(predictions["label"].tolist(), [0, 1])
                self.assertEqual(
                    predictions["patient_id"].tolist(),
                    ["target-patient-0", "target-patient-1"],
                )


if __name__ == "__main__":
    unittest.main()

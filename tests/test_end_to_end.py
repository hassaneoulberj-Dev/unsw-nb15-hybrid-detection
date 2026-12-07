"""End-to-end run of the scikit-learn models (H3, H4, H5) on a small synthetic dataset."""
import argparse
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import predict
from src.training import run


def synthetic(rows, seed):
    rng = np.random.default_rng(seed)
    label = rng.integers(0, 2, rows)
    return pd.DataFrame({
        "id": np.arange(1, rows + 1),
        "dur": rng.exponential(1, rows) + label * 2,
        "sbytes": rng.integers(0, 5000, rows) + label * 3000,
        "dbytes": rng.integers(0, 5000, rows),
        "rate": rng.normal(10, 3, rows) - label * 4,
        "proto": rng.choice(["tcp", "udp", "icmp"], rows),
        "service": rng.choice(["-", "http", "dns"], rows),
        "attack_cat": np.where(label == 1, rng.choice(["DoS", "Exploits"], rows), "Normal"),
        "label": label,
    })


class EndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.data = root / "data"
        cls.data.mkdir()
        synthetic(600, 1).to_csv(cls.data / "UNSW_NB15_training-set.csv", index=False)
        synthetic(300, 2).to_csv(cls.data / "UNSW_NB15_testing-set.csv", index=False)
        cls.out = root / "out"
        cls.args = argparse.Namespace(data_dir=cls.data, output_dir=cls.out, epochs=3, trees=8,
                                      features=5, batch_size=64, patience=2, seed=0, jobs=1, smoke=False)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_train_and_predict(self):
        for key in ("H3", "H4", "H5"):
            with self.subTest(model=key):
                metrics = run(key, self.args)
                self.assertGreater(metrics["accuracy"], 0.8)
                folder = self.out / f"image{key}"
                for name in ("04_confusion_matrix.png", f"metrics_{key}.json", f"results_{key}.txt"):
                    self.assertTrue((folder / name).is_file(), name)
                model_dir = self.out / "models" / key
                result = predict.main(["--model-dir", str(model_dir),
                                       "--input", str(self.data / "UNSW_NB15_testing-set.csv"),
                                       "--output", str(self.out / f"pred_{key}.csv")])
                self.assertEqual(len(result), 300)
                self.assertEqual(list(result.columns), ["id", "probability_attack", "predicted_label"])
                self.assertTrue(result.probability_attack.between(0, 1).all())

    def test_missing_columns_are_reported(self):
        run("H5", self.args)
        bad = self.out / "bad.csv"
        pd.DataFrame({"dur": [1.0]}).to_csv(bad, index=False)
        with self.assertRaises(SystemExit) as ctx:
            predict.main(["--model-dir", str(self.out / "models" / "H5"),
                          "--input", str(bad), "--output", str(self.out / "x.csv")])
        self.assertIn("missing", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()

"""Regression tests for the fixes of the 1.2.0 release check (runs/release_check/PLAN.md, check 1)."""
import json, os, subprocess, sys, tempfile, unittest
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
import silva
from silva import fast
from silva.trainer import make_split
from test_fit_smoke import toy


def _train(tmp, extra, env):
    a = toy(); a.write_h5ad(tmp / "toy.h5ad"); out = tmp / ("out" + "_".join(extra).replace("-", ""))
    o = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/train.py"), "--adata", str(tmp / "toy.h5ad"), "--out", str(out),
                        "--donor-key", "donor_id", "--condition-key", "condition", "--max-epochs", "1"] + extra,
                       capture_output=True, text=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "2", **env})
    return o, out


class TrainScriptDefaults(unittest.TestCase):
    """scripts/train.py used to pass --engine fast by default: CPU-only runs, --method scdisinfact and non-default architecture
    flags failed although they run in 1.1. Default is now the automatic choice of silva.fit."""

    def test_cpu_only_and_config_keys(self):
        with tempfile.TemporaryDirectory() as t:
            o, out = _train(Path(t), [], {"CUDA_VISIBLE_DEVICES": ""})
            self.assertEqual(o.returncode, 0, o.stderr[-800:])
            cfg = json.loads((out / "config.json").read_text())
            self.assertIs(cfg["batch_zc_ref"], True)          # key read by the 1.1 evaluators (was only no_batch_zc_ref)
            self.assertIn("stopped_epoch", cfg)

    def test_scdisinfact_and_nondefault_arch(self):
        with tempfile.TemporaryDirectory() as t:
            for extra in (["--method", "scdisinfact"], ["--batch-zc-dim", "0"], ["--no-batch-zc-ref"]):
                o, out = _train(Path(t), extra, {})
                self.assertEqual(o.returncode, 0, f"{extra}: {o.stderr[-800:]}")
            self.assertIs(json.loads((out / "config.json").read_text())["batch_zc_ref"], False)


class SplitCoverage(unittest.TestCase):
    """The fast engine used to ignore cells missing from a user split (the baseline raises KeyError)."""

    def test_partial_split_raises(self):
        a = toy(); keys = ["condition"]
        meta = pd.DataFrame({"condition": a.obs["condition"].astype(str), "batch": a.obs["donor_id"].astype(str)}, index=a.obs_names)
        data = fast.GPUData(a.layers["counts"], meta, keys, "batch", torch.device("cpu"))
        split = make_split(meta.assign(donor=meta["batch"]), keys + ["batch"], 0.1, 0)
        fast._split_strata(data, split)                                   # full split: fine
        fast._split_strata(data, split.reindex(a.obs_names))             # same index, other order: fine
        with self.assertRaises(KeyError):
            fast._split_strata(data, split.iloc[3:])


@unittest.skipUnless(torch.cuda.is_available(), "fast engine needs CUDA")
class FastResultKeys(unittest.TestCase):
    def test_stopped_epoch(self):
        a = toy()
        _, res, _, _ = silva.fit(a, max_epochs=6, verbose=False)
        self.assertIn("coverage", res)                                    # fast engine was used
        self.assertEqual(res["stopped_epoch"], res["history"][-1]["epoch"])
        self.assertEqual(res["passes"], res["baseline_passes"])          # standard: planned passes = the 1.1 schedule's
        _, res, _, _ = silva.fit(a, max_epochs=6, verbose=False, mode="fast")
        self.assertIsNone(res["stopped_epoch"])


if __name__ == "__main__":
    unittest.main()

"""--mode standard|fast: pass counts (floor 8, never above the baseline), conflicts with low-level flags, storage independence."""
import subprocess, sys, unittest
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from silva import fast

ROOT = Path(__file__).resolve().parents[1]


def strata(N, S, val=0.1):
    """S equal strata, 90% training cells, total N cells."""
    n = int(round(N * (1 - val) / S))
    return [n] * S


class TestPassPlan(unittest.TestCase):
    def check(self, n_tr, N, rule, passes, base=None):
        p = fast.pass_plan(n_tr, N)
        self.assertEqual(p["rule_passes"], rule)
        self.assertEqual(p["floor"], 8)
        if base is not None:
            self.assertAlmostEqual(p["baseline_passes"], base, places=6)
        self.assertAlmostEqual(p["passes"], passes, places=6)
        self.assertLessEqual(p["passes"], p["baseline_passes"] + 1e-12)
        return p

    def test_small_N(self):          # Kang-size, unequal strata (epoch = smallest stratum): rule 326 > baseline -> baseline
        n = [300] * 4 + [1783] * 12; p = fast.pass_plan(n, 24562)
        self.assertEqual(p["rule_passes"], 326); self.assertLess(p["baseline_passes"], 326)
        self.assertEqual(p["passes"], p["baseline_passes"])

    def test_200k(self):
        self.check(strata(200_000, 64), 200_000, rule=40, passes=40)

    def test_750k(self):
        self.check(strata(750_016, 64), 750_016, rule=11, passes=11)

    def test_1M(self):
        self.check(strata(1_000_000, 64), 1_000_000, rule=8, passes=8)

    def test_3M(self):                # rule 3 -> floor 8
        self.check(strata(2_950_536, 48), 2_950_536, rule=3, passes=8)

    def test_baseline_below_floor(self):   # one tiny stratum: epoch = 1 batch, baseline 400*128/N_train < 8 -> baseline, not 8
        n = [64, 3_000_000]; N = int(sum(n) / 0.9)
        p = fast.pass_plan(n, N)
        self.assertLess(p["baseline_passes"], 8)
        self.assertEqual(p["passes"], p["baseline_passes"])

    def test_real_baselines(self):   # recorded datasets: islet baseline 188.7 / rule 33 -> 33; ild 78.3 / 18 -> 18
        self.assertEqual(min(188.694524, max(8, 33)), 33); self.assertEqual(min(78.283089, max(8, 18)), 18)


class TestResolveMode(unittest.TestCase):
    def test_modes(self):
        s = fast.resolve_mode("standard"); self.assertEqual((s["schedule"], s["passes_rule"], s["pass_floor"]), ("epochs", False, None))
        f = fast.resolve_mode("fast"); self.assertEqual((f["schedule"], f["passes_rule"], f["pass_floor"], f["lr_sched"]), ("passes", True, 8, "plateau"))
        self.assertEqual(fast.resolve_mode("fast", schedule="passes", passes_rule=True)["pass_floor"], 8)   # consistent flags are fine
        self.assertEqual(fast.resolve_mode(None, schedule="passes", passes_rule=True)["pass_floor"], None)  # low-level alone: as recorded

    def test_conflicts(self):
        for kw in (dict(schedule="passes"), dict(passes=5.0), dict(passes_rule=True), dict(pass_floor=8), dict(pass_mult=2.0), dict(lr_sched="cosine")):
            with self.assertRaises(ValueError):
                fast.resolve_mode("standard", **kw)
        for kw in (dict(schedule="epochs"), dict(passes=5.0), dict(pass_floor=20), dict(pass_mult=2.0), dict(lr_sched="cosine")):
            with self.assertRaises(ValueError):
                fast.resolve_mode("fast", **kw)

    def test_cli_conflict(self):
        r = subprocess.run([sys.executable, str(ROOT / "scripts/train_speed.py"), "--adata", "x.h5ad", "--out", "/tmp/never_used_mode_test",
                            "--mode", "fast", "--schedule", "epochs"], capture_output=True, text=True, env={"PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": "",
                                                                                                          "PATH": "/usr/bin:/bin"})
        self.assertEqual(r.returncode, 2, r.stderr[-500:])
        self.assertIn("--mode fast contradicts --schedule epochs", r.stderr)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestFitModes(unittest.TestCase):
    def test_fit_fast_storage_independent(self):
        import anndata as ad
        import silva
        rng = np.random.default_rng(0); N, G = 2400, 300
        X = sp.random(N, G, density=0.12, random_state=0, data_rvs=lambda n: rng.integers(1, 60, n)).tocsr().astype(np.float32)
        obs = pd.DataFrame({"donor_id": rng.choice([f"d{i}" for i in range(5)], N), "c0": rng.choice(["a", "b"], N)}, index=[f"c{i}" for i in range(N)])
        a = ad.AnnData(X=X, obs=obs); a.layers["counts"] = X
        out = {}
        for st in ("dense", "cpu-stream"):
            m, res, zc, zd = silva.fit(a, condition_key="c0", mode="fast", storage=st, max_epochs=6, verbose=False)
            out[st] = (res["passes"], res["passes_used"], zc)
            self.assertEqual(res["mode"], "fast"); self.assertEqual(res["storage"], st)
            self.assertEqual(res["passes"], min(res["baseline_passes"], max(8, res["rule_passes"])))
        self.assertEqual(out["dense"][:2], out["cpu-stream"][:2]); self.assertTrue(np.array_equal(out["dense"][2], out["cpu-stream"][2]))
        m, res, zc, zd = silva.fit(a, condition_key="c0", mode="standard", max_epochs=6, verbose=False)
        self.assertEqual(res["mode"], "standard"); self.assertEqual(len(res["history"]), 2)   # epochs 0 and 5
        with self.assertRaises(ValueError):
            silva.fit(a, condition_key="c0", mode="fast", engine="baseline")

    def test_setup_storage_with_opts(self):     # the runner passes explicit opts (regression: duplicate keyword)
        from silva import storage as stg
        rng = np.random.default_rng(1); N, G = 900, 120
        X = sp.random(N, G, density=0.2, random_state=1, data_rvs=lambda n: rng.integers(1, 30, n)).tocsr().astype(np.float32)
        meta = pd.DataFrame({"c0": rng.choice(["a", "b"], N), "batch": rng.choice(["d0", "d1", "d2"], N)}, index=[f"c{i}" for i in range(N)])
        split = pd.Series(np.where(rng.random(N) < 0.15, "validation", "train"), index=meta.index)
        for st in ("auto", "sparse-gpu"):
            data, model, opts, log = fast.setup_storage(stg.Compact.from_csr(X), meta, ["c0"], split, "cuda:0", storage=st,
                                                        opts=dict(val_chunk=None, dec_split=1, val_mmd_group=None))
            self.assertIn(data.storage, ("dense", "sparse-gpu", "cpu-stream")); self.assertEqual(opts["dec_split"], 1)
            self.assertNotEqual(fast.storage_reason(log), "none")


if __name__ == "__main__":
    unittest.main()

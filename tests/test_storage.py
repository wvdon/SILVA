"""Storage modes (silva/storage.py): batches, lib, scaler statistics, encoder input, a short training run and the embedding are
bit-identical across dense / sparse-gpu / cpu-stream."""
import unittest
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from silva import fast, storage as stg

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODES = ["dense", "sparse-gpu", "cpu-stream"]


def synth(N=3000, G=700, nd=5, seed=0, big=False, empty=False):
    rng = np.random.default_rng(seed)
    X = sp.random(N, G, density=0.12, random_state=seed, data_rvs=lambda n: rng.integers(1, 60, n)).tocsr().astype(np.float32)
    X[5, 3] = 0; X.eliminate_zeros()
    if big:
        X = X.tolil(); X[7, 11] = 70000; X[8, 2] = 123456; X = X.tocsr()
    X.indices = X.indices.astype(np.int32)
    meta = pd.DataFrame({"batch": rng.choice([f"d{i}" for i in range(nd)], N), "cond0": rng.choice(["a", "b"], N), "cond1": rng.choice(["x", "y", "z"], N)},
                        index=[f"c{i}" for i in range(N)])
    if empty:
        X = X.tolil(); X[10, :] = 0; X = X.tocsr()                  # one empty cell (rows only: lib 0 gives NaN in any mode)
    return X, meta


class TestStorage(unittest.TestCase):
    def build(self, X, meta, mode):
        return fast.GPUData(X, meta, ["cond0", "cond1"], "batch", DEV, chunk=1024, storage=mode)

    def test_kinds(self):
        X, _ = synth()
        c = stg.Compact.from_csr(X); self.assertEqual((c.col_kind, c.val_kind), ("u16", "u16"))
        Xb, _ = synth(big=True)
        c = stg.Compact.from_csr(Xb); self.assertEqual(c.val_kind, "i32")
        self.assertEqual(stg.Compact.from_csr(X * 0.5).val_kind, "f32")

    def check_modes(self, X, meta):
        ds = {m: self.build(X, meta, m) for m in MODES}
        rng = np.random.default_rng(1)
        ref = ds["dense"]
        for m in MODES[1:]:
            d = ds[m]
            self.assertTrue(torch.equal(ref.lib, d.lib), m)
            self.assertTrue(torch.equal(ref.mean64, d.mean64) and torch.equal(ref.scale64, d.scale64), m)
            for _ in range(5):
                ix = rng.choice(X.shape[0], 700, replace=False); ix[:3] = [10, 7, 8]
                it = torch.as_tensor(ix, device=DEV)
                a = ref.rows(it); b = d.rows(it, ix); b2 = d.rows(it)          # with and without the host index copy
                self.assertTrue(torch.equal(a, b) and torch.equal(a, b2), m)
                if m == "cpu-stream":
                    self.assertTrue(torch.equal(a, d.rows(it, ix, d.prefetch(ix))))
                self.assertTrue(torch.equal(ref.norm(it)[1], d.norm(it, ix)[1]), m)
        dense_np = X.toarray().astype(np.float32)
        self.assertTrue(np.array_equal(ref.rows(torch.arange(X.shape[0], device=DEV)).cpu().numpy(), dense_np))
        self.assertTrue(torch.equal(ref.lib, torch.as_tensor(dense_np, device=DEV).sum(1)))
        return ds

    def test_batches_identical(self):
        self.check_modes(*synth())

    def test_batches_identical_wide_values(self):
        self.check_modes(*synth(big=True))

    def test_empty_row(self):
        X, meta = synth(empty=True)
        ix = np.array([10, 3, 10, 0]); it = torch.as_tensor(ix, device=DEV)
        a = self.build(X, meta, "dense").rows(it)
        for m in MODES[1:]:
            d = self.build(X, meta, m)
            self.assertTrue(torch.equal(a, d.rows(it, ix)) and torch.equal(a, d.rows(it)), m)
            self.assertTrue(torch.equal(d.rows(it[:1], ix[:1]), torch.zeros(1, a.shape[1], device=DEV)))

    def test_repeat(self):
        X, meta = synth(N=500)
        c = stg.Compact.from_csr(X).repeat(3)
        Xr = sp.vstack([X] * 3).tocsr()
        d = fast.GPUData(c, pd.concat([meta] * 3).set_axis([f"r{i}" for i in range(1500)]), ["cond0", "cond1"], "batch", DEV, storage="sparse-gpu")
        ix = np.arange(1500)
        self.assertTrue(np.array_equal(d.rows(torch.as_tensor(ix, device=DEV), ix).cpu().numpy(), Xr.toarray().astype(np.float32)))

    def test_training_identical(self):
        X, meta = synth(N=2400, G=300)
        split = pd.Series(np.where(np.random.default_rng(3).random(len(meta)) < 0.15, "validation", "train"), index=meta.index)
        out = {}
        for m in MODES:
            for sched in ("epochs", "passes"):
                d = self.build(X, meta, m)
                model = fast.build_model(d, 0, DEV)
                r = fast.train_fast(model, d, split, max_epochs=6, eval_every=2, schedule=sched, passes=4, verbose=False)
                zc, zd = fast.embed_fast(model, d, chunk=700)
                out[m, sched] = (np.array([h["val_total"] for h in r["history"]]), zc, zd[0])
        for sched in ("epochs", "passes"):
            for m in MODES[1:]:
                a, b = out["dense", sched], out[m, sched]
                self.assertTrue(np.array_equal(a[0], b[0]), (m, sched, a[0], b[0]))
                self.assertTrue(np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2]), (m, sched))

    def test_probe_and_val_chunk(self):
        """the auto-mode memory probe leaves the run unchanged; chunked validation gives the same loss up to float rounding."""
        X, meta = synth(N=2400, G=300)
        split = pd.Series(np.where(np.random.default_rng(3).random(len(meta)) < 0.15, "validation", "train"), index=meta.index)
        runs = {}
        for probe in (False, True):
            d = self.build(X, meta, "sparse-gpu"); model = fast.build_model(d, 0, DEV)
            if probe:
                pr = fast.probe_memory(model, d, split); self.assertGreater(pr["train_peak"], 0); self.assertGreater(pr["val_peak"], 0)
            r = fast.train_fast(model, d, split, max_epochs=6, eval_every=2, verbose=False)
            runs[probe] = ([h["val_total"] for h in r["history"]], fast.embed_fast(model, d)[0])
        self.assertEqual(runs[False][0], runs[True][0]); self.assertTrue(np.array_equal(runs[False][1], runs[True][1]))
        d = self.build(X, meta, "cpu-stream"); model = fast.build_model(d, 0, DEV)
        a = fast.evaluate_once(model, d, split); b = fast.evaluate_once(model, d, split, val_chunk=37)
        self.assertLess(abs(a["recon_mean"] - b["recon_mean"]) / abs(a["recon_mean"]), 1e-5)

    def test_grouped_mmd(self):
        g = torch.Generator().manual_seed(0); S, m, d = 11, 40, 5
        lengths = np.random.default_rng(0).integers(10, m + 1, S); lay = fast.Layout(np.arange(S), lengths, DEV)
        x = torch.randn(int(lengths.sum()), d, generator=g, dtype=torch.float64).to(DEV).requires_grad_()
        a = fast.block_mmd(x, lay.pad, lay.mask.double(), lay.n.double(), 3)
        ga, = torch.autograd.grad(a, x)
        for grp in (1, 4, 16):
            b = fast.block_mmd(x, lay.pad, lay.mask.double(), lay.n.double(), 3, group=grp)
            gb, = torch.autograd.grad(b, x)
            self.assertLess(abs(float(a - b)) / abs(float(a)), 1e-12, grp)
            self.assertLess(float((ga - gb).abs().max() / ga.abs().max()), 1e-9, grp)   # same tolerance as test_fast (fp64 block vs loop)

    def test_split_step_gradients(self):
        """decoder split: gradients of both phases equal the unsplit gradients up to float rounding."""
        X, meta = synth(N=2400, G=300)
        split = pd.Series(np.where(np.random.default_rng(3).random(len(meta)) < 0.15, "validation", "train"), index=meta.index)
        d = self.build(X, meta, "sparse-gpu"); model = fast.build_model(d, 0, DEV); model.eval()     # eval: no dropout, same z both ways
        tr, va = fast._split_strata(d, split); S = len(tr)
        ixn = np.concatenate([t[:64] for t in tr]); idx = torch.as_tensor(ixn, device=DEV); lay = fast.Layout(np.arange(S), [min(64, len(t)) for t in tr], DEV)
        labs = [np.array([c[ix[0]] for ix in d.strata]) for c in d.cond_ids]; plan = fast.MMDPlan(model, labs, dtype=torch.float64)
        enc_d, enc_c = fast._phase_params(model); w = model.lambs; ct = d.rows(idx, ixn)
        model.reparametrize = lambda mu, logvar, clamp=0: mu                                           # deterministic z for the comparison
        for ph in (1, 2):
            fast._set_phase(enc_d, enc_c, ph); model.zero_grad(set_to_none=True)
            r = fast.fast_terms(model, plan, d, idx, lay, phase=ph, ct=ct)
            L = (r["recon"] + w["mmd_comm"] * r["mmd_c"] + w["kl_comm"] * r["kl_c"]) if ph == 1 else \
                (r["recon"] + w["mmd_diff"] * r["mmd_d"] + w["class"] * r["cls"] + w["kl_diff"] * r["kl_d"] + w["gl"] * r["gl"])
            L.backward(); g1 = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
            model.zero_grad(set_to_none=True)
            fast.split_phase_backward(model, plan, d, idx, lay, ph, ct, 3, w)
            g2 = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
            self.assertEqual(set(g1), set(g2), ph)
            for n in g1:
                den = float(g1[n].abs().max()) or 1.0
                rel = float((g1[n] - g2[n]).abs().max()) / den; self.worst = max(getattr(self, "worst", 0), rel)
                self.assertLess(rel, 2e-4, (ph, n))
        print("split: worst relative gradient difference", self.worst)


if __name__ == "__main__":
    unittest.main()

"""Equivalence tests of the fast engine (silva/fast.py) against the baseline code paths."""
import contextlib, io, unittest
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from torch.utils.data import default_collate

from silva._skeleton import loss_function as LF
from silva._skeleton.model import create_scdisinfact_dataset
from silva.model import SILVA
from silva import fast
from silva.trainer import loss_terms, _set_phase


def loop_mmd_any_dtype(xs, batch_ids, ref_batch):
    """Copy of loss_function.maximum_mean_discrepancy whose sigmas follow the input dtype (the original hard-codes
    float32 sigmas, so it cannot run in float64). Otherwise identical."""
    sig = torch.tensor(fast.SIGMAS, dtype=xs.dtype)

    def kern(x, y):
        d = ((x ** 2).sum(1).view(-1, 1) + (y ** 2).sum(1).view(1, -1) - 2.0 * x @ y.T).clamp_min(0)
        return torch.exp(-(1.0 / (2.0 * sig[:, None])).mm(d.reshape(1, -1))).sum(0)
    batches = torch.unique(batch_ids, sorted=True); nb = len(batches); cost = 0
    for b in batches:
        xb = xs[batch_ids == b]
        cost = cost + ((nb - 1) if b == ref_batch else 1) * kern(xb, xb).mean()
    xr = xs[batch_ids == ref_batch]
    for b in batches:
        if b != ref_batch:
            cost = cost - 2.0 * kern(xr, xs[batch_ids == b]).mean()
    return torch.sqrt(cost ** 2 + 1e-9)


def synthetic(nd=6, n=90, G=60, K=2, seed=0):
    rng = np.random.default_rng(seed)
    meta = pd.DataFrame({"batch": np.repeat([f"d{i}" for i in range(nd)], n)}, index=[f"c{i}" for i in range(nd * n)])
    keys = []
    for k in range(K):
        meta[f"cond{k}"] = np.repeat(rng.integers(0, 2 + k, nd).astype(str), n); keys.append(f"cond{k}")
    D = rng.poisson(rng.gamma(0.5, 2.0, (1, G)), (nd * n, G)).astype(np.float32)
    D[:, 0] += 1   # no empty cells
    return sp.csr_matrix(D), meta, keys


KW = dict(batch_size=64, interval=5, lr=5e-4, reg_mmd_comm=1e-4, reg_mmd_diff=1e-4, reg_gl=1, reg_class=1, reg_kl_comm=1e-5,
          reg_kl_diff=1e-2, dec_param="logmu", dec_hidden=256, dec_interaction=True, reg_sparse=1e-3, dec_detach_zc_in_H=True,
          dec_batch_zc_dim=8, dec_batch_zc_ref=True)


class TestBlockMMD(unittest.TestCase):
    def test_value_and_grad_fp64(self):
        torch.manual_seed(0)
        lengths = [64, 64, 17, 64, 40]
        sid = np.repeat(np.arange(len(lengths)), lengths)
        for ref in range(len(lengths)):
            x = (torch.randn(sum(lengths), 5, dtype=torch.float64) * 0.7).requires_grad_(True)
            a = loop_mmd_any_dtype(x, torch.as_tensor(sid), ref); ga, = torch.autograd.grad(a, x)
            lay = fast.Layout(np.arange(len(lengths)), lengths, "cpu")
            b = fast.block_mmd(x, lay.pad, lay.mask.double(), lay.n.double(), ref); gb, = torch.autograd.grad(b, x)
            self.assertLess(abs(float(a - b)) / abs(float(a)), 1e-10)
            self.assertLess(float((ga - gb).norm() / ga.norm()), 1e-9)

    def test_matches_original_fp32(self):
        torch.manual_seed(1); lengths = [64, 64, 64, 30]; sid = torch.as_tensor(np.repeat(np.arange(4), lengths))
        x = torch.randn(sum(lengths), 32)
        a = LF.maximum_mean_discrepancy(x, sid.float(), "cpu", ref_batch=2)
        lay = fast.Layout(np.arange(4), lengths, "cpu")
        b = fast.block_mmd(x, lay.pad, lay.mask, lay.n, 2)
        self.assertLess(abs(float(a - b)) / abs(float(a)), 1e-4)


class TestAgainstBaseline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        X, meta, keys = synthetic()
        cls.X, cls.meta, cls.keys = X, meta, keys
        with contextlib.redirect_stdout(io.StringIO()):
            cls.dd = create_scdisinfact_dataset(X, meta, condition_key=keys, batch_key="batch")
            cls.base = SILVA(data_dict=cls.dd, Ks=[32] + [2] * len(keys), seed=3, device=torch.device("cpu"), **KW)
        cls.data = fast.GPUData(X, meta, keys, "batch", torch.device("cpu"))
        cls.fm = fast.build_model(cls.data, 3, torch.device("cpu"), fused=False)

    def test_same_init(self):
        sb, sf = self.base.state_dict(), self.fm.state_dict()
        self.assertEqual(sb.keys(), sf.keys())
        for k in sb:
            self.assertTrue(torch.equal(sb[k], sf[k]), k)
        self.assertEqual(self.base.mmd_ref_comm, self.fm.mmd_ref_comm)
        self.assertEqual(self.base.mmd_ref_diff, self.fm.mmd_ref_diff)

    def test_normalised_input(self):
        base = torch.cat([d.counts_norm for d in self.dd["datasets"]])
        order = np.concatenate(self.data.strata)
        _, cn = self.data.norm(torch.as_tensor(order))
        self.assertLess(float((cn - base).abs().max()), 2e-5)
        self.assertTrue(torch.equal(self.data.X[torch.as_tensor(order)], torch.cat([d.counts for d in self.dd["datasets"]])))

    def test_phase_gradients(self):
        """eval mode (z = posterior mean, no dropout) so both paths see identical inputs; per-phase losses and gradients."""
        rng = np.random.default_rng(0)
        sel = [np.sort(rng.choice(len(ix), min(64, len(ix)), replace=False)) for ix in self.data.strata]
        batch = [default_collate([ds[i] for i in s]) for ds, s in zip(self.dd["datasets"], sel)]
        idx = torch.as_tensor(np.concatenate([ix[s] for ix, s in zip(self.data.strata, sel)]))
        lay = fast.Layout(np.arange(len(sel)), [len(s) for s in sel], "cpu")
        stratum_labels = [np.array([c[ix[0]] for ix in self.data.strata]) for c in self.data.cond_ids]
        plan = fast.MMDPlan(self.fm, stratum_labels)
        enc_d, enc_c = fast._phase_params(self.fm)
        w = self.base.lambs
        for m in (self.base, self.fm):
            m.eval()
        for phase in (1, 2):
            _set_phase(self.base, phase); self.base.opt.zero_grad()
            recon, klc, kld, mmc, mmd, cls, gl = loss_terms(self.base, batch)
            Lb = (recon + w["mmd_comm"] * mmc + w["kl_comm"] * klc) if phase == 1 else \
                (recon + w["mmd_diff"] * mmd + w["class"] * cls + w["kl_diff"] * kld + w["gl"] * gl)
            Lb.backward()
            fast._set_phase(enc_d, enc_c, phase); self.fm.zero_grad(set_to_none=True)
            r = fast.fast_terms(self.fm, plan, self.data, idx, lay, phase=phase)
            Lf = (r["recon"] + w["mmd_comm"] * r["mmd_c"] + w["kl_comm"] * r["kl_c"]) if phase == 1 else \
                (r["recon"] + w["mmd_diff"] * r["mmd_d"] + w["class"] * r["cls"] + w["kl_diff"] * r["kl_d"] + w["gl"] * r["gl"])
            Lf.backward()
            self.assertLess(abs(float(Lb - Lf)) / abs(float(Lb)), 1e-5, f"phase {phase} loss")
            nb_, nf_ = dict(self.base.named_parameters()), dict(self.fm.named_parameters())
            for k, pb in nb_.items():
                pf = nf_[k]
                self.assertEqual(pb.grad is None, pf.grad is None, f"phase {phase} grad presence {k}")
                if pb.grad is not None and pb.grad.norm() > 0:
                    rel = float((pb.grad - pf.grad).norm() / pb.grad.norm())
                    self.assertLess(rel, 1e-3, f"phase {phase} grad {k} rel {rel}")
            self.base.opt.zero_grad()


if __name__ == "__main__":
    unittest.main()

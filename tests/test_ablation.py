"""Ablation settings (silva.fit model options) in the fast engine: one training step against the original loop.

For every setting: both phases of one alternating step, loss and every parameter gradient of the fast engine against
silva.trainer.loss_terms (the original loop), in eval mode (z = posterior mean, so both paths see identical latents).
  * float64 on the CPU (dense storage): the whole model and data in float64; the original MMD hard-codes float32 sigmas, so it is
    replaced by an otherwise identical copy whose sigmas follow the input dtype, and nb_log_prob (which casts to float32) by the
    same formula without the cast. The encoder input is the fast engine's (float64) normalised counts for both paths (the
    normalisation itself is checked by test_fast.TestAgainstBaseline.test_normalised_input).
  * float32 on the GPU, every storage mode (dense, sparse-gpu, cpu-stream), original code unchanged.
Thresholds: loss relative difference < 1e-5, gradient relative difference (per parameter, L2) < 1e-3.

Run as a script to print the measured numbers: python tests/test_ablation.py --report out.json
"""
from __future__ import annotations

import contextlib, io, json, sys, unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch
from torch.utils.data import default_collate

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
import silva.model as smodel
from silva import fast, storage as stg
from silva._skeleton import loss_function as LF
from silva._skeleton.model import create_scdisinfact_dataset
from silva.model import SILVA
from silva.trainer import loss_terms, _set_phase
from test_fast import synthetic


def loop_mmd_any_dtype(xs, batch_ids, ref_batch):
    """loss_function.maximum_mean_discrepancy with sigmas in the input dtype and device (the original hard-codes float32 sigmas,
    so it cannot run in float64); otherwise the same loops and formula (as tests/test_fast.loop_mmd_any_dtype)."""
    sig = torch.tensor(fast.SIGMAS, dtype=xs.dtype, device=xs.device)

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

# the settings the ablation / sensitivity runs use (A1-A10, NM2, NM3) plus combinations around them
SETTINGS = {
    "default": {},
    "A1 batch_zc_dim=0": dict(batch_zc_dim=0),
    "batch_zc_dim=4": dict(batch_zc_dim=4),
    "batch_zc_dim=16": dict(batch_zc_dim=16),
    "A2 batch_zc_ref=False": dict(batch_zc_ref=False),
    "A3 reg_mmd_comm=0,reg_mmd_diff=0": dict(reg_mmd_comm=0.0, reg_mmd_diff=0.0),
    "reg_mmd_comm=0": dict(reg_mmd_comm=0.0),
    "reg_mmd_comm=1e-5": dict(reg_mmd_comm=1e-5),
    "reg_mmd_comm=1e-3": dict(reg_mmd_comm=1e-3),
    "A4 reg_kl_comm=0": dict(reg_kl_comm=0.0),
    "reg_kl_comm=1e-4": dict(reg_kl_comm=1e-4),
    "reg_kl_comm=1e-3": dict(reg_kl_comm=1e-3),
    "A5 reg_kl_diff=0": dict(reg_kl_diff=0.0),
    "A6 reg_class=0": dict(reg_class=0.0),
    "A7 detach_zc_in_H=False": dict(detach_zc_in_H=False),
    "A8 dec_type=joint": dict(dec_type="joint"),
    "joint, dec_hidden=0": dict(dec_type="joint", dec_hidden=0),
    "A9 dec_interaction=False": dict(dec_interaction=False),
    "A10 dec_hidden=0": dict(dec_hidden=0),
    "A10 dec_hidden=0,batch_zc_hidden=0": dict(dec_hidden=0, batch_zc_hidden=0),
    "batch_zc_hidden=0,batch_zc_ref=False": dict(batch_zc_hidden=0, batch_zc_ref=False),
    "zc_dim=16": dict(zc_dim=16),
    "zc_dim=64": dict(zc_dim=64),
    "zd_dim=4": dict(zd_dim=4),
    "NM3 spec_ref=True": dict(spec_ref=True),
    "spec_ref=True,label=1": dict(spec_ref=True, spec_ref_label=1),
    "spec_ref=True,dec_interaction=False": dict(spec_ref=True, dec_interaction=False),
}


def nb_any_dtype(counts, log_mu, log_theta):
    """silva.model.nb_log_prob without the float32 cast (same formula)."""
    log_theta_mu = torch.logaddexp(log_theta, log_mu)
    return (torch.lgamma(counts + log_theta.exp()) - torch.lgamma(log_theta.exp()) - torch.lgamma(counts + 1.0)
            + log_theta.exp() * (log_theta - log_theta_mu) + counts * (log_mu - log_theta_mu))


def _loss(w, phase, t):
    if phase == 1:
        return t["recon"] + w["mmd_comm"] * t["mmd_c"] + w["kl_comm"] * t["kl_c"]
    return t["recon"] + w["mmd_diff"] * t["mmd_d"] + w["class"] * t["cls"] + w["kl_diff"] * t["kl_d"] + w["gl"] * t["gl"]


def compare_step(arch: dict, dtype=torch.float64, device="cpu", storage="dense", seed=3, data=None):
    """loss and gradient relative differences (fast engine vs original loop) for both phases of one step."""
    device = torch.device(device)
    X, meta, keys = data or synthetic()
    with contextlib.redirect_stdout(io.StringIO()):
        dd = create_scdisinfact_dataset(X, meta, condition_key=keys, batch_key="batch")
        base = SILVA(data_dict=dd, seed=seed, device=device, **fast.model_kwargs(**arch, n_factors=len(keys)))
    gd = fast.GPUData(stg.Compact.from_csr(X), meta, keys, "batch", device, storage=storage)
    fm = fast.build_model(gd, seed, device, fused=False, arch=arch)
    same_init = all(torch.equal(a, b) for a, b in zip(base.state_dict().values(), fm.state_dict().values())) and \
        base.state_dict().keys() == fm.state_dict().keys()
    rng = np.random.default_rng(0)
    sel = [np.sort(rng.choice(len(ix), min(64, len(ix)), replace=False)) for ix in gd.strata]
    idx_np = np.concatenate([ix[s] for ix, s in zip(gd.strata, sel)]); idx = torch.as_tensor(idx_np, device=device)
    batch = [default_collate([ds[i] for i in s]) for ds, s in zip(dd["datasets"], sel)]
    patches = []
    if dtype == torch.float64:
        base.double(); fm.double()
        if gd.X is not None:
            gd.X = gd.X.double()
        else:                       # other storages: gather rows in float32 (exact integers), use them in float64
            rows = gd.rows
            gd.rows = lambda i, i_np=None, fut=None: rows(i, i_np, fut).double()
        gd.lib = gd.lib.double(); gd.sf = gd.lib / 100; gd.mean, gd.scale = gd.mean64, gd.scale64
        _, cn = gd.norm(idx, idx_np)
        o = 0
        for b in batch:             # both paths get the same (float64) encoder input
            n = len(b["counts"]); b["counts_norm"] = cn[o:o + n].cpu(); b["counts"] = b["counts"].double(); o += n
        patches = [mock.patch.object(LF, "maximum_mean_discrepancy", lambda xs, batch_ids, device, ref_batch=None:
                                     loop_mmd_any_dtype(xs, batch_ids, ref_batch)),
                   mock.patch.object(smodel, "nb_log_prob", nb_any_dtype), mock.patch.object(fast, "nb_log_prob", nb_any_dtype)]
    labels = [np.array([c[ix[0]] for ix in gd.strata]) for c in gd.cond_ids]
    plan = fast.MMDPlan(fm, labels, dtype=torch.float64)
    lay = fast.Layout(np.arange(len(sel)), [len(s) for s in sel], device)
    enc_d, enc_c = fast._phase_params(fm)
    w = base.lambs
    assert w == fm.lambs
    out = dict(same_init=bool(same_init))
    for m in (base, fm):
        m.eval()
    with contextlib.ExitStack() as st:
        for p in patches:
            st.enter_context(p)
        for phase in (1, 2):
            _set_phase(base, phase); base.zero_grad(set_to_none=True)
            recon, klc, kld, mmc, mmd, cls, gl = loss_terms(base, batch)
            Lb = _loss(w, phase, dict(recon=recon, kl_c=klc, kl_d=kld, mmd_c=mmc, mmd_d=mmd, cls=cls, gl=gl))
            Lb.backward()
            fast._set_phase(enc_d, enc_c, phase); fm.zero_grad(set_to_none=True)
            Lf = _loss(w, phase, fast.fast_terms(fm, plan, gd, idx, lay, phase=phase, idx_np=idx_np))
            Lf.backward()
            worst, worst_name, presence = 0.0, None, True
            nb_, nf_ = dict(base.named_parameters()), dict(fm.named_parameters())
            for k, pb in nb_.items():
                pf = nf_[k]
                gb = None if pb.grad is None else pb.grad.detach().double()
                gf = None if pf.grad is None else pf.grad.detach().double()
                if (gb is None) != (gf is None):
                    # a parameter with no gradient on one side must have a zero gradient on the other
                    g = gb if gb is not None else gf
                    if float(g.abs().max()) != 0.0:
                        presence = False
                    continue
                if gb is None:
                    continue
                nb = float(gb.norm())
                rel = float((gb - gf).norm() / nb) if nb > 0 else float(gf.norm())
                if rel > worst:
                    worst, worst_name = rel, k
            out[f"phase{phase}"] = dict(loss_base=float(Lb), loss_fast=float(Lf), loss_rel=abs(float(Lb - Lf)) / abs(float(Lb)),
                                        grad_rel_max=worst, grad_rel_max_param=worst_name, grad_presence_ok=presence)
    return out


def _check(tc, name, r):
    tc.assertTrue(r["same_init"], f"{name}: initial weights differ")
    for ph in ("phase1", "phase2"):
        tc.assertLess(r[ph]["loss_rel"], 1e-5, f"{name} {ph} loss {r[ph]}")
        tc.assertLess(r[ph]["grad_rel_max"], 1e-3, f"{name} {ph} grad {r[ph]}")
        tc.assertTrue(r[ph]["grad_presence_ok"], f"{name} {ph} gradient presence")


class TestAblationStepFP64(unittest.TestCase):
    def test_all_settings_cpu_fp64(self):
        for name, arch in SETTINGS.items():
            with self.subTest(name):
                _check(self, name, compare_step(arch, torch.float64, "cpu", "dense"))


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestAblationStepGPUStorages(unittest.TestCase):
    def test_all_settings_storages_fp64(self):
        for st in ("dense", "sparse-gpu", "cpu-stream"):
            for name, arch in SETTINGS.items():
                with self.subTest(f"{st} {name}"):
                    _check(self, name, compare_step(arch, torch.float64, "cuda:0", st))

    def test_all_settings_storages_fp32(self):
        """the original code path unchanged (float32)"""
        for st in ("dense", "sparse-gpu", "cpu-stream"):
            for name, arch in SETTINGS.items():
                with self.subTest(f"{st} {name}"):
                    _check(self, name, compare_step(arch, torch.float32, "cuda:0", st))


class TestDefaultsUnchanged(unittest.TestCase):
    def test_model_kwargs_defaults(self):
        """the silva.fit defaults build exactly the SILVA 1.1 constructor call of 1.2.0"""
        v120 = dict(batch_size=64, interval=5, lr=5e-4, reg_mmd_comm=1e-4, reg_mmd_diff=1e-4, reg_gl=1, reg_class=1, reg_kl_comm=1e-5,
                    reg_kl_diff=1e-2, dec_param="logmu", dec_hidden=256, dec_interaction=True, reg_sparse=1e-3, dec_detach_zc_in_H=True,
                    dec_batch_zc_dim=8, dec_batch_zc_ref=True)
        mk = fast.model_kwargs(n_factors=3)
        self.assertEqual(mk.pop("Ks"), [32, 2, 2, 2])
        extra = {k: mk.pop(k) for k in ("dec_batch_zc_hidden", "dec_type", "dec_spec_ref", "ref_label")}
        self.assertEqual(extra, dict(dec_batch_zc_hidden=64, dec_type="additive", dec_spec_ref=False, ref_label=0))
        self.assertEqual(mk, v120)
        import inspect, silva
        sig = inspect.signature(silva.fit).parameters
        for k, v in fast.ARCH_DEFAULTS.items():
            self.assertEqual(sig[k].default, v, k)

    def test_linear_donor_term(self):
        """batch_zc_hidden=0 with the donor contrast: the donor term does not depend on z_c"""
        torch.manual_seed(0)
        d = smodel.AdditiveDecoder(4, [2], 10, 3, hidden=0, batch_zc_dim=2, batch_zc_ref=True, batch_zc_hidden=0)
        torch.nn.init.normal_(d.batch_zmap[0].weight)
        b = torch.tensor([0, 1, 2, 1])
        t1 = d.eta_terms(torch.randn(4, 4), [torch.randn(4, 2)], b)["batch"]
        t2 = d.eta_terms(torch.randn(4, 4), [torch.randn(4, 2)], b)["batch"]
        self.assertTrue(torch.allclose(t1, t2))
        self.assertGreater(float(t1.abs().max()), 0)
        self.assertEqual(len(d.batch_zmap), 1)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestFitAllSettings(unittest.TestCase):
    """every setting through silva.fit in the fast engine: both modes x every storage (two condition factors), short runs"""

    def test_fit_modes_storages(self):
        import silva
        from test_fit_smoke import toy
        a = toy(n_per=40)
        for name, arch in SETTINGS.items():
            for mode in ("standard", "fast"):
                zs = {}
                for st in ("dense", "sparse-gpu", "cpu-stream"):
                    with self.subTest(f"{name} {mode} {st}"):
                        m, res, zc, zd = silva.fit(a, condition_key=["condition", "cell_type"], mode=mode, storage=st, max_epochs=6,
                                                   verbose=False, **arch)
                        self.assertIn("coverage", res)                       # fast engine
                        self.assertEqual(res["storage"], st)
                        self.assertTrue(np.isfinite(res["best_val_total"]))
                        self.assertTrue(all(np.isfinite(z).all() for z in [zc] + zd))
                        cfg = res["model_config"]
                        for k, v in {**fast.ARCH_DEFAULTS, **arch}.items():
                            self.assertEqual(cfg[k], v, k)
                        self.assertEqual(cfg["term_shares_defined"], arch.get("dec_type", "additive") == "additive")
                        self.assertEqual(type(m.Dec).__name__, "JointDecoder" if arch.get("dec_type") == "joint" else "AdditiveDecoder")
                        zs[st] = zc
                # storage never changes the numbers
                self.assertTrue(np.array_equal(zs["dense"], zs["sparse-gpu"]) and np.array_equal(zs["dense"], zs["cpu-stream"]), f"{name} {mode}")


@unittest.skipUnless(torch.cuda.is_available(), "train_speed.py and the fast engine need a GPU")
class TestScriptsRecordSettings(unittest.TestCase):
    """train.py and train_speed.py accept every flag and config.json rebuilds the model (strict state_dict load)"""

    FLAGS = [[], ["--batch-zc-dim", "0"], ["--no-batch-zc-ref"], ["--reg-mmd-comm", "0", "--reg-mmd-diff", "0"], ["--reg-kl-comm", "0"],
             ["--reg-kl-diff", "0"], ["--reg-class", "0"], ["--no-detach-zc-h"], ["--dec-type", "joint"], ["--no-dec-interaction"],
             ["--dec-hidden", "0", "--batch-zc-hidden", "0"], ["--zc-dim", "16", "--zd-dim", "4"], ["--spec-ref"]]

    def _run(self, script, extra, tmp, engine):
        """the script's main() in this process (a subprocess per run re-imports torch, which takes minutes on an NFS env)"""
        import importlib.util
        from test_fit_smoke import toy
        h5 = tmp / "toy.h5ad"
        if not h5.exists():
            toy(n_per=40).write_h5ad(h5)
        out = tmp / (script.split(".")[0] + engine + "_".join(extra).replace("-", ""))
        spec = importlib.util.spec_from_file_location("script_" + script.split(".")[0], ROOT / "scripts" / script)
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        argv = [script, "--adata", str(h5), "--out", str(out), "--donor-key", "donor_id", "--condition-key", "condition",
                "--max-epochs", "2", "--engine", engine] + extra
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            mod.main()
        return json.loads((out / "config.json").read_text()), out

    def _rebuild(self, cfg, out):
        import anndata as ad
        a = ad.read_h5ad(cfg["adata"])
        meta = pd.DataFrame({"condition": a.obs["condition"].astype(str).to_numpy(), "batch": a.obs["donor_id"].astype(str).to_numpy()},
                            index=a.obs_names)
        gd = fast.GPUData(a.layers["counts"], meta, ["condition"], "batch", torch.device("cpu"))
        mc = cfg["model_config"]
        m = fast.build_model(gd, 0, torch.device("cpu"), fused=False, arch={k: mc[k] for k in fast.ARCH_DEFAULTS})
        m.load_state_dict(torch.load(out / "model.pt", map_location="cpu", weights_only=True), strict=True)
        from silva.anchored import decoder_from_checkpoint
        if mc["dec_type"] == "joint":
            with self.assertRaises(ValueError):
                decoder_from_checkpoint(out / "model.pt", config=out / "config.json")
        else:   # the evaluators' rebuild from model.pt + config.json gives the trained decoder's terms exactly
            dec, _ = decoder_from_checkpoint(out / "model.pt", config=out / "config.json")
            g = torch.Generator().manual_seed(0); n = 7
            zc = torch.randn(n, mc["zc_dim"], generator=g); zd = [torch.randn(n, mc["zd_dim"], generator=g)]
            b = torch.tensor([0, 1, 2, 0, 1, 2, 0]); m.eval()
            with torch.no_grad():
                t1 = m.Dec.eta_terms(zc, zd, b, z_ref=m.z_ref(n)); t2 = dec.eta_terms(zc, zd, b, z_ref=m.z_ref(n))
            for k in t1:
                self.assertTrue(torch.equal(t1[k], t2[k]), k)
        return m

    def test_train_and_train_speed(self):
        import tempfile
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            # original loop (CPU runs of train.py are covered by test_release_fixes) and the fast engine, both scripts
            scripts = [("train.py", "baseline"), ("train.py", "fast"), ("train_speed.py", "baseline"), ("train_speed.py", "fast")]
            for script, engine in scripts:
                for extra in self.FLAGS:
                    with self.subTest(f"{script} {engine} {extra}"):
                        cfg, out = self._run(script, extra, t, engine)
                        mc = cfg["model_config"]
                        self.assertEqual(set(fast.ARCH_DEFAULTS) - set(mc), set())
                        self.assertEqual(cfg["batch_zc_ref"], "--no-batch-zc-ref" not in extra)
                        if "--dec-type" in extra:
                            self.assertFalse(mc["term_shares_defined"]); self.assertIn("term_note", mc)
                        self._rebuild(cfg, out)


def report(path):
    rows = {}
    runs = [("cpu", "dense", torch.float64)]
    if torch.cuda.is_available():
        runs += [("cuda:0", st, dt) for dt in (torch.float64, torch.float32) for st in ("dense", "sparse-gpu", "cpu-stream")]
    for dev, st, dt in runs:
        for name, arch in SETTINGS.items():
            r = compare_step(arch, dt, dev, st)
            key = f"{dev}|{st}|{str(dt).split('.')[-1]}|{name}"
            rows[key] = r
            print(key, "init", r["same_init"], " ".join(f"{ph}: loss {r[ph]['loss_rel']:.2e} grad {r[ph]['grad_rel_max']:.2e}"
                                                      for ph in ("phase1", "phase2")), flush=True)
    summ = {}
    for key, r in rows.items():
        dev, st, dt, _ = key.split("|")
        s = summ.setdefault(f"{dev}|{st}|{dt}", dict(loss_rel_max=0.0, grad_rel_max=0.0, all_same_init=True, n=0))
        s["n"] += 1; s["all_same_init"] &= r["same_init"]
        s["loss_rel_max"] = max(s["loss_rel_max"], r["phase1"]["loss_rel"], r["phase2"]["loss_rel"])
        s["grad_rel_max"] = max(s["grad_rel_max"], r["phase1"]["grad_rel_max"], r["phase2"]["grad_rel_max"])
    Path(path).write_text(json.dumps(dict(torch=torch.__version__, summary=summ, rows=rows), indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--report":
        report(sys.argv[2])
    else:
        unittest.main()

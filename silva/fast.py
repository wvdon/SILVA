"""Fast training engine for SILVA 1.1 (same model, same parameters, same loss formula).

Engineering changes against silva.trainer / silva._skeleton (P1):
  * counts live on the GPU as one dense float32 matrix; minibatches are index gathers; the encoder input
    log1p(counts / (lib/100)) standardised with the scaler statistics is computed on the fly (no stored counts_norm,
    no N x G size-factor matrix, no per-stratum copies);
  * block MMD, computed in float64: in float32 the gradient of this MMD (19 kernels down to sigma=1e-6) is dominated by rounding
    noise on the within-block diagonal (fp32 error 6x (original loop) to 10x (block) the true gradient norm at islet latent scale),
    and the block version's different noise changed training on islet; float64 removes the noise and reproduces the baseline
    trajectory (runs/diag/ablate_islet.py). The scDisInFact MMD (sum of 19 Gaussian kernels, within-stratum blocks and reference-vs-stratum blocks)
    computed from a padded [strata, m, d] tensor in O(S) kernel blocks instead of a Python loop with one sync per call;
  * each alternating phase computes only the loss terms it uses (phase 1: NB, KL_c, MMD_c; phase 2: NB, KL_d, MMD_d,
    classifier, group lasso) -- gradients are unchanged;
  * no host syncs inside a step (no .item(), no any() on GPU tensors, eps drawn on the GPU);
  * Adam(fused=True).
The sampler keeps the baseline distribution: every epoch one random permutation per stratum, consecutive chunks of
`batch_size`, epoch length = min over strata of ceil(n_train/batch_size) (the zip truncation of the baseline).

P2 options (schedule="passes"): a fixed budget of full-data passes, per-stratum cyclic permutations (every training
cell is used; asserted), and step-based evaluation / patience / LR decay that keep the baseline's fractions of the run.
"""
from __future__ import annotations

import json
import math
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from torch.utils.data import Dataset

from .model import SILVA, nb_log_prob
from . import storage as stg
from ._skeleton import loss_function as loss_func

SIGMAS = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 5, 10, 15, 20, 25, 30, 35, 100, 1e3, 1e4, 1e5, 1e6]


# ----------------------------------------------------------------------------------------------------------- data
class _LightDataset(Dataset):
    """Stands in for scdisinfact_dataset during model construction: same attributes, no count tensors.
    `counts` is a meta tensor (shape only), so model construction consumes the same RNG as the baseline."""

    def __init__(self, n, G, diff_labels, batch_id, mmd_batch_id):
        self.counts = torch.empty((n, G), device="meta")
        self.diff_labels = [torch.as_tensor(d, dtype=torch.long) for d in diff_labels]
        self.batch_id = torch.as_tensor(batch_id, dtype=torch.float32)
        self.mmd_batch_id = torch.as_tensor(mmd_batch_id, dtype=torch.float32)

    def __len__(self):
        return self.counts.shape[0]

    def __getitem__(self, idx):  # pragma: no cover - never iterated
        raise RuntimeError("light dataset holds no counts")


class GPUData:
    """All cells on the GPU, grouped by stratum (batch x condition combination, same ids as create_scdisinfact_dataset)."""

    def __init__(self, counts, meta: pd.DataFrame, condition_key: list[str], batch_key: str,
                 device, chunk: int = 8192, timer=None, storage: str = "dense", cpu_workers: int = 2):
        """counts: scipy CSR or storage.Compact. storage: dense | sparse-gpu | cpu-stream (auto is resolved by the caller)."""
        t0 = time.time()
        if isinstance(counts, stg.Compact):
            comp = counts
        else:
            comp = stg.Compact.from_csr(counts)
        del counts
        N, G = comp.N, comp.G
        self.storage, self.compact = storage, comp
        self.N, self.G, self.device = N, G, device
        # stratum ids exactly as create_scdisinfact_dataset: factorize('_'.join(batch, conditions...)), sorted
        joined = meta[batch_key].astype(str)
        for c in condition_key:
            joined = joined + "_" + meta[c].astype(str)
        sid, snames = pd.factorize(joined.to_numpy(), sort=True)
        cond_ids, cond_names = [], []
        for c in condition_key:
            ci, cn = pd.factorize(meta[c].to_numpy(), sort=True); cond_ids.append(ci); cond_names.append(cn)
        bid, bnames = pd.factorize(meta[batch_key].to_numpy(), sort=True)
        self.stratum_id, self.cond_ids, self.batch_id = sid, cond_ids, bid
        self.matching_dict = {"cond_names": cond_names, "batch_name": bnames, "batch_cond_names": snames}
        self.obs_names = meta.index
        self.strata = [np.where(sid == s)[0] for s in range(len(snames))]   # cell positions (meta order) per stratum
        self.X = self.sgpu = self.cpus = None
        if storage == "dense":      # dense counts on the GPU, chunk by chunk (no host dense copy)
            self.X = torch.empty((N, G), dtype=torch.float32, device=device)
            for lo in range(0, N, chunk):
                hi = min(lo + chunk, N)
                crow, col, val = comp.row_slice_csr(lo, hi)
                self.X[lo:hi] = torch.sparse_csr_tensor(torch.as_tensor(crow), torch.as_tensor(col), torch.as_tensor(val),
                                                        size=(hi - lo, G)).to(device).to_dense()
        elif storage == "sparse-gpu":
            self.sgpu = stg.SparseGPU(comp, device)
        elif storage == "cpu-stream":
            self.cpus = stg.CPUStream(comp, device, workers=cpu_workers)
        else:
            raise ValueError(f"storage {storage!r}")
        self.storage_bytes_gpu = (N * G * 4) if storage == "dense" else (self.sgpu.bytes() if self.sgpu else 0)
        lib64 = comp.lib()
        if comp.val_kind != stg.F32 and lib64.max() < 2 ** 24:
            self.lib = torch.as_tensor(lib64.astype(np.float32), device=device)   # integer row sums < 2^24: equal to the fp32 dense sum
        elif storage == "dense":
            self.lib = self.X.sum(1)
        else:
            raise ValueError("non-integer counts or row sums >= 2^24: lib is defined as the fp32 dense row sum; use storage=dense")
        self.sf = self.lib / 100                                         # baseline size factor (lib/100, fp32)
        # StandardScaler statistics of log1p(counts/sf), float64 accumulation, two passes (as sklearn)
        s1 = torch.zeros(G, dtype=torch.float64, device=device)
        for lo in range(0, N, chunk):
            s1 += torch.log1p(self.chunk_rows(lo, min(lo + chunk, N)) / self.sf[lo:lo + chunk, None]).double().sum(0)
        mean = s1 / N
        s2 = torch.zeros(G, dtype=torch.float64, device=device)
        for lo in range(0, N, chunk):
            s2 += ((torch.log1p(self.chunk_rows(lo, min(lo + chunk, N)) / self.sf[lo:lo + chunk, None]).double() - mean) ** 2).sum(0)
        var = s2 / N
        scale = torch.sqrt(var)
        eps = torch.finfo(torch.float64).eps
        const = var <= (N * eps * var + (N * mean * eps) ** 2)              # sklearn _is_constant_feature
        scale = torch.where(const | (scale < 10 * eps), torch.ones_like(scale), scale)
        self.mean64, self.scale64 = mean, scale
        self.mean, self.scale = mean.float(), scale.float()
        # per-cell metadata on the GPU
        self.bid_t = torch.as_tensor(bid, dtype=torch.float32, device=device)
        self.sid_t = torch.as_tensor(sid, dtype=torch.float32, device=device)
        self.dl_t = [torch.as_tensor(c, dtype=torch.long, device=device) for c in cond_ids]
        self.seconds = time.time() - t0

    def rows(self, idx, idx_np=None, fut=None):
        """dense float32 counts [len(idx), G] of cells idx (GPU index tensor; idx_np = the same indices on the host, optional)."""
        if self.X is not None:
            return self.X[idx]
        if self.sgpu is not None:
            return self.sgpu.rows(idx, idx_np)
        return self.cpus.rows(idx, idx_np, fut)

    def chunk_rows(self, lo, hi):
        if self.X is not None:
            return self.X[lo:hi]
        ix = np.arange(lo, hi)
        return self.rows(torch.as_tensor(ix, device=self.device), ix)

    def prefetch(self, idx_np):
        """cpu-stream: start gathering a future batch in the background (returns a future); other modes: None."""
        return self.cpus.prefetch(idx_np) if self.cpus is not None else None

    def norm(self, idx, idx_np=None, ct=None, fut=None):
        """encoder input for cells idx (same formula as create_scdisinfact_dataset + StandardScaler.transform)."""
        if ct is None:
            ct = self.rows(idx, idx_np, fut)
        cn = (torch.log1p(ct / self.sf[idx, None]) - self.mean) / self.scale
        return ct, cn

    def light_datadict(self):
        ds = [_LightDataset(len(ix), self.G, [c[ix] for c in self.cond_ids], self.batch_id[ix], self.stratum_id[ix])
              for ix in self.strata]
        meta_cells = [pd.DataFrame(index=self.obs_names[ix]) for ix in self.strata]
        return {"datasets": ds, "meta_cells": meta_cells, "matching_dict": self.matching_dict, "scaler": None}


# -------------------------------------------------------------------------------------------------------- block MMD
def _kern_sum(d2, sig):
    """sum over sigmas of exp(-d2 / (2 sigma)) (same as _gaussian_kernel_matrix)."""
    beta = 1.0 / (2.0 * sig)
    return torch.exp(-(d2.unsqueeze(-1) * beta)).sum(-1)


class Layout:
    """Block structure of a minibatch: rows of stratum k occupy a contiguous range. Precomputed on the CPU."""

    def __init__(self, strata_ids, lengths, device):
        lengths = np.asarray(lengths, dtype=np.int64)
        off = np.concatenate([[0], np.cumsum(lengths)[:-1]])
        m = int(lengths.max())
        pad = np.zeros((len(lengths), m), dtype=np.int64); mask = np.zeros((len(lengths), m), dtype=np.float32)
        for i, (o, L) in enumerate(zip(off, lengths)):
            pad[i, :L] = np.arange(o, o + L); mask[i, :L] = 1
        self.strata_ids = np.asarray(strata_ids)
        self.pos = {int(s): i for i, s in enumerate(self.strata_ids)}
        self.pad = torch.as_tensor(pad, device=device)
        self.mask = torch.as_tensor(mask, device=device)
        self.n = torch.as_tensor(lengths.astype(np.float32), device=device)
        self.lengths = lengths
        self.sub = {}

    def subset(self, rows):
        key = tuple(rows)
        if key not in self.sub:
            r = torch.as_tensor(np.asarray(rows), device=self.pad.device)
            self.sub[key] = (self.pad[r], self.mask[r], self.n[r])
        return self.sub[key]


def block_mmd(x, pad, mask, n, ref_pos: int, sig=None, group: int | None = None):
    """Value of loss_function.maximum_mean_discrepancy for blocks pad/mask (all blocks non-empty), ref block ref_pos.
    group: compute the per-block kernel sums `group` blocks at a time (same per-block formula; memory [group, m, m, 19] instead of
    [nb, m, m, 19]); None = all blocks at once (default, used in every run unless the memory budget requires it)."""
    if sig is None:
        sig = torch.tensor(SIGMAS, device=x.device, dtype=x.dtype)
    if group is not None and group < pad.shape[0]:
        return _block_mmd_grouped(x, pad, mask, n, ref_pos, sig, group)
    X = x[pad]                                                    # [nb, m, d]
    sq = (X ** 2).sum(-1)                                         # [nb, m]
    d2 = (sq[:, :, None] + sq[:, None, :] - 2.0 * torch.bmm(X, X.transpose(1, 2))).clamp_min(0.0)
    mm = mask[:, :, None] * mask[:, None, :]
    within = (_kern_sum(d2, sig) * mm).sum((1, 2)) / (n * n)      # mean kernel inside each block
    Xr, sr, mr = X[ref_pos], sq[ref_pos], mask[ref_pos]
    d2c = (sr[None, :, None] + sq[:, None, :] - 2.0 * torch.matmul(Xr[None], X.transpose(1, 2))).clamp_min(0.0)
    cross = (_kern_sum(d2c, sig) * (mr[None, :, None] * mask[:, None, :])).sum((1, 2)) / (n[ref_pos] * n)
    nb = pad.shape[0]
    w = torch.ones(nb, device=x.device, dtype=x.dtype); w[ref_pos] = nb - 1
    cost = (w * within).sum() - 2.0 * (cross.sum() - cross[ref_pos])
    return torch.sqrt(cost ** 2 + 1e-9)


def _block_mmd_grouped(x, pad, mask, n, ref_pos, sig, group):
    X = x[pad]; sq = (X ** 2).sum(-1)
    Xr, sr, mr = X[ref_pos], sq[ref_pos], mask[ref_pos]
    within, cross = [], []
    for g0 in range(0, pad.shape[0], group):
        Xg, sg, mg, ng = X[g0:g0 + group], sq[g0:g0 + group], mask[g0:g0 + group], n[g0:g0 + group]
        d2 = (sg[:, :, None] + sg[:, None, :] - 2.0 * torch.bmm(Xg, Xg.transpose(1, 2))).clamp_min(0.0)
        within.append((_kern_sum(d2, sig) * (mg[:, :, None] * mg[:, None, :])).sum((1, 2)) / (ng * ng)); del d2
        d2c = (sr[None, :, None] + sg[:, None, :] - 2.0 * torch.matmul(Xr[None], Xg.transpose(1, 2))).clamp_min(0.0)
        cross.append((_kern_sum(d2c, sig) * (mr[None, :, None] * mg[:, None, :])).sum((1, 2)) / (n[ref_pos] * ng)); del d2c
    within, cross = torch.cat(within), torch.cat(cross)
    nb = pad.shape[0]
    w = torch.ones(nb, device=x.device, dtype=x.dtype); w[ref_pos] = nb - 1
    cost = (w * within).sum() - 2.0 * (cross.sum() - cross[ref_pos])
    return torch.sqrt(cost ** 2 + 1e-9)


class MMDPlan:
    """Per model: which strata enter MMD_c and each MMD_d (factor k, label l), and their reference strata."""

    def __init__(self, model, stratum_labels, dtype=torch.float32, val_group: int | None = None):   # stratum_labels[k][s] = label of factor k in stratum s
        self.model = model; self.stratum_labels = stratum_labels; self.dtype = dtype
        self.val_group = val_group; self.group = None      # group is set to val_group during validation only

    def comm(self, layout: Layout, mu_c):
        pad, mask, n = layout.pad, layout.mask, layout.n
        dt = self.dtype
        return block_mmd(mu_c.to(dt), pad, mask.to(dt), n.to(dt), layout.pos[self.model.mmd_ref_comm], group=self.group).float()

    def diff(self, layout: Layout, mu_d):
        tot = 0
        for k in range(self.model.n_diff_factors):
            lab = self.stratum_labels[k][layout.strata_ids]
            for l in self.model.uniq_diff_labels[k]:
                rows = np.where(lab == l)[0]
                if not len(rows):
                    continue
                ref = self.model.mmd_ref_diff[k][l]
                pad, mask, n = layout.subset(rows)
                ref_pos = int(np.where(layout.strata_ids[rows] == ref)[0][0])
                dt = self.dtype
                tot = tot + block_mmd(mu_d[k].to(dt), pad, mask.to(dt), n.to(dt), ref_pos, group=self.group).float()
        return tot


# ------------------------------------------------------------------------------------------------------- loss/step
def _reparam_gpu(self, mu, logvar, clamp=0):
    std = logvar.mul(0.5).exp_()
    if clamp > 0:
        std = torch.clamp(std, min=clamp)
    return torch.randn_like(std).mul(std).add_(mu)


def _val_chunked(model, data: GPUData, idx, idx_np, val_chunk: int):
    """validation only (no gradients): encoder, decoder and NB over cell chunks; returns the inference dict of all cells and the NB
    mean. Same formula as the unchunked path (per-cell network in eval mode, NB mean = total sum / (cells x genes)); used only when
    the memory budget requires it (the last bits may differ from the unchunked GEMMs)."""
    parts, tot = [], 0.0
    for lo in range(0, len(idx), val_chunk):
        ix = idx[lo:lo + val_chunk]; ixn = None if idx_np is None else idx_np[lo:lo + val_chunk]
        ct, cn = data.norm(ix, ixn)
        bid = data.bid_t[ix][:, None]
        di = model.inference(counts=cn, batch_ids=bid, print_stat=False)
        o = model.Dec(di["z_c"], di["z_d"], bid, z_ref=model.z_ref(len(ix)))
        tot = tot + nb_log_prob(ct, data.lib[ix][:, None].clamp_min(1.0).log() + o["log_term"], model.Dec.log_theta).sum()
        parts.append({k: di[k] for k in ("z_c", "mu_c", "logvar_c", "z_d", "mu_d", "logvar_d")})
    cat = lambda k: torch.cat([p[k] for p in parts])
    catl = lambda k: [torch.cat([p[k][j] for p in parts]) for j in range(len(parts[0][k]))]
    di = {"z_c": cat("z_c"), "mu_c": cat("mu_c"), "logvar_c": cat("logvar_c"), "z_d": catl("z_d"), "mu_d": catl("mu_d"), "logvar_d": catl("logvar_d")}
    return di, -tot / (len(idx) * data.G)


def fast_terms(model, plan: MMDPlan, data: GPUData, idx, layout: Layout, phase=None, dec_chunk: int = 8192, ct=None, idx_np=None,
               val_chunk: int | None = None):
    """Loss terms of SILVA.loss for cells idx. phase 1 -> (recon, KL_c, MMD_c); 2 -> (recon, KL_d, MMD_d, cls, gl);
    None -> all seven terms (validation). ct: the batch's dense counts if already gathered (the same for both phases)."""
    bid = data.bid_t[idx][:, None]
    dl = [d[idx] for d in data.dl_t]
    if phase is None and val_chunk is not None and len(idx) > val_chunk:
        di, recon = _val_chunked(model, data, idx, idx_np, val_chunk)
        res = {"recon": recon}
        return _rest_terms(model, plan, di, dl, layout, phase, res)
    ct, cn = data.norm(idx, idx_np, ct)
    di = model.inference(counts=cn, batch_ids=bid, print_stat=False)
    library = data.lib[idx][:, None].clamp_min(1.0)
    if phase is None and len(idx) > dec_chunk:   # validation: decoder + NB in cell chunks (same mean, less memory)
        tot = 0.0
        for lo in range(0, len(idx), dec_chunk):
            sl = slice(lo, lo + dec_chunk)
            o = model.Dec(di["z_c"][sl], [z[sl] for z in di["z_d"]], bid[sl], z_ref=model.z_ref(ct[sl].shape[0]))
            tot = tot + nb_log_prob(ct[sl], library[sl].log() + o["log_term"], model.Dec.log_theta).sum()
        recon = -tot / (ct.shape[0] * ct.shape[1])
    else:
        out = model.Dec(di["z_c"], di["z_d"], bid, z_ref=model.z_ref(ct.shape[0]))
        recon = -nb_log_prob(ct, library.log() + out["log_term"], model.Dec.log_theta).mean()
    res = {"recon": recon}
    return _rest_terms(model, plan, di, dl, layout, phase, res)


def _rest_terms(model, plan, di, dl, layout, phase, res):
    plan.group = plan.val_group if phase is None else None
    try:
        return _rest_terms_(model, plan, di, dl, layout, phase, res)
    finally:
        plan.group = None


def _rest_terms_(model, plan, di, dl, layout, phase, res):
    if phase in (None, 1):
        res["kl_c"] = torch.mean(-0.5 * torch.sum(1 + di["logvar_c"] - di["mu_c"] ** 2 - di["logvar_c"].exp(), dim=1), dim=0)
        # a term whose weight is exactly 0 is not computed (0 x a finite value adds nothing to the loss or any gradient)
        res["mmd_c"] = plan.comm(layout, di["mu_c"]) if model.lambs["mmd_comm"] != 0 else di["mu_c"].new_zeros(())
    if phase in (None, 2):
        ce = torch.nn.CrossEntropyLoss(reduction="mean")
        kld = 0; cls = 0; gl = 0
        for k in range(model.n_diff_factors):
            pm = model.diff_prior_means[k][dl[k], :]; plv = model.diff_prior_logvars[k][dl[k], :]
            kld = kld + torch.mean(-0.5 * torch.sum(1 + di["logvar_d"][k] - plv - (di["logvar_d"][k].exp()
                                                    + (di["mu_d"][k] - pm) ** 2) / plv.exp(), dim=1), dim=0)
            cls = cls + ce(input=model.classifiers[k](di["z_d"][k]), target=dl[k])
            gl = gl + loss_func.grouplasso(model.Enc_ds[k].fc.fc_layers[0][0].weight, alpha=0.1)
            if hasattr(model.Dec, "spec_maps"):   # as SILVA.loss: the joint control decoder has no H output layer to penalise
                sm = model.Dec.spec_maps[k]
                gl = gl + model.reg_sparse * (sm[-1].weight if isinstance(sm, torch.nn.Sequential) else sm.weight).abs().mean()
        res.update(kl_d=kld, mmd_d=plan.diff(layout, di["mu_d"]) if model.lambs["mmd_diff"] != 0 else di["mu_c"].new_zeros(()), cls=cls, gl=gl)
    return res


def split_phase_backward(model, plan: MMDPlan, data: GPUData, idx, layout: Layout, phase: int, ct, k: int, w: dict):
    """Exact split of one training phase (gradients mathematically identical to the unsplit step): encoder, KL, MMD, classifier and
    group lasso on the whole batch; decoder + NB over k row chunks. The decoder is evaluated on detached copies of z; each chunk's
    share of the NB mean (sum / (B x G)) is back-propagated (decoder gradients accumulate, dL/dz collected), then the encoder receives
    dL/dz through sum(z * dL/dz) together with the other terms. The decoder is per cell (no cross-cell operation), so the chunks are
    independent. Used only when the memory budget requires it."""
    bid = data.bid_t[idx][:, None]; dl = [d[idx] for d in data.dl_t]
    _, cn = data.norm(idx, None, ct)
    di = model.inference(counts=cn, batch_ids=bid, print_stat=False)
    zc = di["z_c"].detach().requires_grad_(); zd = [z.detach().requires_grad_() for z in di["z_d"]]
    library = data.lib[idx][:, None].clamp_min(1.0).log()
    B, G = ct.shape; step = int(math.ceil(B / k)); tot = torch.zeros((), device=ct.device)
    for lo in range(0, B, step):
        sl = slice(lo, lo + step)
        out = model.Dec(zc[sl], [z[sl] for z in zd], bid[sl], z_ref=model.z_ref(zc[sl].shape[0]))
        part = -nb_log_prob(ct[sl], library[sl] + out["log_term"], model.Dec.log_theta).sum() / (B * G)
        part.backward(); tot = tot + part.detach(); del out, part
    r = _rest_terms(model, plan, di, dl, layout, phase, {"recon": tot})
    if phase == 1:
        rest = w["mmd_comm"] * r["mmd_c"] + w["kl_comm"] * r["kl_c"]
    else:
        rest = w["mmd_diff"] * r["mmd_d"] + w["class"] * r["cls"] + w["kl_diff"] * r["kl_d"] + w["gl"] * r["gl"]
    sur = rest
    if di["z_c"].requires_grad and zc.grad is not None:
        sur = sur + (di["z_c"] * zc.grad).sum()
    for j, z in enumerate(di["z_d"]):
        if z.requires_grad and zd[j].grad is not None:
            sur = sur + (z * zd[j].grad).sum()
    sur.backward()
    return r


def _phase_params(model):
    enc_d = [p for k in range(model.n_diff_factors) for p in list(model.Enc_ds[k].parameters()) + list(model.classifiers[k].parameters())]
    return enc_d, list(model.Enc_c.parameters())


def _set_phase(enc_d, enc_c, phase):
    for p in enc_d:
        p.requires_grad_(phase == 2)
    for p in enc_c:
        p.requires_grad_(phase == 1)


# --------------------------------------------------------------------------------------------------------- trainer
# SILVA 1.1 model settings (silva.fit names) and their defaults; every one is accepted by the fast engine (see build_model)
ARCH_DEFAULTS = dict(zc_dim=32, zd_dim=2, dec_hidden=256, reg_kl_comm=1e-5, reg_kl_diff=1e-2, reg_mmd_comm=1e-4, reg_mmd_diff=1e-4,
                     reg_class=1.0, detach_zc_in_H=True, batch_zc_dim=8, batch_zc_ref=True, batch_zc_hidden=64, dec_type="additive",
                     dec_interaction=True, spec_ref=False, spec_ref_label=0)


def model_kwargs(zc_dim=32, zd_dim=2, dec_hidden=256, reg_kl_comm=1e-5, reg_kl_diff=1e-2, reg_mmd_comm=1e-4, reg_mmd_diff=1e-4,
                 reg_class=1.0, detach_zc_in_H=True, batch_zc_dim=8, batch_zc_ref=True, batch_zc_hidden=64, dec_type="additive",
                 dec_interaction=True, spec_ref=False, spec_ref_label=0, n_factors=1):
    """SILVA constructor arguments for the silva.fit settings (shared by both engines, so they build the same model)."""
    return dict(Ks=[zc_dim] + [zd_dim] * n_factors, batch_size=64, interval=5, lr=5e-4, reg_mmd_comm=reg_mmd_comm,
                reg_mmd_diff=reg_mmd_diff, reg_gl=1, reg_class=reg_class, reg_kl_comm=reg_kl_comm, reg_kl_diff=reg_kl_diff,
                dec_param="logmu", dec_hidden=dec_hidden, dec_interaction=dec_interaction, reg_sparse=1e-3,
                dec_detach_zc_in_H=detach_zc_in_H, dec_batch_zc_dim=batch_zc_dim, dec_batch_zc_ref=batch_zc_ref,
                dec_batch_zc_hidden=batch_zc_hidden, dec_type=dec_type, dec_spec_ref=spec_ref, ref_label=spec_ref_label)


def build_model(data: GPUData, seed: int, device, fused=True, arch: dict | None = None, **kw):
    """arch: silva.fit model settings (keys of ARCH_DEFAULTS); missing keys take the SILVA 1.1 defaults."""
    dd = data.light_datadict()
    K = len(data.cond_ids)
    arch = dict(arch or {})
    for k in ("zc_dim", "zd_dim", "dec_hidden"):   # older call style: build_model(data, seed, dev, zc_dim=..)
        if k in kw:
            arch[k] = kw.pop(k)
    bad = set(arch) - set(ARCH_DEFAULTS)
    if bad:
        raise TypeError(f"unknown model settings {sorted(bad)}")
    m = SILVA(data_dict=dd, seed=seed, device=device, **model_kwargs(**arch, n_factors=K), **kw)
    if fused:
        m.opt = torch.optim.Adam(m.parameters(), lr=m.lr, fused=True)
    m.reparametrize = types.MethodType(_reparam_gpu, m)
    return m


def _split_strata(data: GPUData, split: pd.Series):
    missing = ~pd.Index(data.obs_names).isin(split.index)
    if missing.any():   # as the baseline (split.loc raises KeyError): never drop cells silently
        raise KeyError(f"{int(missing.sum())} cells are not in the split index, e.g. {list(pd.Index(data.obs_names)[missing][:5])}")
    lab = split.reindex(data.obs_names).to_numpy()
    tr, va = [], []
    for ix in data.strata:
        l = lab[ix]
        ti, vi = ix[l == "train"], ix[l == "validation"]
        if not len(ti) or not len(vi):
            raise ValueError("every donor x condition stratum needs training and validation cells")
        tr.append(ti); va.append(vi)
    return tr, va


def train_fast(model, data: GPUData, split: pd.Series, max_epochs: int = 400, patience: int = 8, eval_every: int = 5,
               schedule: str = "epochs", passes: float | None = None, lr_sched: str = "plateau",
               max_batches: int | None = None, out: Path | None = None, verbose: bool = True, seed: int = 0,
               step_times: list | None = None, mmd_fp64: bool = True, val_chunk: int | None = None, prefetch: int = 3,
               dec_split: int = 1, val_mmd_group: int | None = None) -> dict:
    """schedule="epochs": the baseline schedule (max_epochs, eval every `eval_every` epochs, patience in evaluations,
    LR x0.6 after 3 evaluations without improvement), baseline sampler distribution.
    schedule="passes": `passes` full passes over the training cells, per-stratum cyclic permutations, evaluation every
    total_steps/80 steps (the baseline evaluates 80 times in 400 epochs), patience and LR decay in evaluations as before.
    lr_sched="cosine" (passes only): LR follows a cosine from 5e-4 to 1e-5 over the budget instead of plateau decay."""
    dev = data.device
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    gen = torch.Generator(device=dev); gen.manual_seed(seed)
    tr, va = _split_strata(data, split)
    S = len(tr); bs = model.batch_size
    tr_t = [torch.as_tensor(t, device=dev) for t in tr]
    n_tr = np.array([len(t) for t in tr]); N_train = int(n_tr.sum())
    stratum_labels = [np.array([c[ix[0]] for ix in data.strata]) for c in data.cond_ids]
    plan = MMDPlan(model, stratum_labels, dtype=torch.float64 if mmd_fp64 else torch.float32, val_group=val_mmd_group)
    enc_d, enc_c = _phase_params(model)
    w = model.lambs
    layouts = {}

    def layout_for(lengths):
        key = tuple(int(x) for x in lengths)
        if key not in layouts:
            layouts[key] = Layout(np.arange(S), lengths, dev)
        return layouts[key]

    # validation batches exactly as the baseline: zip of per-stratum DataLoaders (batch 512, no shuffle)
    nvb = min(math.ceil(len(v) / 512) for v in va)
    val_batches = []
    for j in range(nvb):
        parts = [v[j * 512:(j + 1) * 512] for v in va]
        ix = np.concatenate(parts)
        val_batches.append((torch.as_tensor(ix, device=dev), layout_for([len(p) for p in parts]), ix))
    val_layouts = [l for _, l, _ in val_batches]
    layouts.clear()

    def do_step(idx, layout, idx_np=None, fut=None):
        ct = data.rows(idx, idx_np, fut)            # gathered once, used by both phases (same values as gathering twice)
        if dec_split > 1:                           # exact split (memory), see split_phase_backward
            for ph in (1, 2):
                _set_phase(enc_d, enc_c, ph); model.opt.zero_grad()
                r = split_phase_backward(model, plan, data, idx, layout, ph, ct, dec_split, w)
                model.opt.step(); model.opt.zero_grad()
            return r["recon"].detach()
        _set_phase(enc_d, enc_c, 1)
        model.opt.zero_grad()
        r = fast_terms(model, plan, data, idx, layout, phase=1, ct=ct)
        (r["recon"] + w["mmd_comm"] * r["mmd_c"] + w["kl_comm"] * r["kl_c"]).backward()
        model.opt.step(); model.opt.zero_grad()
        _set_phase(enc_d, enc_c, 2)
        r2 = fast_terms(model, plan, data, idx, layout, phase=2, ct=ct)
        (r2["recon"] + w["mmd_diff"] * r2["mmd_d"] + w["class"] * r2["cls"] + w["kl_diff"] * r2["kl_d"] + w["gl"] * r2["gl"]).backward()
        model.opt.step(); model.opt.zero_grad()
        return r2["recon"].detach()

    def evaluate():
        model.eval()
        with torch.no_grad():
            vt = [fast_terms(model, plan, data, idx, lay, phase=None, idx_np=ixn, val_chunk=val_chunk) for idx, lay, ixn in val_batches]
            keys = ["recon", "kl_c", "kl_d", "mmd_c", "mmd_d", "cls", "gl"]
            T = torch.stack([torch.stack([torch.as_tensor(t[k], device=dev, dtype=torch.float32) for k in keys]) for t in vt]).cpu().numpy()
        model.train()
        wts = np.array([1, w["kl_comm"], w["kl_diff"], w["mmd_comm"], w["mmd_diff"], w["class"], w["gl"]])
        tot = float(np.mean((T * wts).sum(1)))
        terms = dict(zip(["nb", "kl_c", "kl_d", "mmd_c", "mmd_d", "cls", "gl"], [round(float(x), 4) for x in (T * wts).mean(0)]))
        return tot, terms

    best, best_state, best_epoch, bad, lr_bad, updates = float("inf"), None, None, 0, 0, 0
    history = []; batches = 0; stop = False; cells_seen = 0
    recon_acc = torch.zeros((), device=dev); n_acc = 0
    used = torch.zeros(data.N, dtype=torch.int32, device=dev)

    def handle_eval(ep_or_step, unit):
        nonlocal best, best_state, best_epoch, bad, lr_bad, recon_acc, n_acc, stop
        v, vterms = evaluate()
        if not np.isfinite(v):
            if best_state is None:
                raise ValueError("non-finite validation loss before any finite checkpoint")
            print(json.dumps({unit: ep_or_step, "event": "non-finite validation loss; stopping at best", "best": best_epoch}), flush=True)
            stop = True; return
        history.append({unit: ep_or_step, "optimizer_updates": updates, "batches": batches,
                        "train_nb": float(recon_acc) / max(n_acc, 1), "val_total": v,
                        "lr": model.opt.param_groups[0]["lr"], "val_terms": vterms, "time": time.time() - t_start})
        recon_acc = torch.zeros((), device=dev); n_acc = 0
        if verbose:
            print(json.dumps(history[-1]), flush=True)
        if v < best - 1e-4:
            best, best_epoch, bad, lr_bad = v, ep_or_step, 0, 0
            best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
        else:
            bad += 1; lr_bad += 1
            if lr_sched == "plateau" and lr_bad >= 3:
                for pg in model.opt.param_groups:
                    pg["lr"] = max(pg["lr"] * 0.6, 1e-6)
                lr_bad = 0
        if out is not None:
            (out / "history.json").write_text(json.dumps(history, indent=2))
        if bad >= patience:
            stop = True

    model.train()
    t_start = time.time()
    tr_np = [np.asarray(t) for t in tr]
    la = prefetch if data.cpus is not None else 0       # lookahead only where a batch is gathered on the CPU

    def host(ps):
        # host copies of a set of permutations, one device->host copy for all of them
        c = torch.cat(ps).cpu().numpy(); out = []; o = 0
        for p in ps:
            out.append(c[o:o + len(p)]); o += len(p)
        return out

    def epoch_steps():
        steps_per_epoch = int(min(math.ceil(n / bs) for n in n_tr))
        for epoch in range(max_epochs):
            perms = [tr_t[t][torch.randperm(len(tr_t[t]), device=dev, generator=gen)] for t in range(S)]
            pn = host(perms)
            for j in range(steps_per_epoch):
                lengths = [min(bs, n - j * bs) for n in n_tr]
                idx = torch.cat([p[j * bs:(j + 1) * bs] for p in perms])
                idx_np = np.concatenate([p[j * bs:(j + 1) * bs] for p in pn])
                yield epoch, j == steps_per_epoch - 1, idx, idx_np, lengths

    def pass_steps(lengths):
        perms = [tr_t[t][torch.randperm(len(tr_t[t]), device=dev, generator=gen)] for t in range(S)]
        pn = host(perms); ptr = [0] * S
        while True:
            parts, parts_np = [], []
            for s_ in range(S):
                L = lengths[s_]; p0 = ptr[s_]
                if p0 + L <= n_tr[s_]:
                    parts.append(perms[s_][p0:p0 + L]); parts_np.append(pn[s_][p0:p0 + L]); ptr[s_] = p0 + L
                else:                                    # wrap: rest of this permutation + head of a fresh one
                    rest, rest_np = perms[s_][p0:], pn[s_][p0:]
                    perms[s_] = tr_t[s_][torch.randperm(int(n_tr[s_]), device=dev, generator=gen)]
                    pn[s_] = perms[s_].cpu().numpy()
                    k = L - len(rest); parts.append(torch.cat([rest, perms[s_][:k]])); parts_np.append(np.concatenate([rest_np, pn[s_][:k]])); ptr[s_] = k
            yield torch.cat(parts), np.concatenate(parts_np)

    def lookahead(it):
        """yield items of it together with a prefetch future for the batch (cpu-stream), keeping `la` batches in flight."""
        from collections import deque
        q = deque()
        for item in it:
            q.append((item, data.prefetch(item[-2] if isinstance(item[-1], list) else item[-1])))
            if len(q) > la:
                yield q.popleft()
        while q:
            yield q.popleft()

    if schedule == "epochs":
        steps_per_epoch = int(min(math.ceil(n / bs) for n in n_tr))
        it = epoch_steps() if la == 0 else lookahead(epoch_steps())
        for item in it:
            (epoch, last, idx, idx_np, lengths), fut = (item, None) if la == 0 else item
            rec = do_step(idx, layout_for(lengths), idx_np, fut); updates += 2; batches += 1; cells_seen += int(sum(lengths))
            recon_acc = recon_acc + rec; n_acc += 1
            used.index_add_(0, idx, torch.ones_like(idx, dtype=torch.int32))
            if step_times is not None:
                torch.cuda.synchronize(); step_times.append(time.time())
            if max_batches is not None and batches >= max_batches:
                break
            if last and (epoch % eval_every == 0 or epoch == max_epochs - 1):
                handle_eval(epoch, "epoch")
                if stop:
                    break
        total_steps = steps_per_epoch * max_epochs
    else:
        assert passes is not None
        per_step = int(sum(min(bs, n) for n in n_tr))
        total_steps = int(math.ceil(passes * N_train / per_step))
        eval_steps = max(1, int(round(total_steps / 80)))
        lengths = [min(bs, n) for n in n_tr]
        lay = layout_for(lengths)
        lr0, lr_min = model.opt.param_groups[0]["lr"], 1e-5
        it = pass_steps(lengths) if la == 0 else lookahead(pass_steps(lengths))
        for step in range(total_steps):
            item = next(it)
            (idx, idx_np), fut = (item, None) if la == 0 else item
            if lr_sched == "cosine":
                lr = lr_min + 0.5 * (lr0 - lr_min) * (1 + math.cos(math.pi * step / total_steps))
                for pg in model.opt.param_groups:
                    pg["lr"] = lr
            rec = do_step(idx, lay, idx_np, fut); updates += 2; batches += 1; cells_seen += int(sum(lengths))
            recon_acc = recon_acc + rec; n_acc += 1
            used.index_add_(0, idx, torch.ones_like(idx, dtype=torch.int32))
            if step_times is not None:
                torch.cuda.synchronize(); step_times.append(time.time())
            if max_batches is not None and batches >= max_batches:
                break
            if (step + 1) % eval_steps == 0 or step == total_steps - 1:
                handle_eval(step + 1, "step")
                if stop:
                    break
    if best_state is None:     # profiling runs (max_batches) may end before an evaluation
        best_state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    tr_all = torch.as_tensor(np.concatenate(tr), device=dev)
    u = used[tr_all]
    coverage = dict(train_cells=int(len(tr_all)), train_cells_used=int((u > 0).sum()), min_uses=int(u.min()),
                    max_uses=int(u.max()), mean_uses=float(u.float().mean()),
                    val_cells_used=int((used[torch.as_tensor(np.concatenate(va), device=dev)] > 0).sum()))
    return dict(best_epoch=best_epoch, best_val_total=best, stopped=history[-1].get("epoch", history[-1].get("step")) if history else None,
                optimizer_updates=updates, batches=batches, total_steps_planned=total_steps, cells_seen=cells_seen,
                full_data_passes=cells_seen / N_train, history=history,
                best_state=best_state, coverage=coverage, n_train=N_train, strata=S,
                cells_per_epoch_baseline=int(sum(min(n, int(min(math.ceil(x / bs) for x in n_tr)) * bs) for n in n_tr)))


@torch.no_grad()
def embed_fast(model, data: GPUData, chunk: int = 4096):
    model.eval()
    zc, zd = [], [[] for _ in range(model.n_diff_factors)]
    for lo in range(0, data.N, chunk):
        ixn = np.arange(lo, min(lo + chunk, data.N)); idx = torch.as_tensor(ixn, device=data.device)
        _, cn = data.norm(idx, ixn)
        di = model.inference(cn, data.bid_t[idx][:, None])
        zc.append(di["mu_c"].cpu()); [zd[k].append(di["mu_d"][k].cpu()) for k in range(model.n_diff_factors)]
    return torch.cat(zc).numpy(), [torch.cat(z).numpy() for z in zd]


# ------------------------------------------------------------------------------------------------------- P3 init
@torch.no_grad()
def init_from_data(model, data: GPUData, train_idx: np.ndarray, pca: bool = True, moments: bool = True,
                   chunk: int = 8192, seed: int = 0):
    """Closed-form initialisation from the (unlabelled) training cells.
    moments: gene_bias_j = log(sum_i x_ij / sum_i lib_i); log_theta_j from the NB method of moments with mu_ij = lib_i p_j.
    pca: first Enc_c layer (gene part) = top-64 principal axes of the standardised encoder input, both signs (ReLU),
         each scaled so that the unit's pre-activation variance is 1/3 (the expected variance under the default init)."""
    dev = data.device
    idx_all = torch.as_tensor(train_idx, device=dev)
    info = {}
    if moments:
        sx = torch.zeros(data.G, dtype=torch.float64, device=dev); sl = torch.zeros((), dtype=torch.float64, device=dev)
        for lo in range(0, len(idx_all), chunk):
            ix = idx_all[lo:lo + chunk]; sx += data.rows(ix).double().sum(0); sl += data.lib[ix].double().sum()
        p = (sx / sl).clamp_min(1e-12)
        num = torch.zeros(data.G, dtype=torch.float64, device=dev); den = torch.zeros(data.G, dtype=torch.float64, device=dev)
        for lo in range(0, len(idx_all), chunk):
            ix = idx_all[lo:lo + chunk]; mu = data.lib[ix].double()[:, None] * p[None]; x = data.rows(ix).double()
            num += (mu ** 2).sum(0); den += ((x - mu) ** 2 - mu).sum(0)
        theta = torch.where(den > 0, num / den.clamp_min(1e-12), torch.full_like(num, 1e4)).clamp(1e-2, 1e4)
        model.Dec.gene_bias.copy_(p.log().float()); model.Dec.log_theta.copy_(theta.log().float())
        info.update(theta_median=float(theta.median()))
    if pca:
        k = 64; G = data.G
        g = torch.Generator(device=dev); g.manual_seed(seed)
        Q = torch.linalg.qr(torch.randn(G, k + 16, device=dev, dtype=torch.float32, generator=g))[0]

        def cov_mul(Q):
            out = torch.zeros_like(Q, dtype=torch.float64)
            for lo in range(0, len(idx_all), chunk):
                _, cn = data.norm(idx_all[lo:lo + chunk]); out += (cn.T @ (cn @ Q)).double()
            return (out / len(idx_all)).float()
        for _ in range(4):
            Q = torch.linalg.qr(cov_mul(Q))[0]
        B = Q.T @ cov_mul(Q); ev, V = torch.linalg.eigh(B.double()); order = torch.argsort(ev, descending=True)[:k]
        ev = ev[order].float().clamp_min(1e-6); U = (Q @ V[:, order].float())          # [G, k]
        W = (U / torch.sqrt(3 * ev)[None]).T                                             # [k, G], var(w.x) = 1/3
        lin = model.Enc_c.fc.fc_layers[0][0]
        lin.weight[:, :G] = torch.cat([W, -W])[: lin.weight.shape[0]]
        lin.bias.zero_()
        info.update(pca_top_eigen=[round(float(x), 3) for x in ev[:5]], pca_var_explained_top64=float(ev.sum() / G))
    return info


# ------------------------------------------------------------------------------------------------- memory probe (auto)
def probe_memory(model, data: GPUData, split: pd.Series, val_chunk: int | None = None, dec_split: int = 1,
                 val_mmd_group: int | None = None) -> dict:
    """Peak GPU memory (bytes above the current allocation) of one training step (both phases, forward + backward, no optimizer
    step) and of the largest validation batch. Parameters, buffers, requires_grad flags and the CPU/CUDA RNG states are restored,
    so the run that follows is unchanged (same numbers as without the probe)."""
    dev = data.device
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    rng_cuda, rng_cpu = torch.cuda.get_rng_state(dev), torch.get_rng_state()
    tr, va = _split_strata(data, split); bs = model.batch_size; S = len(tr)
    stratum_labels = [np.array([c[ix[0]] for ix in data.strata]) for c in data.cond_ids]
    plan = MMDPlan(model, stratum_labels, dtype=torch.float64, val_group=val_mmd_group)
    enc_d, enc_c = _phase_params(model); w = model.lambs
    out = {}
    try:
        idx_np = np.concatenate([t[:bs] for t in tr]); layout = Layout(np.arange(S), [min(bs, len(t)) for t in tr], dev)
        torch.cuda.synchronize(dev); base = torch.cuda.memory_allocated(dev); torch.cuda.reset_peak_memory_stats(dev)
        try:                       # an OOM inside the probe means "does not fit": recorded as infinite need
            idx = torch.as_tensor(idx_np, device=dev); ct = data.rows(idx, idx_np)
            for ph in (1, 2):
                _set_phase(enc_d, enc_c, ph)
                if dec_split > 1:
                    split_phase_backward(model, plan, data, idx, layout, ph, ct, dec_split, w); continue
                r = fast_terms(model, plan, data, idx, layout, phase=ph, ct=ct)
                loss = (r["recon"] + w["mmd_comm"] * r["mmd_c"] + w["kl_comm"] * r["kl_c"]) if ph == 1 else \
                       (r["recon"] + w["mmd_diff"] * r["mmd_d"] + w["class"] * r["cls"] + w["kl_diff"] * r["kl_d"] + w["gl"] * r["gl"])
                loss.backward(); del r, loss
            out["train_peak"] = torch.cuda.max_memory_allocated(dev) - base
        except torch.cuda.OutOfMemoryError:
            out["train_peak"] = float("inf"); out["train_oom"] = True
        ct = r = loss = None
        model.zero_grad(set_to_none=True); torch.cuda.empty_cache()
        torch.cuda.synchronize(dev); base = torch.cuda.memory_allocated(dev); torch.cuda.reset_peak_memory_stats(dev)
        parts = [v[:512] for v in va]; vix = np.concatenate(parts)
        model.eval()
        try:
            with torch.no_grad():
                fast_terms(model, plan, data, torch.as_tensor(vix, device=dev), Layout(np.arange(S), [len(p) for p in parts], dev),
                           phase=None, idx_np=vix, val_chunk=val_chunk)
            out["val_peak"] = torch.cuda.max_memory_allocated(dev) - base
        except torch.cuda.OutOfMemoryError:
            out["val_peak"] = float("inf"); out["val_oom"] = True
        torch.cuda.empty_cache()
        out["val_rows"] = int(len(vix)); out["train_rows"] = int(len(idx_np))
    finally:
        model.train(); model.zero_grad(set_to_none=True)
        for p in model.parameters():
            p.requires_grad_(True)
        model.load_state_dict(state)
        torch.cuda.set_rng_state(rng_cuda, dev); torch.set_rng_state(rng_cpu)
    out["params_bytes"] = int(sum(p.numel() * p.element_size() for p in model.parameters()))
    return out


@torch.no_grad()
def evaluate_once(model, data: GPUData, split: pd.Series, val_chunk: int | None = None, val_mmd_group: int | None = None) -> dict:
    """one full validation pass (same batches and formula as train_fast's evaluation); for scale measurements."""
    dev = data.device; t0 = time.time()
    tr, va = _split_strata(data, split); S = len(va)
    stratum_labels = [np.array([c[ix[0]] for ix in data.strata]) for c in data.cond_ids]
    plan = MMDPlan(model, stratum_labels, dtype=torch.float64, val_group=val_mmd_group)
    nvb = min(math.ceil(len(v) / 512) for v in va); model.eval(); rec = []
    for j in range(nvb):
        parts = [v[j * 512:(j + 1) * 512] for v in va]; ix = np.concatenate(parts)
        r = fast_terms(model, plan, data, torch.as_tensor(ix, device=dev), Layout(np.arange(S), [len(p) for p in parts], dev),
                       phase=None, idx_np=ix, val_chunk=val_chunk)
        rec.append(float(r["recon"]))
    model.train()
    return dict(seconds=time.time() - t0, val_batches=nvb, val_cells=int(sum(len(v) for v in va)), recon_mean=float(np.mean(rec)))


# ------------------------------------------------------------------------------------------------ modes and pass plan
FAST_MIN_PASSES = 8          # owner's decision (2027-01-01): fast mode uses at least 8 full-data passes (never above the baseline)


def baseline_passes(n_tr, max_epochs: int = 400, bs: int = 64) -> float:
    """full-data passes of the 1.1 epoch schedule: epoch = min over strata of ceil(n/bs) batches (zip truncation)."""
    n_tr = np.asarray(n_tr, dtype=np.int64)
    spe = int(min(math.ceil(n / bs) for n in n_tr))
    return max_epochs * int(sum(min(int(n), spe * bs) for n in n_tr)) / int(n_tr.sum())


def pass_plan(n_tr, N: int, max_epochs: int = 400, floor: float = FAST_MIN_PASSES, bs: int = 64) -> dict:
    """fast mode: passes = min(baseline, max(floor, rule)), rule = round(400 * 20000 / N). Depends only on the data
    (stratum sizes, N); the storage mode and the GPU memory never enter."""
    base = baseline_passes(n_tr, max_epochs, bs)
    rule = max(1, round(400 * 20000 / N))
    return dict(baseline_passes=base, rule_passes=rule, floor=floor, passes=min(base, max(floor, rule)))


MODES = ("standard", "fast")


def resolve_mode(mode: str | None, schedule=None, passes=None, passes_rule=False, pass_floor=None, pass_mult=None, lr_sched=None) -> dict:
    """--mode standard = the 1.1 epoch schedule (A); --mode fast = B: per-stratum cyclic passes, plateau LR, passes from pass_plan.
    Low-level flags stay usable without --mode (recorded experiments); with --mode, a contradicting flag is an error."""
    if mode is None:
        return dict(mode=None, schedule=schedule or "epochs", passes=passes, passes_rule=passes_rule, pass_floor=pass_floor,
                    pass_mult=1.0 if pass_mult is None else pass_mult, lr_sched=lr_sched or "plateau")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    bad = []
    if mode == "standard":
        if schedule not in (None, "epochs"): bad.append(f"--schedule {schedule}")
        if passes is not None: bad.append("--passes")
        if passes_rule: bad.append("--passes-rule")
        if pass_floor is not None: bad.append("--pass-floor")
        if pass_mult not in (None, 1, 1.0): bad.append(f"--pass-mult {pass_mult}")
        if lr_sched not in (None, "plateau"): bad.append(f"--lr-sched {lr_sched}")
    else:
        if schedule not in (None, "passes"): bad.append(f"--schedule {schedule}")
        if passes is not None: bad.append("--passes")
        if pass_floor not in (None, FAST_MIN_PASSES): bad.append(f"--pass-floor {pass_floor}")
        if pass_mult not in (None, 1, 1.0): bad.append(f"--pass-mult {pass_mult}")
        if lr_sched not in (None, "plateau"): bad.append(f"--lr-sched {lr_sched}")
    if bad:
        raise ValueError(f"--mode {mode} contradicts {', '.join(bad)}: use --mode alone, or the low-level flags without --mode")
    if mode == "standard":
        return dict(mode=mode, schedule="epochs", passes=None, passes_rule=False, pass_floor=None, pass_mult=1.0, lr_sched="plateau")
    return dict(mode=mode, schedule="passes", passes=None, passes_rule=True, pass_floor=FAST_MIN_PASSES, pass_mult=1.0, lr_sched="plateau")


def setup_storage(comp, meta, keys, split, device, storage: str = "auto", seed: int = 0, fused: bool = True,
                  cap_gb: float | None = None, opts: dict | None = None, arch: dict | None = None):
    """Build GPUData + model in the chosen storage. auto: dense -> sparse-gpu -> cpu-stream by the GPU memory budget (free memory
    or the emulated cap); pass 1 plain modes (bit-identical to dense), pass 2 exact memory savers only if nothing plain fits.
    Returns (data, model, opts, log); raises RuntimeError if nothing fits. Does not touch the pass count."""
    import gc
    dev = torch.device(device)
    opts = {**dict(val_chunk=None, dec_split=1, val_mmd_group=None), **(opts or {})}
    free, total = torch.cuda.mem_get_info(dev)
    budget = (cap_gb * 1e9 - torch.cuda.memory_reserved(dev)) if cap_gb else free
    auto = storage == "auto"
    order = ["dense", "sparse-gpu", "cpu-stream"] if auto else [storage]
    est = {"dense": comp.N * comp.G * 4, "sparse-gpu": comp.bytes(), "cpu-stream": 0}
    log, data, model = [], None, None
    passes_ = [("plain", [dict(opts)])]
    if auto:
        passes_.append(("savers", [dict(val_chunk=8192, val_mmd_group=16, dec_split=k) for k in (1, 2, 4, 8)]))
    for pname, cfgs in (passes_ if auto else [("explicit", [dict(opts)])]):
        for mode in order:
            if data is not None:
                break
            if auto and est[mode] + 1e9 > budget:
                log.append(dict(pass_=pname, mode=mode, skipped=f"storage {est[mode]/1e9:.1f} GB + 1 GB > budget {budget/1e9:.1f} GB")); continue
            try:
                data = GPUData(comp, meta, keys, "batch", dev, storage=mode)
                model = build_model(data, seed, dev, fused=fused, arch=arch)
                if not auto:
                    log.append(dict(mode=mode, explicit=True, storage_gb=data.storage_bytes_gpu / 1e9)); break
                used = torch.cuda.memory_allocated(dev); ok = None
                for cfg in cfgs:
                    pr = probe_memory(model, data, split, **cfg)
                    need = used + 1.25 * max(pr["train_peak"], pr["val_peak"]) + 2 * pr["params_bytes"] + 1e9
                    entry = dict(pass_=pname, mode=mode, **cfg, storage_gb=data.storage_bytes_gpu / 1e9, allocated_after_build_gb=used / 1e9,
                                 train_peak_gb=pr["train_peak"] / 1e9, val_peak_gb=pr["val_peak"] / 1e9, need_gb=need / 1e9, budget_gb=budget / 1e9,
                                 **{k: pr[k] for k in ("train_oom", "val_oom") if k in pr})
                    log.append(entry)
                    if need <= budget:
                        entry["chosen"] = True; ok = cfg; break
                if ok is None:
                    data = model = None
                else:
                    opts = ok
            except torch.cuda.OutOfMemoryError as e:
                log.append(dict(pass_=pname, mode=mode, oom_at_setup=str(e)[:200])); data = model = None
                if not auto:
                    raise
            if data is None:        # free what a failed attempt left (outside the except block, so the traceback is gone)
                gc.collect(); torch.cuda.empty_cache()
    if data is None:
        raise RuntimeError("no storage mode fits: " + json.dumps(log, default=str))
    return data, model, opts, log


def storage_reason(log: list) -> str:
    """one line: which storage was chosen and why (from setup_storage's log)."""
    ch = [e for e in log if e.get("chosen") or e.get("explicit")]
    if not ch:
        return "none"
    c = ch[0]
    if c.get("explicit"):
        return f"{c['mode']} (explicit)"
    rej = "; ".join(f"{e['mode']}: " + (e.get("skipped") or ("OOM at setup" if "oom_at_setup" in e else f"need {e.get('need_gb', float('nan')):.1f} GB > budget"))
                    for e in log if e is not c and e.get("pass_") == c.get("pass_") and not e.get("chosen"))
    sav = "" if c.get("pass_") == "plain" else f" with savers val_chunk={c.get('val_chunk')} val_mmd_group={c.get('val_mmd_group')} dec_split={c.get('dec_split')}"
    return f"{c['mode']}{sav}: need {c['need_gb']:.1f} GB <= budget {c['budget_gb']:.1f} GB" + (f" (rejected: {rej})" if rej else "")

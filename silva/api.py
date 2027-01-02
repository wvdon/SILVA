"""High-level entry point: fit SILVA (or the scDisInFact baseline) on an AnnData with raw counts."""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from ._skeleton.model import create_scdisinfact_dataset, scdisinfact
from .model import SILVA
from .trainer import embed, make_split, train


def fit(adata, donor_key: str = "donor_id", condition_key: str | list[str] = "condition", counts_layer: str | None = "counts",
        zc_dim: int = 32, zd_dim: int = 2, dec_hidden: int = 256, reg_kl_comm: float = 1e-5, reg_mmd_comm: float = 1e-4,
        detach_zc_in_H: bool = True, method: str = "silva", batch_zc_dim: int = 8, batch_zc_ref: bool = True, max_epochs: int = 400, split: pd.Series | None = None, val_frac: float = 0.1,
        seed: int = 0, device: str | torch.device | None = None, out=None, verbose: bool = True,
        mode: str = "standard", engine: str | None = None, storage: str = "auto",
        reg_mmd_diff: float = 1e-4, reg_kl_diff: float = 1e-2, reg_class: float = 1.0, dec_type: str = "additive",
        dec_interaction: bool = True, batch_zc_hidden: int = 64, spec_ref: bool = False, spec_ref_label: int = 0):
    """Train SILVA and return (model, result, z_c, z_d).

    mode         : "standard" (default) = the SILVA 1.1 schedule (max_epochs epochs, evaluation every 5, patience 8, LR x0.6);
                   "fast" = full-data passes min(baseline, max(8, round(400*20000/N))), per-stratum cyclic batches, the same
                   evaluation/patience/LR rules at the same fractions of the run. Same model and loss in both.
    engine       : "fast" (silva.fast; GPU) or "baseline" (the original silva.trainer loop; mode must be "standard").
                   None (default): "fast" on a CUDA device with method="silva" (every model setting below, defaults or not);
                   "baseline" for method="scdisinfact" or a CPU device.
    storage      : where the counts live in the fast engine: "auto" (default: dense, else sparse-gpu, else cpu-stream by the GPU
                   memory), "dense", "sparse-gpu" or "cpu-stream". Independent of the mode; never changes the number of passes.

    adata        : cells x genes with RAW integer counts in `counts_layer` (or .X when counts_layer is None).
    donor_key    : obs column of the known batch (donor/sample). Enters the decoder (B term) and the shared encoder.
    batch_zc_dim : >0 lets the donor term depend on cell state (B(donor, z_c)); size of the donor embedding.
                   0 = SILVA 1.0 (per-donor, per-gene offset only).
    batch_zc_ref : donor-contrast form g(z_c, b) - mean_donors g(z_c, .) of the cell-state-dependent donor term.
    condition_key: obs column of the specific condition (one factor, e.g. ctrl/stim), or a list of columns for several
                   independent condition factors (one z_d and one H term per factor).
    split        : optional Series "train"/"validation" indexed by cell id; default: 10% validation inside every
                   donor x condition stratum.
    Ablation / model settings (defaults = SILVA 1.1; both engines build the same model from them):
    reg_mmd_comm, reg_mmd_diff : weights of MMD on z_c and on z_d (0 = off; a 0-weight term is not computed in the fast engine)
    reg_kl_comm, reg_kl_diff   : weights of KL(z_c || N(0,I)) and KL(z_d || per-condition prior)
    reg_class    : weight of the z_d classifier loss (0 = off; the classifier still exists but gets no gradient)
    detach_zc_in_H: False = H's gradient reaches z_c / Enc_c ("v3")
    dec_type     : "additive" (SILVA) or "joint" (JointDecoder: one MLP([z_c, z_d, donor one-hot]) -> log-rate; 2 hidden layers
                   of dec_hidden, linear if dec_hidden=0). The joint decoder has NO per-factor terms, so per-term variance
                   shares do not exist; only counterfactuals (spec_override / drop_batch) are defined. batch_zc_*, dec_interaction,
                   detach_zc_in_H and spec_ref do not apply to it (recorded as ignored).
    dec_interaction: False = H reads z_d only (global condition shift, not cell-state specific)
    dec_hidden   : hidden width of F and H (0 = linear maps). It does not change the donor term's hidden layer: that is
                   batch_zc_hidden (64; 0 = linear g, which with batch_zc_ref reduces to a per-donor offset, see model.py).
    spec_ref     : training-time reference-anchored H: term = h(z_c, z_d) - h(z_c, prior mean of condition spec_ref_label),
                   label index in sorted order of each condition factor's names (the names are recorded in model_config).
    Returns z_c (cells x zc_dim) and z_d (cells x zd_dim; a list of such arrays when several condition keys are given)
    as posterior means in adata.obs_names order.
    """
    if mode not in ("standard", "fast"):
        raise ValueError("mode must be 'standard' or 'fast'")
    if engine not in (None, "fast", "baseline"):
        raise ValueError("engine must be 'fast' or 'baseline'")
    from .fast import ARCH_DEFAULTS, model_kwargs
    arch = dict(zc_dim=zc_dim, zd_dim=zd_dim, dec_hidden=dec_hidden, reg_kl_comm=reg_kl_comm, reg_kl_diff=reg_kl_diff,
                reg_mmd_comm=reg_mmd_comm, reg_mmd_diff=reg_mmd_diff, reg_class=reg_class, detach_zc_in_H=detach_zc_in_H,
                batch_zc_dim=batch_zc_dim, batch_zc_ref=batch_zc_ref, batch_zc_hidden=batch_zc_hidden, dec_type=dec_type,
                dec_interaction=dec_interaction, spec_ref=spec_ref, spec_ref_label=spec_ref_label)
    if dec_type not in ("additive", "joint"):
        raise ValueError("dec_type must be 'additive' or 'joint'")
    gpu = torch.cuda.is_available() and (device is None or torch.device(device).type == "cuda")
    if engine is None:
        engine = "fast" if (method == "silva" and gpu) else "baseline"
        if engine == "baseline" and mode == "fast":
            raise ValueError("mode='fast' needs the fast engine: a CUDA device and method='silva'")
    elif engine == "fast" and not (method == "silva" and gpu):
        raise ValueError("engine='fast' needs method='silva' and a CUDA device")
    if engine == "baseline" and mode != "standard":
        raise ValueError("mode='fast' needs the fast engine (a CUDA GPU); the baseline loop only runs the standard schedule")
    device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    counts = adata.layers[counts_layer] if counts_layer else adata.X
    counts = counts if sp.issparse(counts) else sp.csr_matrix(counts)
    if not np.allclose(counts.data, np.round(counts.data)):
        raise ValueError("SILVA needs raw integer counts")
    keys = [condition_key] if isinstance(condition_key, str) else list(condition_key)
    meta = pd.DataFrame({**{k: adata.obs[k].astype(str).to_numpy() for k in keys},
                         "batch": adata.obs[donor_key].astype(str).to_numpy()}, index=adata.obs_names)
    if engine == "fast":
        model, res, zc, zd = _fit_fast(counts, meta, keys, adata.obs_names, split, val_frac, seed, device, out, verbose, mode, storage,
                                       max_epochs, arch)
        res["model_config"] = model_config(model, arch, method)
        return model, res, zc, zd
    data_dict = create_scdisinfact_dataset(counts, meta, condition_key=keys, batch_key="batch")
    mk = model_kwargs(**arch, n_factors=len(keys))
    if method == "silva":
        model = SILVA(data_dict=data_dict, seed=seed, device=device, **mk)
    elif method == "scdisinfact":   # baseline trained with the same loop and split (encoder/loss settings only)
        model = scdisinfact(data_dict=data_dict, seed=seed, device=device,
                            **{k: mk[k] for k in ("Ks", "batch_size", "interval", "lr", "reg_mmd_comm", "reg_mmd_diff", "reg_gl",
                                                  "reg_class", "reg_kl_comm", "reg_kl_diff")})
    else:
        raise ValueError("method must be 'silva' or 'scdisinfact'")
    if split is None:
        split = make_split(meta.assign(donor=meta["batch"]), keys + ["batch"], val_frac, seed)
    result = train(model, data_dict, split, max_epochs=max_epochs, out=out, verbose=verbose,
                   std_floor=(method == "scdisinfact"))
    z_c, z_d = embed(model, data_dict, adata.obs_names, all_factors=len(keys) > 1)
    result["model_config"] = model_config(model, arch, method)
    return model, result, z_c, z_d


JOINT_IGNORES = ("detach_zc_in_H", "batch_zc_dim", "batch_zc_ref", "batch_zc_hidden", "dec_interaction", "spec_ref", "spec_ref_label")


def model_config(model, arch: dict, method: str = "silva") -> dict:
    """Every setting needed to rebuild the model (and its decoder) from config.json, plus what the decoder can report."""
    from .fast import ARCH_DEFAULTS
    cfg = dict(method=method, **arch, n_condition_factors=int(model.n_diff_factors), n_genes=int(model.ngenes),
               n_batches=int(len(model.uniq_batch_ids)), reg_gl=model.lambs["gl"],
               n_params_total=int(sum(p.numel() for p in model.parameters())))
    cfg["non_default_settings"] = {k: v for k, v in arch.items() if ARCH_DEFAULTS.get(k) != v}
    if method != "silva":
        cfg["decoder"] = "scDisInFact joint decoder (baseline method; SILVA decoder settings do not apply)"
        return cfg
    cfg.update(reg_sparse=model.reg_sparse, dec_param=model.dec_settings["dec_param"], dec_gauge_fix=model.dec_settings["dec_gauge_fix"],
               n_params_decoder=int(sum(p.numel() for p in model.Dec.parameters())))
    names = model.data_dict["matching_dict"]["cond_names"]
    if arch.get("spec_ref") and arch.get("dec_type", "additive") == "additive":
        cfg["spec_ref_condition"] = [str(n[arch.get("spec_ref_label", 0)]) for n in names]
    if arch.get("dec_type", "additive") == "joint":
        cfg.update(joint_hidden_layers=len(model.Dec.net) // 3, joint_hidden=arch["dec_hidden"], term_shares_defined=False,
                   ignored_settings=[k for k in JOINT_IGNORES if k in arch],
                   term_note="joint decoder: log_mu = log(lib) + MLP([z_c, z_d, donor one-hot]); there are no shared/condition/donor "
                             "terms, so per-term (per-gene variance) shares do not exist. Condition effects only as counterfactuals "
                             "(decoder output with z_d replaced, spec_override) and the donor effect as drop_batch (donor input zeroed).")
    else:
        cfg.update(term_shares_defined=True, terms=["shared"] + [f"spec{k}" for k in range(model.n_diff_factors)] + ["batch"],
                   donor_term=("per-donor offset only" if not arch["batch_zc_dim"] else
                               ("per-donor offset + linear g; with batch_zc_ref this is a rank-batch_zc_dim per-donor offset without "
                                "z_c dependence" if arch["batch_zc_hidden"] == 0 and arch["batch_zc_ref"] else
                                "per-donor offset + linear g([e_b, z_c]) (z_c part is donor independent)" if arch["batch_zc_hidden"] == 0 else
                                f"per-donor offset + g([e_b, z_c]) with a {arch['batch_zc_hidden']}-wide hidden layer"
                                + (" (donor contrast)" if arch["batch_zc_ref"] else ""))))
    return cfg


def _fit_fast(counts, meta, keys, obs_names, split, val_frac, seed, device, out, verbose, mode, storage, max_epochs, arch):
    from . import fast, storage as stg
    if split is None:
        split = make_split(meta.assign(donor=meta["batch"]), keys + ["batch"], val_frac, seed)
    comp = stg.Compact.from_csr(counts.tocsr()); comp.lib()
    data, model, opts, log = fast.setup_storage(comp, meta, keys, split, device, storage=storage, seed=seed, arch=arch)
    tr, _ = fast._split_strata(data, split)
    plan = fast.pass_plan([len(t) for t in tr], data.N, max_epochs, floor=fast.FAST_MIN_PASSES)
    if mode == "standard":   # record the planned passes of the run actually made (the fast plan's value was reported before)
        plan = {**plan, "passes": plan["baseline_passes"]}
    info = dict(mode=mode, storage=data.storage, storage_reason=fast.storage_reason(log), **plan)
    if verbose:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in info.items()}, flush=True)
    res = fast.train_fast(model, data, split, max_epochs=max_epochs, schedule="epochs" if mode == "standard" else "passes",
                          passes=None if mode == "standard" else plan["passes"], out=None if out is None else __import__("pathlib").Path(out),
                          seed=seed, verbose=verbose, val_chunk=opts["val_chunk"], dec_split=opts["dec_split"], val_mmd_group=opts["val_mmd_group"])
    res.update(info, storage_choice=log, passes_used=res["full_data_passes"],
               stopped_epoch=res["stopped"] if mode == "standard" else None)   # 1.1 result key (standard: an epoch; fast has no epochs)
    zc, zd = fast.embed_fast(model, data)
    pos = pd.Index(data.obs_names).get_indexer(obs_names)
    zc = zc[pos]; zd = [z[pos] for z in zd]
    return model, res, zc, (zd if len(keys) > 1 else zd[0])

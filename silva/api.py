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
        mode: str = "standard", engine: str | None = None, storage: str = "auto"):
    """Train SILVA and return (model, result, z_c, z_d).

    mode         : "standard" (default) = the SILVA 1.1 schedule (max_epochs epochs, evaluation every 5, patience 8, LR x0.6);
                   "fast" = full-data passes min(baseline, max(8, round(400*20000/N))), per-stratum cyclic batches, the same
                   evaluation/patience/LR rules at the same fractions of the run. Same model and loss in both.
    engine       : "fast" (silva.fast; GPU) or "baseline" (the original silva.trainer loop; mode must be "standard").
                   None (default): "fast", except for method="scdisinfact", a CPU device or non-default architecture settings
                   (the fast engine builds the SILVA 1.1 architecture only), which use "baseline" as before.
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
    Returns z_c (cells x zc_dim) and z_d (cells x zd_dim; a list of such arrays when several condition keys are given)
    as posterior means in adata.obs_names order.
    """
    if mode not in ("standard", "fast"):
        raise ValueError("mode must be 'standard' or 'fast'")
    if engine not in (None, "fast", "baseline"):
        raise ValueError("engine must be 'fast' or 'baseline'")
    arch = dict(zc_dim=zc_dim, zd_dim=zd_dim, dec_hidden=dec_hidden, reg_kl_comm=reg_kl_comm, reg_mmd_comm=reg_mmd_comm,
                detach_zc_in_H=detach_zc_in_H, batch_zc_dim=batch_zc_dim, batch_zc_ref=batch_zc_ref)
    is_default = arch == dict(zc_dim=32, zd_dim=2, dec_hidden=256, reg_kl_comm=1e-5, reg_mmd_comm=1e-4, detach_zc_in_H=True, batch_zc_dim=8, batch_zc_ref=True)
    gpu = torch.cuda.is_available() and (device is None or torch.device(device).type == "cuda")
    if engine is None:
        engine = "fast" if (method == "silva" and gpu and is_default) else "baseline"
        if engine == "baseline" and mode == "fast":
            raise ValueError("mode='fast' needs the fast engine: a CUDA device, method='silva' and the SILVA 1.1 architecture settings")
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
        return _fit_fast(counts, meta, keys, adata.obs_names, split, val_frac, seed, device, out, verbose, mode, storage, max_epochs,
                         zc_dim=zc_dim, zd_dim=zd_dim, dec_hidden=dec_hidden, reg_kl_comm=reg_kl_comm, reg_mmd_comm=reg_mmd_comm,
                         detach_zc_in_H=detach_zc_in_H, batch_zc_dim=batch_zc_dim, batch_zc_ref=batch_zc_ref)
    data_dict = create_scdisinfact_dataset(counts, meta, condition_key=keys, batch_key="batch")
    kw = dict(data_dict=data_dict, Ks=[zc_dim] + [zd_dim] * len(keys), batch_size=64, interval=5, lr=5e-4,
              reg_mmd_comm=reg_mmd_comm, reg_mmd_diff=1e-4, reg_gl=1, reg_class=1,
              reg_kl_comm=reg_kl_comm, reg_kl_diff=1e-2, seed=seed, device=device)
    if method == "silva":
        model = SILVA(**kw, dec_param="logmu", dec_hidden=dec_hidden, dec_interaction=True, reg_sparse=1e-3,
                          dec_detach_zc_in_H=detach_zc_in_H, dec_batch_zc_dim=batch_zc_dim, dec_batch_zc_ref=batch_zc_ref)
    elif method == "scdisinfact":   # baseline trained with the same loop and split
        model = scdisinfact(**kw)
    else:
        raise ValueError("method must be 'silva' or 'scdisinfact'")
    if split is None:
        split = make_split(meta.assign(donor=meta["batch"]), keys + ["batch"], val_frac, seed)
    result = train(model, data_dict, split, max_epochs=max_epochs, out=out, verbose=verbose,
                   std_floor=(method == "scdisinfact"))
    z_c, z_d = embed(model, data_dict, adata.obs_names, all_factors=len(keys) > 1)
    return model, result, z_c, z_d


def _fit_fast(counts, meta, keys, obs_names, split, val_frac, seed, device, out, verbose, mode, storage, max_epochs, **arch):
    from . import fast, storage as stg
    default = dict(zc_dim=32, zd_dim=2, dec_hidden=256, reg_kl_comm=1e-5, reg_mmd_comm=1e-4, detach_zc_in_H=True, batch_zc_dim=8, batch_zc_ref=True)
    if arch != default:
        raise ValueError(f"the fast engine builds the SILVA 1.1 architecture only; non-default settings {set(arch.items()) - set(default.items())} "
                         "need engine='baseline'")
    if split is None:
        split = make_split(meta.assign(donor=meta["batch"]), keys + ["batch"], val_frac, seed)
    comp = stg.Compact.from_csr(counts.tocsr()); comp.lib()
    data, model, opts, log = fast.setup_storage(comp, meta, keys, split, device, storage=storage, seed=seed)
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

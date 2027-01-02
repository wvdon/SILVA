#!/usr/bin/env python
"""Instrumented SILVA 1.1 training: baseline engine (silva.fit path, unchanged) or fast engine (silva.fast).

Records per-stage wall time (read / preprocess / build / train / embed / save), peak CPU RSS and peak GPU memory
(allocated, reserved) per stage into <out>/run.json; writes emb.npz, model.pt, history.json like scripts/train.py.

  python scripts/train_speed.py --adata X.h5ad --out runs/... --donor-key donor_id --condition-key c1 c2 \
      --split-csv split.csv --seed 0 --engine fast [--schedule passes --passes-rule] [--max-batches 50]
"""
import argparse, json, math, os, resource, socket, subprocess, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import silva
from silva import fast
from silva.api import model_config
from silva.cli import add_arch_args, arch_kwargs, add_ablation_args, ablation_kwargs


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6   # ru_maxrss in KB on Linux


class Stages:
    def __init__(self, dev):
        self.dev, self.rows, self.t = dev, {}, None

    def start(self, name):
        if self.dev.type == "cuda":
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        self.name, self.t = name, time.time()

    def stop(self):
        if self.dev.type == "cuda":
            torch.cuda.synchronize()
        r = dict(seconds=time.time() - self.t, peak_rss_gb=rss_gb())
        if self.dev.type == "cuda":
            r.update(gpu_alloc_gb=torch.cuda.max_memory_allocated() / 1e9, gpu_reserved_gb=torch.cuda.max_memory_reserved() / 1e9)
        self.rows[self.name] = r
        print(json.dumps({"stage": self.name, **{k: round(v, 3) for k, v in r.items()}}), flush=True)


def read_light(path, counts_layer, reader="fast", workers=None):
    """obs, var and the counts only (the h5ad also stores X, which SILVA does not use). reader="fast": silva.h5read (large parallel
    reads, normal reader as fallback); "elem": h5py + anndata read_elem of the same three elements (1.2.0 behaviour)."""
    from silva import h5read
    obs, var, X, info = h5read.read_counts(path, counts_layer, workers=workers or h5read.WORKERS, fast=(reader == "fast"))
    return obs, var, X, info


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--adata", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--donor-key", default="donor_id"); p.add_argument("--condition-key", nargs="+", default=["condition"])
    p.add_argument("--counts-layer", default="counts"); p.add_argument("--split-csv", type=Path, default=None)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--max-epochs", type=int, default=400)
    p.add_argument("--engine", choices=["baseline", "fast"], default="fast")
    p.add_argument("--mode", choices=["standard", "fast"], default=None,
                   help="standard (default) = SILVA 1.1 schedule (A); fast = B: passes = min(baseline, max(8, round(400*20000/N))). "
                        "Do not combine with the low-level schedule flags below (error if they contradict).")
    p.add_argument("--schedule", choices=["epochs", "passes"], default=None, help="low-level (recorded experiments); default epochs")
    p.add_argument("--passes", type=float, default=None, help="explicit pass budget (schedule=passes)")
    p.add_argument("--passes-rule", action="store_true", help="passes = min(baseline passes, round(400*20000/N))")
    p.add_argument("--pass-mult", type=float, default=None, help="low-level: multiply the rule budget (2x/3x maps); default 1")
    p.add_argument("--lr-sched", choices=["plateau", "cosine"], default=None, help="low-level; default plateau")
    p.add_argument("--init", choices=["default", "moments", "pca", "pca_moments"], default="default")
    p.add_argument("--max-batches", type=int, default=None, help="profiling: stop after this many minibatches")
    p.add_argument("--no-fused", action="store_true"); p.add_argument("--mmd-fp32", action="store_true", help="block MMD in float32 (first P1 version)")
    p.add_argument("--variant", default=None); p.add_argument("--concurrent", type=int, default=1, help="own jobs on the node (recorded)")
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--reader", choices=["fast", "elem", "anndata"], default="fast",
                   help="fast = silva.h5read (obs, var, counts; parallel large reads); elem = h5py/read_elem of the same elements; "
                        "anndata = read_h5ad of the whole file (baseline engine of 1.2.0)")
    p.add_argument("--read-workers", type=int, default=None, help="parallel readers of --reader fast (default silva.h5read.WORKERS)")
    p.add_argument("--storage", choices=["auto", "dense", "sparse-gpu", "cpu-stream"], default="auto",
                   help="where the counts live (fast engine); auto = dense, else sparse-gpu, else cpu-stream by the GPU memory budget")
    p.add_argument("--gpu-mem-cap-gb", type=float, default=None, help="emulate a smaller card: torch.cuda.set_per_process_memory_fraction")
    p.add_argument("--val-chunk", type=int, default=None, help="validation over cell chunks of this size (auto sets it only if needed)")
    p.add_argument("--dec-split", type=int, default=1, help="exact decoder split of the training step into this many row chunks (memory)")
    p.add_argument("--val-mmd-group", type=int, default=None, help="validation MMD: kernel blocks in groups of this many strata (memory)")
    p.add_argument("--pass-floor", type=float, default=None, help="B: passes = min(baseline, max(rule, floor)) x pass-mult")
    p.add_argument("--repeat", type=int, default=1, help="scale tests: stack this many copies of every cell in memory (never for accuracy)")
    p.add_argument("--eval-at-end", action="store_true", help="with --max-batches: run one full validation after the last step")
    add_arch_args(p); add_ablation_args(p)
    args = p.parse_args()
    arch = {**arch_kwargs(args), **ablation_kwargs(args)}
    lowlevel = args.schedule is not None or args.passes is not None or args.passes_rule or args.pass_floor is not None \
        or args.pass_mult is not None or args.lr_sched is not None
    try:
        mres = fast.resolve_mode(args.mode if (args.mode or lowlevel) else "standard", args.schedule, args.passes, args.passes_rule,
                                 args.pass_floor, args.pass_mult, args.lr_sched)
    except ValueError as e:
        p.error(str(e))
    args.schedule, args.passes, args.passes_rule, args.pass_floor, args.pass_mult, args.lr_sched = (
        mres["schedule"], mres["passes"], mres["passes_rule"], mres["pass_floor"], mres["pass_mult"], mres["lr_sched"])
    args.mode = mres["mode"] or "custom (low-level flags)"
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("highest")
    dev = torch.device("cuda:0")
    torch.zeros(1, device=dev)   # CUDA context outside the stage timers
    if args.gpu_mem_cap_gb:
        total = torch.cuda.get_device_properties(dev).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.gpu_mem_cap_gb * 1e9 / total), dev)
    st = Stages(dev); keys = list(args.condition_key)
    rec = dict(vars(args), host=socket.gethostname(), cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"),
               gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
               commit=subprocess.run(["git", "-C", str(Path(__file__).resolve().parents[1]), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip())
    t_all = time.time()
    step_times = [] if args.max_batches else None

    if args.engine == "baseline":
        import anndata as ad, scipy.sparse as sp
        from silva._skeleton.model import create_scdisinfact_dataset
        st.start("read")
        if args.reader == "anndata":
            a, rec["read"] = silva.h5read.load(args.adata, args.counts_layer or None, reader="anndata")
        else:
            obs_, var_, X_, rec["read"] = read_light(args.adata, args.counts_layer or None, args.reader, args.read_workers)
            a = ad.AnnData(X=X_, obs=obs_, var=var_); del X_
        st.stop()
        st.start("preprocess")
        counts = a.X
        counts = counts if sp.issparse(counts) else sp.csr_matrix(counts)
        assert np.allclose(counts.data, np.round(counts.data))
        meta = pd.DataFrame({**{k: a.obs[k].astype(str).to_numpy() for k in keys}, "batch": a.obs[args.donor_key].astype(str).to_numpy()}, index=a.obs_names)
        dd = create_scdisinfact_dataset(counts, meta, condition_key=keys, batch_key="batch")
        split = (pd.read_csv(args.split_csv, dtype=str).set_index("cell_id")["split"].reindex(a.obs_names) if args.split_csv
                 else silva.make_split(meta.assign(donor=meta["batch"]), keys + ["batch"], 0.1, args.seed))
        st.stop()
        st.start("build")
        model = silva.SILVA(data_dict=dd, seed=args.seed, device=dev, **fast.model_kwargs(**arch, n_factors=len(keys)))
        st.stop()
        st.start("train")
        res = silva.train(model, dd, split, max_epochs=args.max_epochs, out=args.out, max_batches=args.max_batches, step_times=step_times)
        st.stop()
        st.start("embed"); zc, zd = silva.embed(model, dd, a.obs_names, all_factors=True); st.stop()
        obs_names, var_names, N, G, S = a.obs_names, a.var_names, a.n_obs, a.n_vars, len(dd["datasets"])
        res["batches"] = res["optimizer_updates"] // 2
    else:
        st.start("read")
        if args.reader == "anndata":
            a_, rec["read"] = silva.h5read.load(args.adata, args.counts_layer or None, reader="anndata"); obs, var, X = a_.obs, a_.var, a_.X; del a_
        else:
            obs, var, X, rec["read"] = read_light(args.adata, args.counts_layer or None, args.reader, args.read_workers)
        st.stop()
        st.start("preprocess")
        import gc, scipy.sparse as sp
        from silva import storage as stg
        X = X.tocsr() if sp.issparse(X) else sp.csr_matrix(X)
        if not np.array_equal(X.data, np.round(X.data)):
            raise ValueError("SILVA needs raw integer counts")
        meta = pd.DataFrame({**{k: obs[k].astype(str).to_numpy() for k in keys}, "batch": obs[args.donor_key].astype(str).to_numpy()}, index=obs.index)
        split = (pd.read_csv(args.split_csv, dtype=str).set_index("cell_id")["split"].reindex(obs.index) if args.split_csv
                 else silva.make_split(meta.assign(donor=meta["batch"]), keys + ["batch"], 0.1, args.seed))
        comp = stg.Compact.from_csr(X); del X; comp.lib()
        if args.repeat > 1:                  # scale tests only: k stacked copies of every cell (same donor, conditions, split label)
            k = args.repeat; comp = comp.repeat(k)
            new_index = pd.Index([f"{c}__r{i}" for i in range(k) for c in meta.index])
            meta = pd.concat([meta] * k).set_axis(new_index); split = pd.Series(np.tile(split.to_numpy(), k), index=new_index)
            obs = pd.DataFrame(index=new_index)
        rec["compact"] = dict(nnz=comp.nnz, col_kind=comp.col_kind, val_kind=comp.val_kind, host_bytes=comp.bytes())
        st.stop()
        st.start("build")
        # storage choice (independent of the mode; never changes the number of passes)
        try:
            data, model, opts, log = fast.setup_storage(comp, meta, keys, split, dev, storage=args.storage, seed=args.seed, fused=not args.no_fused,
                                                        cap_gb=args.gpu_mem_cap_gb, opts=dict(val_chunk=args.val_chunk, dec_split=args.dec_split,
                                                                                               val_mmd_group=args.val_mmd_group), arch=arch)
        except RuntimeError as e:
            rec["storage_choice"] = str(e); (args.out / "run.json").write_text(json.dumps(rec, indent=2, default=str))
            raise SystemExit(str(e))
        val_chunk = opts["val_chunk"]
        rec["storage_choice"] = log; rec["storage_mode"] = data.storage; rec["storage_reason"] = fast.storage_reason(log)
        rec["val_chunk_used"] = val_chunk; rec["dec_split_used"] = opts["dec_split"]; rec["val_mmd_group_used"] = opts["val_mmd_group"]
        rec["storage_gpu_gb"] = data.storage_bytes_gpu / 1e9
        print(json.dumps({"storage_choice": log}, default=str), flush=True)
        tr, va = fast._split_strata(data, split)
        n_tr = np.array([len(t) for t in tr]); N_train = int(n_tr.sum())
        plan = fast.pass_plan(n_tr, data.N, args.max_epochs, floor=args.pass_floor or 0)   # floor 0 = no floor (low-level rule runs)
        base_passes, rule = plan["baseline_passes"], plan["rule_passes"]
        passes = args.passes
        if args.schedule == "passes" and passes is None:
            passes = plan["passes"] * args.pass_mult if args.passes_rule else base_passes
        rec.update(mode=args.mode, baseline_passes=base_passes, rule_passes=rule, pass_floor=args.pass_floor, passes=passes, n_train=N_train)
        print(json.dumps({"mode": args.mode, "schedule": args.schedule, "baseline_passes": round(base_passes, 3), "rule_passes": rule,
                          "floor": args.pass_floor, "passes_planned": None if passes is None else round(passes, 3),
                          "storage": data.storage, "storage_reason": rec["storage_reason"]}), flush=True)
        if args.init != "default":
            rec["init_info"] = fast.init_from_data(model, data, np.concatenate(tr), pca="pca" in args.init,
                                                   moments="moments" in args.init, seed=args.seed)
        st.stop()
        st.start("train")
        res = fast.train_fast(model, data, split, max_epochs=args.max_epochs, schedule=args.schedule, passes=passes,
                              lr_sched=args.lr_sched, max_batches=args.max_batches, out=args.out, seed=args.seed,
                              step_times=step_times, mmd_fp64=not args.mmd_fp32, val_chunk=val_chunk,
                              dec_split=opts["dec_split"], val_mmd_group=opts["val_mmd_group"])
        st.stop()
        if args.eval_at_end and args.max_batches:
            st.start("eval_full")
            ev = fast.evaluate_once(model, data, split, val_chunk=val_chunk, val_mmd_group=opts["val_mmd_group"]); rec["eval_full"] = ev
            st.stop()
        st.start("embed"); zc, zd = fast.embed_fast(model, data); st.stop()
        obs_names, var_names, N, G, S = obs.index, var.index, data.N, data.G, len(data.strata)
        if args.schedule == "passes":
            cov = res["coverage"]
            assert cov["train_cells_used"] == cov["train_cells"], f"training cells never used: {cov}"
        print(json.dumps({"coverage": res["coverage"]}), flush=True)
    st.start("save")
    if not args.no_save:
        torch.save(res["best_state"], args.out / "model.pt")
        np.savez_compressed(args.out / "emb.npz", z=zc, z_c=zc, z_d=np.hstack(zd), cell_ids=np.asarray(obs_names, dtype=str),
                            genes=np.asarray(var_names, dtype=str), **{f"z_d{k}": z for k, z in enumerate(zd)})
        (args.out / "history.json").write_text(json.dumps(res["history"], indent=2))
    st.stop()
    if args.engine == "fast":
        print(json.dumps({"mode": args.mode, "passes_used": round(res["full_data_passes"], 3), "batches": res["batches"]}), flush=True)
    rec.update(N=int(N), G=int(G), strata=int(S), stages=st.rows, total_seconds=time.time() - t_all,
               **{k: v for k, v in res.items() if k not in ("history", "best_state", "strata")})
    if step_times:
        d = np.diff(step_times)
        rec["step_seconds_median_after5"] = float(np.median(d[5:])) if len(d) > 6 else float(np.median(d))
        rec["step_seconds_all"] = d.tolist()
    (args.out / "run.json").write_text(json.dumps(rec, indent=2, default=str))
    # config.json in the scripts/train.py format, so the existing evaluators read the checkpoint unchanged
    cfg = dict(adata=str(args.adata), out=str(args.out), donor_key=args.donor_key, condition_key=keys, counts_layer=args.counts_layer,
               split_csv=str(args.split_csv) if args.split_csv else None, **arch, no_detach_zc_h=args.no_detach_zc_h,
               no_batch_zc_ref=args.no_batch_zc_ref, method="silva", max_epochs=args.max_epochs,
               tf32=False, seed=args.seed, best_epoch=rec.get("best_epoch"), best_val_total=rec.get("best_val_total"),
               optimizer_updates=rec.get("optimizer_updates"), seconds=rec["total_seconds"], silva_version=silva.__version__,
               engine=args.engine, schedule=args.schedule, variant=args.variant, mode=args.mode, storage=rec.get("storage_mode"),
               passes_used=rec.get("full_data_passes"), model_config=model_config(model, arch))
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2, default=str))
    print("done", args.out, json.dumps({k: rec.get(k) for k in ("total_seconds", "best_epoch", "best_val_total", "batches")}, default=str), flush=True)


if __name__ == "__main__":
    main()

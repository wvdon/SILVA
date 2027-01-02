"""silva.h5read: the fast count reader returns exactly what anndata's reader returns (class, dtypes, shape, order, values)."""
import sys, tempfile, unittest
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from silva import h5read

try:
    from anndata.io import read_elem
except ImportError:
    from anndata.experimental import read_elem


def make(fmt="csr", n=523, G=97, seed=0, dtype=np.float32):
    rng = np.random.default_rng(seed)
    M = sp.random(n, G, density=0.15, random_state=seed, data_rvs=lambda k: rng.integers(1, 300, k)).astype(dtype)
    M = M.tocsr() if fmt == "csr" else (M.tocsc() if fmt == "csc" else M.toarray())
    obs = pd.DataFrame({"donor_id": rng.choice(["d2", "d0", "d1"], n), "condition": pd.Categorical(rng.choice(["ctrl", "stim"], n)),
                        "score": rng.random(n)}, index=[f"cell{(i * 7919) % 100003}" for i in range(n)])
    var = pd.DataFrame({"gene_ids": [f"ENSG{i:05d}" for i in range(G)]}, index=[f"g{(i * 31) % 1009}" for i in range(G)])
    return M, obs, var


def rewrite(path, key, **create):
    """replace dataset `key` by the same values stored with another layout (chunks / compression / shuffle / contiguous)"""
    with h5py.File(path, "r+") as f:
        d = f[key]; vals = d[()]; attrs = dict(d.attrs); del f[key]
        if create.get("chunks"):
            create = dict(create, chunks=tuple(min(c, s) for c, s in zip(create["chunks"], vals.shape)))
        nd = f.create_dataset(key, data=vals, **create)
        for k, v in attrs.items():
            nd.attrs[k] = v


def same(tc, a, b, msg=""):
    tc.assertIs(type(a), type(b), msg)
    if sp.issparse(a):
        tc.assertEqual(a.shape, b.shape, msg)
        for k in ("data", "indices", "indptr"):
            x, y = getattr(a, k), getattr(b, k)
            tc.assertEqual(x.dtype, y.dtype, f"{msg} {k}"); tc.assertTrue(np.array_equal(x, y), f"{msg} {k}")
    else:
        tc.assertEqual(a.dtype, b.dtype, msg); tc.assertEqual(a.shape, b.shape, msg); tc.assertTrue(np.array_equal(a, b), msg)


LAYOUTS = {
    "anndata default": None,
    "uncompressed odd chunks": dict(chunks=(1000,)),
    "uncompressed chunk 1": dict(chunks=(1,)),
    "contiguous": dict(chunks=None),
    "gzip": dict(chunks=(777,), compression="gzip", compression_opts=4),
    "gzip+shuffle": dict(chunks=(777,), compression="gzip", shuffle=True),
    "shuffle only": dict(chunks=(500,), shuffle=True),
}
LAYOUTS_2D = {
    "anndata default": None,
    "contiguous": dict(chunks=None),
    "chunks 64x13": dict(chunks=(64, 13)),
    "gzip 50x50": dict(chunks=(50, 50), compression="gzip"),
    "gzip+shuffle 100x7": dict(chunks=(100, 7), compression="gzip", shuffle=True),
}


class TestReadCounts(unittest.TestCase):
    def check(self, where, fmt, layout, workers=(1, 4), block=4096, expect_fast=True):
        M, obs, var = make(fmt)
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "a.h5ad"
            big = M * 3 if not sp.issparse(M) else (M * 3).asformat(M.format)   # a different X, so the wrong array would show
            if where == "layer":
                a = ad.AnnData(X=big, obs=obs, var=var); a.layers["counts"] = M; key, layer = "layers/counts", "counts"
            elif where == "X":
                a = ad.AnnData(X=M, obs=obs, var=var); key, layer = "X", None
            else:   # .raw with more genes than var
                M2, _, var2 = make(fmt, G=130, seed=1)
                a = ad.AnnData(X=M2, obs=obs, var=var2); a.raw = a.copy(); a = a[:, :97].copy(); key, layer = "raw/X", "raw"
            a.write_h5ad(p)
            if layout:
                with h5py.File(p, "r") as f:
                    names = [f"{key}/{k}" for k in ("data", "indices", "indptr")] if isinstance(f[key], h5py.Group) else [key]
                for nme in names:
                    rewrite(p, nme, **layout)
            full = ad.read_h5ad(p)
            ref = full.layers["counts"] if where == "layer" else (full.X if where == "X" else full.raw.X)
            ref_var = full.raw.var if where == "raw" else full.var
            with h5py.File(p, "r") as f:
                ref_elem = read_elem(f[key])
            same(self, ref, ref_elem, "read_h5ad vs read_elem")
            for w in workers:
                o, v, X, info = h5read.read_counts(p, layer, workers=w, block=block)
                m = f"{where} {fmt} {layout} workers={w}"
                same(self, X, ref, m)
                pd.testing.assert_frame_equal(o, full.obs); pd.testing.assert_frame_equal(v, ref_var)
                self.assertTrue(o.index.equals(full.obs_names) and v.index.equals(ref_var.index), m)
                self.assertEqual(info["method"] == "fast", expect_fast, f"{m} {info}")

    def test_sparse_all_layouts(self):
        for where in ("layer", "X", "raw"):
            for fmt in ("csr", "csc"):
                for name, lay in LAYOUTS.items():
                    with self.subTest(f"{where} {fmt} {name}"):
                        self.check(where, fmt, lay)

    def test_dense_all_layouts(self):
        for where in ("layer", "X", "raw"):
            for name, lay in LAYOUTS_2D.items():
                with self.subTest(f"{where} dense {name}"):
                    self.check(where, "dense", lay)

    def test_int_dtypes(self):
        for dt in (np.int32, np.uint16, np.int64, np.float64):
            M, obs, var = make("csr", dtype=dt)
            with tempfile.TemporaryDirectory() as t:
                p = Path(t) / "a.h5ad"; a = ad.AnnData(X=M, obs=obs, var=var); a.layers["counts"] = M; a.write_h5ad(p, compression="gzip")
                o, v, X, info = h5read.read_counts(p, "counts", workers=3, block=1000)
                same(self, X, ad.read_h5ad(p).layers["counts"], str(dt)); self.assertEqual(info["method"], "fast")

    def test_small_index_dtypes(self):
        """slim files (uint16 data and indices, int64 indptr): the stored dtypes are kept, as read_elem does"""
        M, obs, var = make("csr")
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "a.h5ad"; ad.AnnData(obs=obs, var=var).write_h5ad(p)
            with h5py.File(p, "r+") as f:
                g = f.require_group("layers").create_group("counts")
                g.attrs["encoding-type"] = "csr_matrix"; g.attrs["encoding-version"] = "0.1.0"; g.attrs["shape"] = np.array(M.shape)
                for k, v in (("data", M.data.astype(np.uint16)), ("indices", M.indices.astype(np.uint16)), ("indptr", M.indptr.astype(np.int64))):
                    g.create_dataset(k, data=v, chunks=(min(len(v), 1000),), compression="gzip", compression_opts=1, shuffle=True)
            with h5py.File(p, "r") as f:
                ref = read_elem(f["layers/counts"])
            for w in (1, 4):
                o, v, X, info = h5read.read_counts(p, "counts", workers=w, block=2000)
                self.assertEqual(info["method"], "fast"); same(self, X, ref, f"workers={w}")
                self.assertEqual(X.indices.dtype, ref.indices.dtype)

    def test_fallbacks(self):
        """layouts the fast path does not handle: the normal reader is used and the reason recorded"""
        for name, lay in {"lzf": dict(chunks=(500,), compression="lzf"), "fletcher32": dict(chunks=(500,), fletcher32=True),
                          "scaleoffset": dict(chunks=(500,), scaleoffset=0)}.items():
            with self.subTest(name):
                M, obs, var = make("csr", dtype=np.int32)
                with tempfile.TemporaryDirectory() as t:
                    p = Path(t) / "a.h5ad"; a = ad.AnnData(X=M, obs=obs, var=var); a.layers["counts"] = M; a.write_h5ad(p)
                    rewrite(p, "layers/counts/data", **lay)
                    o, v, X, info = h5read.read_counts(p, "counts")
                    same(self, X, ad.read_h5ad(p).layers["counts"], name)
                    self.assertEqual(info["method"], "read_elem (fallback)")
                    self.assertIn("filters", info["fallback_reason"])

    def test_unallocated_chunks_fall_back(self):
        M, obs, var = make("csr")
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "a.h5ad"; a = ad.AnnData(X=M, obs=obs, var=var); a.layers["counts"] = M; a.write_h5ad(p)
            with h5py.File(p, "r+") as f:   # only the first chunk written: the rest is the fill value
                d = f["layers/counts/data"]; vals = d[()]; attrs = dict(d.attrs); del f["layers/counts/data"]
                nd = f.create_dataset("layers/counts/data", shape=vals.shape, dtype=vals.dtype, chunks=(100,), fillvalue=0)
                nd[:100] = vals[:100]
            o, v, X, info = h5read.read_counts(p, "counts")
            self.assertEqual(info["method"], "read_elem (fallback)"); self.assertIn("unallocated", info["fallback_reason"])
            with h5py.File(p, "r") as f:
                same(self, X, read_elem(f["layers/counts"]))

    def test_missing_layer(self):
        M, obs, var = make("csr")
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "a.h5ad"; ad.AnnData(X=M, obs=obs, var=var).write_h5ad(p)
            with self.assertRaises(KeyError):
                h5read.read_counts(p, "counts")

    def test_fast_off(self):
        M, obs, var = make("csr")
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "a.h5ad"; a = ad.AnnData(X=M, obs=obs, var=var); a.layers["counts"] = M; a.write_h5ad(p)
            o, v, X, info = h5read.read_counts(p, "counts", fast=False)
            self.assertEqual(info["method"], "read_elem"); same(self, X, ad.read_h5ad(p).layers["counts"])


class TestTrainScriptReaders(unittest.TestCase):
    """scripts/train.py --reader fast gives byte-identical embeddings and weights to --reader anndata (1.2.0), counts in a layer,
    in .X and in .raw (main() called in this process)"""

    def test_fast_equals_anndata(self):
        import contextlib, importlib.util, io, json
        from unittest import mock
        import torch
        root = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location("train_script", root / "scripts" / "train.py")
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        rng = np.random.default_rng(0); n, G = 480, 60
        M = sp.random(n, G, density=0.3, random_state=0, data_rvs=lambda k: rng.integers(1, 50, k)).astype(np.float32).tocsr()
        obs = pd.DataFrame({"donor_id": np.repeat(["d0", "d1", "d2", "d3"], n // 4), "condition": np.tile(["ctrl", "stim"], n // 2)},
                           index=[f"c{i}" for i in range(n)])
        var = pd.DataFrame(index=[f"g{i}" for i in range(G)])
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            a = ad.AnnData(X=(M * 2).tocsr(), obs=obs, var=var); a.layers["counts"] = M; a.write_h5ad(t / "layer.h5ad", compression="gzip")
            ad.AnnData(X=M, obs=obs, var=var).write_h5ad(t / "x.h5ad")
            r = ad.AnnData(X=M, obs=obs, var=var); r.raw = r.copy(); ad.AnnData(X=(M * 2).tocsr()[:, :50], obs=obs, var=var.iloc[:50]).write_h5ad(t / "raw.h5ad")
            with h5py.File(t / "raw.h5ad", "r+") as f, h5py.File(t / "x.h5ad", "r") as g:   # .raw = the counts with all 60 genes
                g.copy("X", f, "raw/X"); g.copy("var", f, "raw/var"); f["raw"].attrs["encoding-type"] = "raw"; f["raw"].attrs["encoding-version"] = "0.1.0"
            for name, layer in (("layer", "counts"), ("x", ""), ("raw", "raw")):
                outs = {}
                for reader in ("fast", "anndata"):
                    out = t / f"out_{name}_{reader}"
                    argv = ["train.py", "--adata", str(t / f"{name}.h5ad"), "--out", str(out), "--counts-layer", layer, "--max-epochs", "1",
                            "--engine", "baseline", "--reader", reader]
                    with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                        mod.main()
                    outs[reader] = out
                    self.assertEqual(json.loads((out / "config.json").read_text())["read"]["reader"], reader)
                with np.load(outs["fast"] / "emb.npz") as f1, np.load(outs["anndata"] / "emb.npz") as f2:   # closed: NFS temp dirs
                    e1, e2 = dict(f1), dict(f2)
                for k in ("z_c", "z_d", "cell_ids", "genes"):
                    self.assertEqual(e1[k].tobytes(), e2[k].tobytes(), f"{name} {k}")
                self.assertEqual(len(e1["genes"]), 60 if name != "layer" else G)
                s1, s2 = (torch.load(o / "model.pt", weights_only=True) for o in (outs["fast"], outs["anndata"]))
                self.assertTrue(all(torch.equal(s1[k], s2[k]) for k in s1), name)


class TestUint16Counts(unittest.TestCase):
    """counts stored as uint16 data with uint16 indices (a compact layout some h5ad writers use): the reader keeps the stored dtypes,
    and scripts/train.py trains on them without overflow (row sums above 65535, a count of 65535) and gives the same embeddings and
    weights as the same counts stored as int32 data / int32 indices. Both readers; the original loop, and the fast engine on a GPU."""

    def test_uint16_trains(self):
        import contextlib, importlib.util, io
        from unittest import mock
        import torch
        root = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location("train_script", root / "scripts" / "train.py")
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        rng = np.random.default_rng(1); n, G = 480, 60
        M = sp.random(n, G, density=0.3, random_state=1, data_rvs=lambda k: rng.integers(1, 50, k)).astype(np.int32).tocsr()
        M = M.tolil(); M[0, :20] = 60000; M[1, 5] = 65535; M = M.tocsr(); M.sort_indices()   # row sums > 65535 and the uint16 maximum
        self.assertGreater(int(M.sum(1).max()), 2 ** 20)
        obs = pd.DataFrame({"donor_id": np.repeat(["d0", "d1", "d2", "d3"], n // 4), "condition": np.tile(["ctrl", "stim"], n // 2)},
                           index=[f"c{i}" for i in range(n)])
        var = pd.DataFrame(index=[f"g{i}" for i in range(G)])
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            a = ad.AnnData(X=M.astype(np.float32), obs=obs, var=var); a.layers["counts"] = M; a.write_h5ad(t / "i32.h5ad")
            a.write_h5ad(t / "u16.h5ad")
            with h5py.File(t / "u16.h5ad", "r+") as f:
                for key in ("data", "indices"):
                    k = f"layers/counts/{key}"; v = f[k][()]; del f[k]; f.create_dataset(k, data=v.astype(np.uint16))
            for reader in ("fast", "anndata"):
                X = h5read.load(t / "u16.h5ad", "counts", reader=reader)[0].X
                self.assertEqual((X.data.dtype, X.indices.dtype), (np.dtype(np.uint16), np.dtype(np.uint16)), reader)
                self.assertEqual((X != M).nnz, 0, reader)
            engines = ["baseline"] + (["fast"] if torch.cuda.is_available() else [])
            for engine in engines:
                for reader in ("fast", "anndata"):
                    outs = {}
                    for name in ("u16", "i32"):
                        out = outs[name] = t / f"out_{engine}_{reader}_{name}"
                        argv = ["train.py", "--adata", str(t / f"{name}.h5ad"), "--out", str(out), "--max-epochs", "2",
                                "--engine", engine, "--reader", reader]
                        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                            mod.main()
                    with np.load(outs["u16"] / "emb.npz") as f1, np.load(outs["i32"] / "emb.npz") as f2:
                        e1, e2 = dict(f1), dict(f2)
                    self.assertTrue(np.isfinite(e1["z_c"]).all() and np.isfinite(e1["z_d"]).all(), (engine, reader))
                    for k in ("z_c", "z_d", "cell_ids"):
                        self.assertEqual(e1[k].tobytes(), e2[k].tobytes(), (engine, reader, k))
                    s1, s2 = (torch.load(o / "model.pt", weights_only=True) for o in (outs["u16"], outs["i32"]))
                    self.assertTrue(all(torch.isfinite(v).all() for v in s1.values() if v.is_floating_point()), (engine, reader))
                    self.assertTrue(all(torch.equal(s1[k], s2[k]) for k in s1), (engine, reader))


if __name__ == "__main__":
    unittest.main()

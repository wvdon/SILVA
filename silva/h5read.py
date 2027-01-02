"""Fast reader for what SILVA needs from an h5ad: obs, var and one count matrix (no X when the counts are a layer, no obsm/uns/...).

The count arrays are read with large contiguous reads straight into the output arrays, optionally by several threads:
  * the byte position of every HDF5 chunk comes from the chunk index (h5py DatasetID.chunk_iter / get_chunk_info); chunks that
    are adjacent in the file and in the array are merged into one read;
  * uncompressed data: os.preadv into the final numpy buffer (no intermediate copy, no per-chunk HDF5 call);
  * gzip (deflate) and shuffle filtered chunks: raw chunk bytes read in large ranges, decompressed / unshuffled by the threads
    (zlib releases the GIL);
  * anything else (other filters, virtual / external / compact storage, missing chunks, non-numeric dtypes, a chunk whose filter
    was skipped in a way we do not handle, a file-level error) falls back to the normal reader (anndata read_elem / h5py) for that
    array, and the reason is recorded.
The result is the same matrix as anndata's reader: same class, dtypes, shape, index order and values (tests/test_h5read.py).
"""
from __future__ import annotations

import os
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np


BLOCK = 64 << 20            # bytes per read request
WORKERS = 4                 # parallel readers; raise with --read-workers / workers= if the disk allows it
GZIP, SHUFFLE = h5py.h5z.FILTER_DEFLATE, h5py.h5z.FILTER_SHUFFLE


def read_elem(elem):
    """anndata's element reader (imported lazily, so `import silva` does not import anndata)"""
    try:
        from anndata.io import read_elem as r
    except ImportError:  # anndata < 0.11
        from anndata.experimental import read_elem as r
    return r(elem)


class Unsupported(Exception):
    """layout not understood by the fast path (the caller falls back to the normal reader)"""


# ------------------------------------------------------------------------------------------------------------ chunk index
def _chunk_table(d: h5py.Dataset):
    """(logical offsets [n, ndim], filter masks [n], file offsets [n], stored sizes [n]) of all allocated chunks, in file order."""
    rows = []
    if hasattr(d.id, "chunk_iter"):
        try:
            d.id.chunk_iter(lambda s: rows.append((s.chunk_offset, s.filter_mask, s.byte_offset, s.size)))
        except Exception:   # older HDF5 without H5Dchunk_iter
            rows = []
    if not rows:
        for i in range(d.id.get_num_chunks()):
            s = d.id.get_chunk_info(i)
            rows.append((s.chunk_offset, s.filter_mask, s.byte_offset, s.size))
    if not rows:
        return None
    off = np.array([r[0] for r in rows], dtype=np.int64).reshape(len(rows), -1)
    mask = np.array([r[1] for r in rows], dtype=np.int64)
    pos = np.array([r[2] for r in rows], dtype=np.int64)
    size = np.array([r[3] for r in rows], dtype=np.int64)
    o = np.argsort(pos, kind="stable")
    return off[o], mask[o], pos[o], size[o]


def _filters(d: h5py.Dataset):
    dc = d.id.get_create_plist()
    return [dc.get_filter(i)[0] for i in range(dc.get_nfilters())]


def _check(d: h5py.Dataset):
    if d.dtype.kind not in "biuf" or d.dtype.fields is not None:
        raise Unsupported(f"dtype {d.dtype}")
    if not d.dtype.isnative:
        raise Unsupported(f"non-native byte order {d.dtype.str}")
    if d.is_virtual:
        raise Unsupported("virtual dataset")
    dc = d.id.get_create_plist()
    if dc.get_external_count():
        raise Unsupported("external storage")
    layout = dc.get_layout()
    if layout not in (h5py.h5d.CONTIGUOUS, h5py.h5d.CHUNKED):
        raise Unsupported(f"layout {layout} (compact)")
    flt = _filters(d)
    if any(f not in (GZIP, SHUFFLE) for f in flt):
        raise Unsupported(f"filters {flt}")
    if flt.count(SHUFFLE) > 1 or flt.count(GZIP) > 1:
        raise Unsupported(f"filters {flt}")
    return layout, flt


# ------------------------------------------------------------------------------------------------------------ raw reads
def _pread_into(fd, buf: memoryview, pos: int):
    """fill buf from file position pos (loops over short reads)"""
    done, n = 0, len(buf)
    while done < n:
        k = os.preadv(fd, [buf[done:]], pos + done)
        if k <= 0:
            raise OSError(f"short read at {pos + done}")
        done += k


def _split(ranges, block):
    """split (file_pos, out_byte_pos, nbytes) ranges into pieces of at most `block` bytes"""
    out = []
    for fp, op, nb in ranges:
        for s in range(0, nb, block):
            out.append((fp + s, op + s, min(block, nb - s)))
    return out


def _unshuffle(raw: bytes, itemsize: int) -> np.ndarray:
    a = np.frombuffer(raw, dtype=np.uint8)
    n = len(a) // itemsize
    head = a[: n * itemsize].reshape(itemsize, n).T.reshape(-1)
    return np.concatenate([head, a[n * itemsize:]]) if len(a) % itemsize else head


def read_dataset(f: h5py.File, d: h5py.Dataset, workers: int = WORKERS, block: int = BLOCK, stats: dict | None = None) -> np.ndarray:
    """the whole dataset as a numpy array (same dtype and shape as d[()]); raises Unsupported if the layout is not handled."""
    layout, flt = _check(d)
    out = np.empty(d.shape, dtype=d.dtype)
    if out.nbytes == 0:
        return out
    isz = d.dtype.itemsize
    ob = memoryview(out.reshape(-1).view(np.uint8))
    path = f.filename
    fd = os.open(path, os.O_RDONLY)
    t0 = time.time()
    try:
        if layout == h5py.h5d.CONTIGUOUS:
            pos = d.id.get_offset()
            if pos is None:
                raise Unsupported("contiguous storage not allocated")
            pieces = _split([(pos, 0, out.nbytes)], block)
            with ThreadPoolExecutor(max(1, workers)) as ex:
                list(ex.map(lambda p: _pread_into(fd, ob[p[1]:p[1] + p[2]], p[0]), pieces))
            kind = "contiguous"
        else:
            ti = time.time(); tab = _chunk_table(d)
            if stats is not None:
                stats["index_seconds"] = time.time() - ti
            cshape = np.array(d.chunks, dtype=np.int64)
            shape = np.array(d.shape, dtype=np.int64)
            n_expected = int(np.prod(-(-shape // cshape)))
            if tab is None or len(tab[0]) != n_expected:
                raise Unsupported("unallocated chunks (fill value)")
            off, mask, pos, size = tab
            if not flt:
                kind = "chunked-raw"
                if d.ndim != 1:
                    _read_chunks_nd(fd, out, d, off, mask, pos, size, [], workers, block)
                else:
                    cs = int(cshape[0])
                    o = np.argsort(off[:, 0])
                    off1, pos1 = off[o, 0], pos[o]
                    need = np.minimum(cs, shape[0] - off1) * isz           # bytes of each chunk inside the array
                    # merge chunks adjacent in the array and in the file (full chunks only, so the padding of a chunk never
                    # lands in the output)
                    ranges = []
                    start = 0
                    for i in range(1, len(off1) + 1):
                        if i == len(off1) or pos1[i] != pos1[i - 1] + cs * isz or off1[i] != off1[i - 1] + cs or need[i - 1] != cs * isz:
                            ranges.append((int(pos1[start]), int(off1[start]) * isz, int((off1[i - 1] - off1[start]) * isz + need[i - 1])))
                            start = i
                    pieces = _split(ranges, block)
                    if stats is not None:
                        stats.update(merged_ranges=len(ranges), read_requests=len(pieces))
                    with ThreadPoolExecutor(max(1, workers)) as ex:
                        list(ex.map(lambda p: _pread_into(fd, ob[p[1]:p[1] + p[2]], p[0]), pieces))
            else:
                kind = "chunked-" + "+".join({GZIP: "gzip", SHUFFLE: "shuffle"}[x] for x in flt)
                _read_chunks_nd(fd, out, d, off, mask, pos, size, flt, workers, block)
    finally:
        os.close(fd)
    if stats is not None:
        stats.update(kind=kind, nbytes=int(out.nbytes), seconds=time.time() - t0)
    return out


def _read_chunks_nd(fd, out, d, off, mask, pos, size, flt, workers, block):
    """general chunk path: raw chunk bytes read in merged file ranges, filters undone, chunks placed into `out`."""
    cshape = tuple(d.chunks); isz = d.dtype.itemsize; shape = out.shape
    # group consecutive chunks (file order) into ranges of about `block` bytes that are contiguous in the file
    groups, cur, cur_end = [], [], None
    for i in range(len(pos)):
        if cur and (pos[i] != cur_end or cur_end - pos[cur[0]] >= block):
            groups.append(cur); cur = []
        cur.append(i); cur_end = int(pos[i] + size[i])
    if cur:
        groups.append(cur)

    def decode(raw: bytes, m: int) -> np.ndarray:
        # HDF5 applies the pipeline in order on write; undo in reverse. bit j of the mask set = filter j was skipped
        for j in reversed(range(len(flt))):
            if m >> j & 1:
                continue
            if flt[j] == GZIP:
                raw = zlib.decompress(raw)
            else:
                raw = _unshuffle(raw, isz).tobytes()
        a = np.frombuffer(raw, dtype=d.dtype)
        if a.size != int(np.prod(cshape)):
            raise Unsupported(f"chunk decodes to {a.size} elements, expected {int(np.prod(cshape))}")
        return a.reshape(cshape)

    def work(g):
        p0 = int(pos[g[0]]); n = int(pos[g[-1]] + size[g[-1]] - p0)
        buf = bytearray(n); _pread_into(fd, memoryview(buf), p0)
        for i in g:
            a = decode(bytes(buf[int(pos[i]) - p0:int(pos[i] + size[i]) - p0]), int(mask[i]))
            sl = tuple(slice(int(o), int(min(o + c, s))) for o, c, s in zip(off[i], cshape, shape))
            out[sl] = a[tuple(slice(0, x.stop - x.start) for x in sl)]

    with ThreadPoolExecutor(max(1, workers)) as ex:
        list(ex.map(work, groups))


# ------------------------------------------------------------------------------------------------------------ elements
def _encoding(g):
    e = g.attrs.get("encoding-type", "")
    return e.decode() if isinstance(e, bytes) else str(e)


def read_matrix(f: h5py.File, key: str, workers: int = WORKERS, block: int = BLOCK, info: dict | None = None, fast: bool = True):
    """the matrix element `key` (a csr/csc group or a dense dataset) as anndata's read_elem returns it."""
    import scipy.sparse as sp
    el = f[key]
    info = {} if info is None else info
    if not fast:
        info["method"] = "read_elem"; return read_elem(el)
    try:
        if isinstance(el, h5py.Dataset):
            if el.ndim != 2:
                raise Unsupported(f"dense element with {el.ndim} dims")
            st = {}; X = read_dataset(f, el, workers, block, st); info.update(method="fast", parts={"dense": st})
            return X
        enc = _encoding(el)
        if enc not in ("csr_matrix", "csc_matrix"):
            raise Unsupported(f"encoding {enc!r}")
        parts, arrs = {}, {}
        for name in ("data", "indices", "indptr"):
            st = {}; arrs[name] = read_dataset(f, el[name], workers, block, st); parts[name] = st
        shape = tuple(int(x) for x in el.attrs["shape"])
        cls = read_elem_type(el) or (sp.csr_matrix if enc == "csr_matrix" else sp.csc_matrix)
        # assembled as anndata does (empty matrix, then the three arrays): the stored dtypes are kept, e.g. uint16 indices, which the
        # (data, indices, indptr) constructor would convert to int32
        X = cls(shape, dtype=arrs["data"].dtype)
        X.data, X.indices, X.indptr = arrs["data"], arrs["indices"], arrs["indptr"]
        info.update(method="fast", parts=parts)
        return X
    except Unsupported as e:
        info.update(method="read_elem (fallback)", fallback_reason=str(e))
        return read_elem(el)


def read_elem_type(el):
    """the sparse class anndata's read_elem returns for this group (csr_matrix/csc_matrix, or the *_array classes when anndata is
    configured for them); None = use the scipy matrix class."""
    try:
        import anndata as ad
        if getattr(getattr(ad, "settings", None), "use_sparse_array_on_read", False):
            import scipy.sparse as sp
            return sp.csr_array if _encoding(el) == "csr_matrix" else sp.csc_array
    except Exception:
        pass
    return None


def resolve_key(counts_layer: str | None):
    """(matrix key, var key): 'counts' -> layers/counts; None or '' -> X; 'raw' or 'raw.X' -> raw/X with raw/var."""
    if not counts_layer:
        return "X", "var"
    if counts_layer in ("raw", "raw.X", "raw/X"):
        return "raw/X", "raw/var"
    return f"layers/{counts_layer}", "var"


def read_counts(path, counts_layer: str | None = "counts", workers: int = WORKERS, block: int = BLOCK, fast: bool = True):
    """(obs DataFrame, var DataFrame, count matrix, info) from an h5ad, reading only obs, var and the count matrix."""
    key, vkey = resolve_key(counts_layer)
    info = dict(key=key, var_key=vkey, workers=workers, block=block)
    t0 = time.time()
    with h5py.File(path, "r") as f:
        if key not in f:
            raise KeyError(f"{key} not in {path} (counts_layer={counts_layer!r})")
        obs = read_elem(f["obs"]); var = read_elem(f[vkey])
        t1 = time.time()
        X = read_matrix(f, key, workers, block, info, fast)
    info.update(seconds_obs_var=t1 - t0, seconds_matrix=time.time() - t1, seconds=time.time() - t0)
    return obs, var, X, info


def load(path, counts_layer: str | None = "counts", reader: str = "fast", workers: int = WORKERS):
    """(AnnData with obs, var and the counts as .X, read info). Pass counts_layer=None to silva.fit afterwards.
    reader="fast": only obs, var and the counts are read (read_counts); "anndata": anndata.read_h5ad of the whole file, then the same
    AnnData is built from it (1.2.0 behaviour of scripts/train.py)."""
    import anndata as ad
    t0 = time.time()
    if reader == "anndata":
        a = ad.read_h5ad(path)
        key, _ = resolve_key(counts_layer)
        X, var = (a.X, a.var) if key == "X" else ((a.raw.X, a.raw.var) if key == "raw/X" else (a.layers[counts_layer], a.var))
        return ad.AnnData(X=X, obs=a.obs, var=var), dict(reader="anndata", key=key, seconds=time.time() - t0)
    if reader != "fast":
        raise ValueError("reader must be 'fast' or 'anndata'")
    obs, var, X, info = read_counts(path, counts_layer, workers=workers)
    return ad.AnnData(X=X, obs=obs, var=var), dict(info, reader="fast")

"""Where the counts of the fast engine live (dense / sparse-gpu / cpu-stream); the minibatch given to the model is the same
dense float32 [B, G] count matrix in every mode (bit-identical; tests/test_storage.py).

Compact rows (host): int64 row pointers (N+1); gene index as the int16 bit pattern of uint16 when G <= 65536 (else int32);
value as the int16 bit pattern of uint16 when every value is an integer in [0, 65535] (else int32 for integers, float32 otherwise).
torch 2.5 has no CUDA indexing for uint16 ("index_cuda not implemented for UInt16"), hence the int16 bit pattern, widened with & 0xFFFF.
No library sparse tensor ever holds the whole matrix (total nnz passes 2^31 at ~3M cells): row pointers are int64 and a batch is
gathered with plain index arithmetic, then scattered into a zero dense batch (index_put_, unique positions -> deterministic).
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse as sp
import torch

U16, I32, F32 = "u16", "i32", "f32"


class Compact:
    """Host compact CSR rows."""

    def __init__(self, indptr, col, val, G, col_kind, val_kind, lib=None):
        self.indptr, self.col, self.val, self.G = indptr, col, val, int(G)
        self.col_kind, self.val_kind = col_kind, val_kind
        self.N = len(indptr) - 1
        self._lib = lib

    @classmethod
    def from_csr(cls, X: sp.csr_matrix):
        X = X.tocsr()
        if not X.has_canonical_format:
            X = X.copy(); X.sum_duplicates()
        N, G = X.shape
        indptr = X.indptr.astype(np.int64)
        if G <= 65536:
            col, ck = X.indices.astype(np.uint16).view(np.int16), U16
        else:
            col, ck = X.indices.astype(np.int32), I32
        d = X.data
        isint = bool(np.all(np.isfinite(d))) and np.array_equal(d, np.floor(d))
        if isint and (len(d) == 0 or (d.min() >= 0 and d.max() <= 65535)):
            val, vk = d.astype(np.uint16).view(np.int16), U16
        elif isint and np.abs(d).max() < 2 ** 31:
            val, vk = d.astype(np.int32), I32
        else:
            val, vk = d.astype(np.float32), F32
        return cls(indptr, col, val, G, ck, vk)

    def host_val64(self, a, b):
        v = self.val[a:b]
        return (v.view(np.uint16) if self.val_kind == U16 else v).astype(np.float64)

    @property
    def nnz(self):
        return int(self.indptr[-1])

    def lib(self, rows_per_chunk: int = 200_000):
        """row sums in float64 (exact for integer counts), chunked (no nnz-sized float64 temporary)."""
        if self._lib is None:
            out = np.zeros(self.N, dtype=np.float64)
            for lo in range(0, self.N, rows_per_chunk):
                hi = min(lo + rows_per_chunk, self.N); a, b = self.indptr[lo], self.indptr[hi]
                cs = np.concatenate([[0.0], np.cumsum(self.host_val64(a, b))])
                out[lo:hi] = cs[self.indptr[lo + 1:hi + 1] - a] - cs[self.indptr[lo:hi] - a]
            self._lib = out
        return self._lib

    def repeat(self, k: int):
        """k stacked copies of all rows (scale tests only; in memory)."""
        nnz = self.nnz
        indptr = np.empty(k * self.N + 1, dtype=np.int64)
        for i in range(k):
            indptr[i * self.N:(i + 1) * self.N] = self.indptr[:-1] + i * nnz
        indptr[-1] = k * nnz
        return Compact(indptr, np.tile(self.col, k), np.tile(self.val, k), self.G, self.col_kind, self.val_kind,
                       None if self._lib is None else np.tile(self._lib, k))

    def bytes(self):
        return self.indptr.nbytes + self.col.nbytes + self.val.nbytes

    def row_slice_csr(self, lo, hi):
        a, b = self.indptr[lo], self.indptr[hi]
        col = self.col[a:b].view(np.uint16).astype(np.int64) if self.col_kind == U16 else self.col[a:b].astype(np.int64)
        val = (self.val[a:b].view(np.uint16) if self.val_kind == U16 else self.val[a:b]).astype(np.float32)
        return self.indptr[lo:hi + 1] - a, col, val


def dec_col(t, kind):
    return (t.to(torch.int64) & 0xFFFF) if kind == U16 else t.to(torch.int64)


def dec_val(t, kind):
    if kind == U16:
        return (t.to(torch.int32) & 0xFFFF).to(torch.float32)
    return t.to(torch.float32)


def scatter_dense(B, G, lens, col, val, total, device):
    out = torch.zeros((B, G), dtype=torch.float32, device=device)
    if total:
        rowid = torch.repeat_interleave(torch.arange(B, device=device), lens, output_size=total)
        out.index_put_((rowid, col), val)
    return out


class SparseGPU:
    """compact rows on the GPU."""

    def __init__(self, c: Compact, device):
        self.c, self.device, self.G = c, device, c.G
        self.indptr = torch.as_tensor(c.indptr, device=device)
        self.col = torch.as_tensor(c.col, device=device)
        self.val = torch.as_tensor(c.val, device=device)

    def bytes(self):
        return sum(t.numel() * t.element_size() for t in (self.indptr, self.col, self.val))

    def gather_parts(self, idx, idx_np=None):
        starts = self.indptr[idx]; lens = self.indptr[idx + 1] - starts
        if idx_np is not None:
            total = int((self.c.indptr[idx_np + 1] - self.c.indptr[idx_np]).sum())     # host: no device sync
        else:
            total = int(lens.sum())
        B = idx.shape[0]
        if total == 0:
            return B, lens, None, None, 0
        excl = torch.cumsum(lens, 0) - lens
        rowid = torch.repeat_interleave(torch.arange(B, device=self.device), lens, output_size=total)
        pos = torch.arange(total, device=self.device) + (starts - excl)[rowid]
        return B, lens, self.col[pos], self.val[pos], total

    def rows(self, idx, idx_np=None):
        B, lens, c, v, total = self.gather_parts(idx, idx_np)
        if total == 0:
            return torch.zeros((B, self.G), dtype=torch.float32, device=self.device)
        return scatter_dense(B, self.G, lens, dec_col(c, self.c.col_kind), dec_val(v, self.c.val_kind), total, self.device)

    def rows_csr_lib(self, idx, idx_np=None):
        """library route (benchmark): per-batch torch.sparse_csr_tensor + to_dense."""
        B, lens, c, v, total = self.gather_parts(idx, idx_np)
        crow = torch.cat([torch.zeros(1, dtype=torch.int64, device=self.device), torch.cumsum(lens, 0)])
        return torch.sparse_csr_tensor(crow, dec_col(c, self.c.col_kind), dec_val(v, self.c.val_kind), size=(B, self.G)).to_dense()


class CPUStream:
    """compact rows in host memory; each batch gathered on the CPU into pinned staging buffers (background threads), copied to the GPU
    with non_blocking and scattered there with the same code as SparseGPU."""

    def __init__(self, c: Compact, device, workers: int = 2):
        self.c, self.device, self.G = c, device, c.G
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self._ip = c.indptr

    def bytes(self):
        return 0

    def host_gather(self, idx_np):
        s = self._ip[idx_np]; e = self._ip[idx_np + 1]; lens = e - s; total = int(lens.sum())
        colb = torch.empty(total, dtype=torch.from_numpy(self.c.col[:0]).dtype, pin_memory=True)
        valb = torch.empty(total, dtype=torch.from_numpy(self.c.val[:0]).dtype, pin_memory=True)
        if total:
            sl, el = s.tolist(), e.tolist(); col, val = self.c.col, self.c.val
            np.concatenate([col[a:b] for a, b in zip(sl, el)], out=colb.numpy())
            np.concatenate([val[a:b] for a, b in zip(sl, el)], out=valb.numpy())
        lensb = torch.from_numpy(lens.astype(np.int64)).pin_memory()
        return lensb, colb, valb, total

    def prefetch(self, idx_np):
        return self.pool.submit(self.host_gather, np.asarray(idx_np))

    def rows(self, idx, idx_np=None, fut=None):
        if fut is None:
            if idx_np is None:
                idx_np = idx.cpu().numpy()
            h = self.host_gather(np.asarray(idx_np))
        else:
            h = fut.result()
        lensb, colb, valb, total = h
        B = lensb.shape[0]
        lens = lensb.to(self.device, non_blocking=True)
        if total == 0:
            return torch.zeros((B, self.G), dtype=torch.float32, device=self.device)
        c = colb.to(self.device, non_blocking=True); v = valb.to(self.device, non_blocking=True)
        return scatter_dense(B, self.G, lens, dec_col(c, self.c.col_kind), dec_val(v, self.c.val_kind), total, self.device)


def dense_bytes(N, G):
    return N * G * 4


def sparse_gpu_bytes(c: Compact):
    return c.bytes()

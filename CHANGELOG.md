# Changelog

## 1.2.0

Same model, parameters and loss as 1.1.

- **Faster training engine** (`silva/fast.py`), used by default on a CUDA GPU with the default architecture. Same algorithm as 1.1,
  not bit-identical to it. `engine="baseline"` gives the 1.1 training loop; CPU runs, `method="scdisinfact"` and non-default
  architecture settings use that loop automatically.
- **Two modes** (`silva.fit(mode=...)`, `scripts/train.py --mode`): `standard` (default) keeps the 1.1 schedule; `fast` makes
  fewer passes over large data sets: min(1.1 passes, max(8, round(400 * 20000 / cells))). All training cells are used in both.
- **Count storage** (`silva/storage.py`, `storage=` / `--storage`): `auto` (default) keeps the counts dense on the GPU, sparse on
  the GPU, or in CPU memory, depending on the GPU memory. It never changes the number of passes.
- `config.json` now also records `batch_zc_ref`. A user-supplied split must cover every cell.
- In `fast` mode `best_epoch` counts optimizer steps, and `stopped_epoch` is None.

Known limits: the fast engine needs a CUDA GPU and the default architecture; non-integer counts need dense storage; the accuracy of
`fast` mode has not been checked on real data above one million cells.

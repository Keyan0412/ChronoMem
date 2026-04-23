# ChronoMem

ChronoMem is a monorepo for long-dialogue memory construction, storage, retrieval, and evaluation work.

## Layout

- `src/chronomem/`
  Upstream memory-construction package code.
- `tests/`
  Package tests.
- `scripts/`
  Runnable entrypoints for demos and data export.
- `examples/`
  Minimal usage examples.
- `docs/`
  Project and package documentation.
- `outputs/`
  Generated local artifacts.

## Current Packages

### `chronomem`

The upstream package turns a long dialogue into:

- candidate boundaries
- finalized segments
- normalized episodic memory records
- JSONL-backed memory stores
- sparse, hybrid, and Elasticsearch-backed retrieval

Its import path remains:

```python
from chronomem import DialogueMemoryConstructor
```

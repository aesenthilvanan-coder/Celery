# API reference

- `GET /health` — liveness.
- `GET /context/cell-types` — `CELL_TYPE_REGISTRY` map.
- `POST /evaluate` — body `{ "sequence": "...", "cell_type": "keratinocyte", "rna_sequence": "" }`.
- `POST /design` — body matches `DesignRequest` schema.

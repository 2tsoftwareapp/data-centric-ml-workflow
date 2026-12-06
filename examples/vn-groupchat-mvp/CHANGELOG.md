# Dataset Changelog

## v1.0.0

- **Note**: Initial MVP dataset (611 scored Vietnamese group-chat samples, threshold 0.85)
- **Source**: `examples/vn-groupchat-mvp/scored/scored_vn_groupchat.jsonl` (sha256: `1ceca1de75f77969c8ec6f06d1db1c85e617da57572a14a97beacc3b56edce13`)
- **Stratify by**: `tone` | **Seed**: `42`
- **Frozen test preserved**: `no`
- **Counts**: total=611, train=428, val=92, test=91
- **Split SHA-256**:
  - `train.jsonl`: `da4cb2c0f8dba385e74b5cd601d01e2fa329165daf45688aa071421f96504482`
  - `val.jsonl`: `8ef8cf63536bccbbf9d9d84a8f712fbdc9ee376302d5236d84c05843e73372a1`
  - `test.jsonl`: `56e74f0237a078b611995500a625e9b6a128fffcf1fb3d4b9c96ee9418ab8137`
- **Tone distribution**:
  - `train`: formal=137, informal=155, teencode=136
  - `val`: formal=30, informal=33, teencode=29
  - `test`: formal=29, informal=33, teencode=29

## v1.1.0

- **Note**: Dataset v1.1.0 (threshold 0.85) — scaled to 2,100 raw samples across 20 topics (1,462 kept). **Re-frozen test set:** `test.jsonl` was re-frozen to expand from 91 to 218 turns (`>= 200` requirement in `README.md`), so `v1.0.0` and `v1.1.0` evaluation metrics are **not directly comparable**. Subsequent `v1.2.x` iterations will preserve `v1.1.0/test.jsonl` via `--frozen-test`.
- **Source**: `examples/vn-groupchat-mvp/scored/scored_vn_groupchat.jsonl` (sha256: `662c1a082f5baee05da3d847490b69c34d7a847bfd68ec9b13a509a48595f3f0`)
- **Stratify by**: `tone` | **Seed**: `42`
- **Frozen test preserved**: `no`
- **Counts**: total=1462, train=1023, val=221, test=218
- **Split SHA-256**:
  - `train.jsonl`: `a3b9dfcd892f8e40b2caa259203b1f2d8a7a2b03b410f35291f0fa76662528c6`
  - `val.jsonl`: `c5f35d1ee090365bcb181b7a7ee1f310775ea7c776be2f924bec9a5185bb15ab`
  - `test.jsonl`: `178dc0f697bc713f848524cdb86712aa92f38c280ac43c52fcc8d43e4280389f`
- **Tone distribution**:
  - `train`: formal=324, informal=366, teencode=333
  - `val`: formal=70, informal=79, teencode=72
  - `test`: formal=69, informal=78, teencode=71

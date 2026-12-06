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

- **Note**: Dataset v1.1.0 (threshold 0.85) — scaled to 2,100 raw samples across 20 topics (1,488 kept). **Re-frozen test set:** `test.jsonl` was re-frozen once from `v1.0.0`'s 91-turn prototype split to reach the locked `>= 200`-turn floor (`222` turns), so `v1.0.0` and `v1.1.0` evaluation metrics are **not directly comparable**. Subsequent `v1.2.x` versions should pass `--frozen-test examples/vn-groupchat-mvp/versions/v1.1.0/test.jsonl` to `scripts.versioner`.
- **Source**: `examples/vn-groupchat-mvp/scored/scored_vn_groupchat.jsonl` (sha256: `e050044138ad5d21eee99a77a8db175d338b218780c15c71c5fd639e738f09a2`)
- **Stratify by**: `tone` | **Seed**: `42`
- **Frozen test preserved**: `no`
- **Counts**: total=1488, train=1042, val=224, test=222
- **Split SHA-256**:
  - `train.jsonl`: `1dc57b0cdb5feb919be8a5a009ace84bce6a9f4e2a21378aab10860a15f6e371`
  - `val.jsonl`: `8020997379be2953be614367e0b7d96b9a5640b0a10e1103e0817bfd17c0debc`
  - `test.jsonl`: `e786c99bb2b71c20ff0ecb4d0571fabba526d907eadf59e4d792e3f1e12d7055`
- **Tone distribution**:
  - `train`: formal=344, informal=370, teencode=328
  - `val`: formal=74, informal=79, teencode=71
  - `test`: formal=73, informal=79, teencode=70

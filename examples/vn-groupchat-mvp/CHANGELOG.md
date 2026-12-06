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

- **Note**: Dataset v1.1.0 (threshold 0.85) — scaled to 2,100 raw samples across 20 topics. **Re-frozen test set:** `test.jsonl` was re-frozen once from `v1.0.0`'s 91-turn prototype split to reach the locked `>= 200`-turn floor, so `v1.0.0` and `v1.1.0` evaluation metrics are **not directly comparable**. Subsequent `v1.2.x` versions should pass `--frozen-test examples/vn-groupchat-mvp/versions/v1.1.0/test.jsonl` to `scripts.versioner`.
- **Source**: `examples/vn-groupchat-mvp/scored/scored_vn_groupchat.jsonl` (sha256: `5467bb4821549909f9e388e047b1f09a26ad6a95723d568923de729e92faf412`)
- **Stratify by**: `tone` | **Seed**: `42`
- **Frozen test preserved**: `no`
- **Counts**: total=1449, train=1014, val=218, test=217
- **Split SHA-256**:
  - `train.jsonl`: `0f56699c7f5a4e6da2b68d48ff3017aafe11bec9b966269746df5030ff05ffd9`
  - `val.jsonl`: `88bec15ee530a9600d556dcaff30f203a17f86f80b63024d5480f1d40f2c8c97`
  - `test.jsonl`: `1b1258eb90d87cfcc6b44f429feeb8b5ef968697bc2078b02b4d624fbdd331ba`
- **Tone distribution**:
  - `train`: formal=330, informal=359, teencode=325
  - `val`: formal=71, informal=77, teencode=70
  - `test`: formal=70, informal=77, teencode=70

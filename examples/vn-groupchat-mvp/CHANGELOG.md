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

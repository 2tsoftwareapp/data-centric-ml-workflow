# Dataset Changelog

## v1.0.0

- **Note**: Initial MVP dataset (602 scored Vietnamese group-chat samples, threshold 0.85)
- **Source**: `examples/vn-groupchat-mvp/scored/scored_vn_groupchat.jsonl` (sha256: `e028aab59e5a0020aba155876342e3cb3d4b2e1b0cea7e779aaad50641e74527`)
- **Stratify by**: `tone` | **Seed**: `42`
- **Frozen test preserved**: `no`
- **Counts**: total=602, train=421, val=91, test=90
- **Split SHA-256**:
  - `train.jsonl`: `19d7da108be2df88e10fe013359a5a1eed9193c7630887dc914243a9da803c36`
  - `val.jsonl`: `5979df3ca84ce983b80dc4e1c8e4d1523144b1bbd0216a5f9a938a08bd6f2b37`
  - `test.jsonl`: `1b2268e4dbcd355195c01cbe34a7811a99240c15bc835e9e2343c02e7f3c8044`
- **Tone distribution**:
  - `train`: formal=138, informal=148, teencode=135
  - `val`: formal=30, informal=32, teencode=29
  - `test`: formal=29, informal=32, teencode=29

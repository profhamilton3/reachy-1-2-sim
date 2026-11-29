# Vendored disposition spec files

`spec_v1.yaml` and `spec_v2.yaml` are copied byte for byte from `profhamilton3/reachy-tabletop-ai`,
`config/disposition/`, at `bf71a08971de0fee42bee5b382c29ac79eb119eb`. They are data for grading a
`disposition_decision.v1` decision: design id -> spec disposition, and the scoring costs. The sim never edits them.
`SHA256SUMS` pins them; `tests/unit/test_disposition_contract_vendored.py` checks it.

A decision names the spec it was made under in `policy.spec_sha256`. Upstream (`reasoner/policy.py`, `_read`) computes
that as the SHA-256 of the spec file's exact raw bytes (no normalisation), so it equals the digest in `SHA256SUMS`:

- `spec_v1.yaml`: 9797aa81c40c687e548bf14f7df7d29494a55eba3b8ee51d13026a25945fe9ac
- `spec_v2.yaml` (upstream default; height tolerance +-8 mm): c9194398c3e7d7521b2dcddc2c2a431f44dcfdfed53ad1dbaf18d276951b3a30

To update: copy the new files, update `SHA256SUMS` and the commit above.

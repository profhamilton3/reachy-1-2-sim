# Vendored golden fixtures

`valid/`, `invalid/` and `README.md` are copied byte for byte from `profhamilton3/reachy-tabletop-ai`,
`tests/fixtures/disposition/`, at `bf71a08971de0fee42bee5b382c29ac79eb119eb` (the contract last changed in
`1c6ed69f21548f3587f11128f76233a6c23c2905`). `SHA256SUMS` (made here, at the copy) pins them;
`tests/unit/test_disposition_contract_vendored.py` checks it. Set `TABLETOP_AI_REPO` to a tabletop checkout to also
compare against upstream file by file. The validator they exercise is `native_mujoco/disposition_contract.py`.

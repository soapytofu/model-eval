# Vendored upstream data

The files under `data/tau2/` are byte-for-byte copies from
[sierra-research/tau2-bench](https://github.com/sierra-research/tau2-bench)
at release **v2.0.0**, commit `989d3285ae669e49503324bdb9981bf14fccedeb`,
and are distributed under upstream's MIT license (`LICENSE-tau2-bench`,
Copyright (c) 2025 Sierra Research).

Only the files needed for English text-mode airline runs are included; the
list and checksums are in `MANIFEST.sha256`. Do not edit these files — the
test suite verifies the checksums. To regenerate or bump the pin, see
`docs/upstream.md` and `scripts/vendor_upstream_data.py`.

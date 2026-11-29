# symphonia-common 0.6.1

The Symphonia Project Developers' source is distributed under the
[Mozilla Public License 2.0](LICENSE). This directory contains the source
used by GigaAM v3 Runtime.

- Upstream revision: [5f879df0bf309246a48d57caae457fd8c0e2a5cb](https://github.com/pdeljanov/Symphonia/tree/5f879df0bf309246a48d57caae457fd8c0e2a5cb/symphonia-common)
- Upstream archive SHA-256: `c10a93784f6f4d4b2fbd6dfb1fdc798b61568e2fcefdce8b2f92dedb3a38b40e`

The normalized Cargo manifest uses the published 0.6.1 packaging layout.
The library source comes from the pinned upstream revision.

The local changes enable bounded AAC configuration reads and an audio batch
prefix covering AAC configuration and FLAC STREAMINFO in the existing MPEG
descriptor parser. Ordinary descriptor reads retain their existing behavior.

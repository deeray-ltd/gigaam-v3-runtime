# symphonia-format-isomp4 0.6.1

The Symphonia Project Developers' upstream source is distributed under the
[Mozilla Public License 2.0](LICENSE). This directory is the modified source form
used by GigaAM v3 Runtime.

- Upstream source: <https://github.com/pdeljanov/Symphonia/tree/ee35874b571a35a9a6e15d3bc9a3aaf8f11fbeee/symphonia-format-isomp4>
- Published crate: <https://static.crates.io/crates/symphonia-format-isomp4/symphonia-format-isomp4-0.6.1.crate>
- SHA-256 of that archive: `0e681a70e1870d34e02abf1dbc51e4267c3f1827801474e8870be8c689fc4dc3`

The archive's normalized manifest and Rust sources are included. The local
changes add seekable sequential batch audio, source-backed track and sample
metadata, request-scoped storage for duplicate track state, and scoped packet
visitation. Batch parsing discards unconsumed user and video metadata while
retaining the validation and timing state used by the audio path.

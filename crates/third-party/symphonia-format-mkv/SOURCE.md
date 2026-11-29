# symphonia-format-mkv 0.6.1

The Symphonia Project Developers' upstream source is distributed under the
[Mozilla Public License 2.0](LICENSE). This directory is the modified source form
used by GigaAM v3 Runtime.

- Upstream source: <https://github.com/pdeljanov/Symphonia/tree/ee35874b571a35a9a6e15d3bc9a3aaf8f11fbeee/symphonia-format-mkv>
- Published crate: <https://static.crates.io/crates/symphonia-format-mkv/symphonia-format-mkv-0.6.1.crate>
- SHA-256 of that archive: `d015c5c0558864665894b3f4cbd95e10abb01b9c868e751c72670f326a56360e`

The archive's normalized manifest and Rust sources are included. The local
changes add seekable batch-audio paths. The selected-audio path scans track
entries sequentially, replays block headers to validate interleaved tracks with
bounded state, and reads selected AAC, FLAC, and MP3 packets through scoped
ranges. Interleaved PCM uses bounded, sample-aligned packets. The selected-audio
path skips optional metadata and retains codec configuration needed by the
decoder; the original batch constructor retains its track metadata behavior.

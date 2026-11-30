# symphonia-format-ogg 0.6.1

The Symphonia Project Developers' upstream source is distributed under the
[Mozilla Public License 2.0](LICENSE). This directory is the modified source form
used by GigaAM v3 Runtime.

- Upstream source: <https://github.com/pdeljanov/Symphonia/tree/ee35874b571a35a9a6e15d3bc9a3aaf8f11fbeee/symphonia-format-ogg>
- Published crate: <https://static.crates.io/crates/symphonia-format-ogg/symphonia-format-ogg-0.6.1.crate>
- SHA-256 of that archive: `0b5495e7f7e3c7035328d82b6d6e377eef289bb0c4105bdeb557fc93a833f994`

The archive's normalized manifest and Rust sources are included. The local
existing batch constructor skips optional Ogg-FLAC metadata. A sequential
batch reader for seekable input with a supplied Vorbis setup parser discards
metadata and replays logical streams to bound retained container state. It
retains the selected audio stream, preserves logical stream errors and
end-of-stream checks, and does not support format-level seeking. The ordinary
reader and existing batch constructor retain their seek behavior.

# symphonia-bundle-mp3 0.6.1

The Symphonia Project Developers distribute this source under the
[Mozilla Public License 2.0](LICENSE). GigaAM v3 Runtime builds the crate
from this directory.

- [Upstream revision](https://github.com/pdeljanov/Symphonia/tree/ee35874b571a35a9a6e15d3bc9a3aaf8f11fbeee/symphonia-bundle-mp3)
- [Crates.io archive](https://static.crates.io/crates/symphonia-bundle-mp3/symphonia-bundle-mp3-0.6.1.crate)
- Archive SHA-256 `98ea5ffc8716bff677dfb3b01b420c7b758de901a72b8c330bf2040ab74b4add`

The normalized manifest, library, and any packaged tests come from that archive.

The local decoder can find the first frame header within a finite packet
reader and retain only the frame body required by the layer decoder.

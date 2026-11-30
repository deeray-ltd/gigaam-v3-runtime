// Symphonia
// Copyright (c) 2019-2026 The Project Symphonia Developers.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use crate::atoms::{
    Atom, AtomHeader, AtomIterator, AtomType, MfhdAtom, ReadAtom, Result, TrafAtom, decode_error,
};

/// Movie fragment atom.
#[allow(dead_code)]
#[derive(Debug)]
pub struct MoofAtom {
    /// The position of the first byte of this moof atom. This is used as the anchor point for the
    /// subsequent track atoms.
    pub moof_base_pos: u64,
    /// Movie fragment header.
    pub mfhd: MfhdAtom,
    /// Track fragments.
    pub trafs: Vec<TrafAtom>,
}

impl Atom for MoofAtom {
    fn read<R: ReadAtom>(it: &mut AtomIterator<R>, header: &AtomHeader) -> Result<Self> {
        Self::read_for_track(it, header, None)
    }
}

impl MoofAtom {
    pub(crate) fn read_for_track<R: ReadAtom>(
        it: &mut AtomIterator<R>,
        header: &AtomHeader,
        track: Option<u32>,
    ) -> Result<Self> {
        let mut mfhd = None;
        let mut trafs = Vec::new();

        while let Some(header) = it.next_header()? {
            match header.atom_type {
                AtomType::MovieFragmentHeader => {
                    mfhd = Some(it.read_atom::<MfhdAtom>()?);
                }
                AtomType::TrackFragment => {
                    let traf = it.read_atom::<TrafAtom>()?;
                    if track.is_none_or(|id| trafs.is_empty() && traf.tfhd.track_id == id) {
                        trafs.push(traf);
                    }
                }
                _ => (),
            }
        }

        let Some(mfhd) = mfhd
        else {
            return decode_error("isomp4 (moof): missing mfhd atom");
        };

        // The position of the first byte of the entire moof atom.
        let moof_base_pos = header.pos();

        Ok(MoofAtom { moof_base_pos, mfhd, trafs })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    use symphonia_core::io::MediaSourceStream;

    fn atom(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = ((body.len() + 8) as u32).to_be_bytes().to_vec();
        out.extend(kind);
        out.extend(body);
        out
    }

    fn parse(invalid_skipped: bool) -> Result<MoofAtom> {
        let mut body = atom(b"mfhd", &[0, 0, 0, 0, 0, 0, 0, 1]);
        for (id, duration) in [(7u32, 11u32), (7, 22), (9, 33)] {
            let mut tfhd = vec![0, 0, 0, 8];
            tfhd.extend(id.to_be_bytes());
            tfhd.extend(duration.to_be_bytes());
            if invalid_skipped && id == 9 { tfhd.truncate(8); }
            body.extend(atom(b"traf", &atom(b"tfhd", &tfhd)));
        }
        let bytes = atom(b"moof", &body);
        let len = bytes.len() as u64;
        let input = MediaSourceStream::new(Box::new(Cursor::new(bytes)), Default::default());
        let mut it = AtomIterator::new(input, Some(len));
        it.use_deferred_sample_sizes();
        it.next_header()?.expect("moof header");
        it.read_atom_using(|it, header| MoofAtom::read_for_track(it, header, Some(7)))
    }

    #[test]
    fn selected_fragment_keeps_first_match_and_validates_skipped_traf() {
        let moof = parse(false).unwrap_or_else(|_| panic!("moof parse"));
        assert_eq!(moof.trafs.len(), 1);
        assert_eq!(moof.trafs[0].tfhd.default_sample_duration, Some(11));
        assert!(parse(true).is_err());
    }
}

// Symphonia
// Copyright (c) 2019-2026 The Project Symphonia Developers.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use symphonia_core::meta::MetadataRevision;
use symphonia_core::codecs::{CodecParameters, audio::CODEC_ID_NULL_AUDIO};
use symphonia_core::io::MediaSource;

use crate::atoms::{
    Atom, AtomHeader, AtomIterator, AtomType, MvexAtom, MvhdAtom, ReadAtom, Result, TrakAtom,
    UdtaAtom, decode_error,
};

use log::warn;

/// Movie atom.
#[allow(dead_code)]
#[derive(Debug)]
pub struct MoovAtom {
    /// Movie header atom.
    pub mvhd: MvhdAtom,
    /// Trak atoms.
    pub traks: Vec<TrakAtom>,
    /// Movie extends atom. The presence of this atom indicates a fragmented stream.
    pub mvex: Option<MvexAtom>,
    /// User data (usually metadata).
    pub udta: Option<UdtaAtom>,
    /// Batch parser retains the original all-track end predicate independently
    /// of the selected track cohort.
    pub batch_all_tracks_ended: Option<bool>,
    /// Number of original track atoms before batch cohort selection.
    pub original_track_count: Option<usize>,
    pub original_trex_count: Option<usize>,
    pub batch_source: Option<AtomHeader>,
    pub batch_mvex_source: Option<AtomHeader>,
    pub batch_selected: Option<u32>,
}

impl MoovAtom {
    /// Read and validate every track, then replay the source to retain exactly
    /// the ordinals sharing the first known audio track ID. This preserves the
    /// original ordinal order, including tracks before the elected ordinal.
    pub(crate) fn read_for_batch<R: ReadAtom + MediaSource>(
        it: &mut AtomIterator<R>, header: &AtomHeader,
    ) -> Result<Self> {
        let mut mvhd = None;
        let mut mvex = None;
        let mut mvex_source = None;
        let mut udta = None;
        let mut selected = None;
        let mut count = 0usize;
        let mut all_ended = true;
        while let Some(child) = it.next_header()? {
            match child.atom_type {
                AtomType::MovieHeader => mvhd = Some(it.read_atom::<MvhdAtom>()?),
                AtomType::MovieExtends => {
                    let source = *child;
                    let (value, count) = it.read_atom_using(MvexAtom::read_for_batch)?;
                    mvex = Some(value);
                    mvex_source = Some((source, count));
                }
                AtomType::UserData => {
                    if it.omit_user_metadata() { it.skip_atom()?; }
                    else { udta = Some(it.read_atom::<UdtaAtom>()?); }
                }
                AtomType::Track => {
                    let trak = it.read_atom::<TrakAtom>()?;
                    all_ended &= trak.mdia.minf.stbl.stts.total_duration >= trak.mdia.mdhd.duration;
                    if selected.is_none() {
                        if let Some(CodecParameters::Audio(params)) = trak.mdia.minf.stbl.stsd.make_codec_params() {
                            if params.codec != CODEC_ID_NULL_AUDIO { selected = Some(trak.tkhd.id); }
                        }
                    }
                    count = count.checked_add(1).ok_or_else(||
                        symphonia_core::errors::Error::LimitError("isomp4: track count exceeds address space"))?;
                }
                _ => (),
            }
        }
        let Some(mvhd) = mvhd else { return decode_error("isomp4 (moov): missing mvhd atom"); };
        let original_trex_count = mvex_source.map(|(_, count)| count);
        Ok(Self { mvhd, traks: Vec::new(), mvex, udta, batch_all_tracks_ended: Some(all_ended),
            original_track_count: Some(count), original_trex_count, batch_source: Some(*header),
            batch_mvex_source: mvex_source.map(|(source, _)| source), batch_selected: selected })
    }

    /// If metadata was read, consumes the metadata and returns it.
    pub fn take_metadata(&mut self) -> Option<MetadataRevision> {
        self.udta.as_mut().and_then(|udta| udta.take_metadata())
    }

    /// Is the movie segmented.
    pub fn is_fragmented(&self) -> bool {
        self.mvex.is_some()
    }
}

impl Atom for MoovAtom {
    fn read<R: ReadAtom>(it: &mut AtomIterator<R>, _header: &AtomHeader) -> Result<Self> {
        let mut mvhd = None;
        let mut traks = Vec::new();
        let mut mvex = None;
        let mut udta = None;

        while let Some(header) = it.next_header()? {
            match header.atom_type {
                AtomType::MovieHeader => {
                    mvhd = Some(it.read_atom::<MvhdAtom>()?);
                }
                AtomType::Track => {
                    let trak = it.read_atom::<TrakAtom>()?;
                    traks.push(trak);
                }
                AtomType::MovieExtends => {
                    mvex = Some(it.read_atom::<MvexAtom>()?);
                }
                AtomType::UserData => {
                    if it.omit_user_metadata() {
                        // The current udta reader exposes only metadata, not codec or timing state.
                        it.skip_atom()?;
                    }
                    else {
                        udta = Some(it.read_atom::<UdtaAtom>()?);
                    }
                }
                _ => (),
            }
        }

        let Some(mvhd) = mvhd
        else {
            return decode_error("isomp4 (moov): missing mvhd atom");
        };

        // If fragmented, the mvex atom should contain a trex atom for each trak atom in moov.
        if let Some(mvex) = mvex.as_ref() {
            // For each trak, find a matching trex atom using the track id.
            for trak in traks.iter() {
                let found = mvex.trexs.iter().any(|trex| trex.track_id == trak.tkhd.id);

                if !found {
                    warn!("missing trex atom for trak with id={}", trak.tkhd.id);
                }
            }
        }

        Ok(MoovAtom { mvhd, traks, mvex, udta, batch_all_tracks_ended: None, original_track_count: None, original_trex_count: None, batch_source: None, batch_mvex_source: None, batch_selected: None })
    }
}

// Symphonia
// Copyright (c) 2019-2026 The Project Symphonia Developers.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use symphonia_core::util::bits;

use crate::atoms::{Atom, AtomHeader, AtomIterator, ReadAtom, Result, decode_error};

#[derive(Clone, Copy, Debug)]
pub struct RunFields {
    pub start: u64,
    pub count: u32,
    pub width: u32,
    pub duration_offset: Option<usize>,
    pub size_offset: Option<usize>,
}

/// Track fragment run atom.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct TrunAtom {
    /// Extended header flags.
    flags: u32,
    /// Data offset of this run.
    pub data_offset: Option<i32>,
    pub source: Option<RunFields>,
    /// Number of samples in this run.
    pub sample_count: u32,
    /// Sample flags for the first sample only.
    pub first_sample_flags: Option<u32>,
    /// Sample duration for each sample in this run.
    pub sample_duration: Vec<u32>,
    /// Sample size for each sample in this run.
    pub sample_size: Vec<u32>,
    /// Sample flags for each sample in this run.
    pub sample_flags: Vec<u32>,
    /// The total size of all samples in this run. 0 if the sample size flag is not set.
    total_sample_size: u64,
    /// The total duration of all samples in this run. 0 if the sample duration flag is not set.
    total_sample_duration: u64,
}

impl TrunAtom {
    /// Fixed wire representation for a deferred run. Sample tables remain in the source.
    pub(crate) fn batch_snapshot(&self) -> symphonia_core::errors::Result<[u64; 16]> {
        use symphonia_core::errors::Error;
        if !self.sample_duration.is_empty() || !self.sample_size.is_empty() || !self.sample_flags.is_empty() {
            return Err(Error::DecodeError("isomp4: run is not source-backed"));
        }
        let source = self.source.ok_or(Error::DecodeError("isomp4: missing run source"))?;
        let mut out = [0u64; 16];
        out[0] = u64::from(self.flags); out[1] = u64::from(self.sample_count);
        if let Some(offset) = self.data_offset { out[2] |= 1; out[3] = u64::from(offset as u32); }
        if let Some(flags) = self.first_sample_flags { out[2] |= 2; out[4] = u64::from(flags); }
        out[5] = source.start; out[6] = u64::from(source.count); out[7] = u64::from(source.width);
        if let Some(offset) = source.duration_offset { out[2] |= 4; out[8] = u64::try_from(offset).map_err(|_| Error::DecodeError("isomp4: run offset overflow"))?; }
        if let Some(offset) = source.size_offset { out[2] |= 8; out[9] = u64::try_from(offset).map_err(|_| Error::DecodeError("isomp4: run offset overflow"))?; }
        out[10] = self.total_sample_size; out[11] = self.total_sample_duration;
        Ok(out)
    }

    pub(crate) fn from_batch_snapshot(input: &[u64]) -> symphonia_core::errors::Result<Self> {
        use symphonia_core::errors::Error;
        if input.len() != 16 || input[2] & !15 != 0 { return Err(Error::DecodeError("isomp4: invalid run snapshot")); }
        let u32v = |value| u32::try_from(value).map_err(|_| Error::DecodeError("isomp4: invalid run snapshot"));
        let usizev = |value| usize::try_from(value).map_err(|_| Error::DecodeError("isomp4: invalid run snapshot"));
        let flags = u32v(input[0])?;
        let sample_count = u32v(input[1])?;
        let count = u32v(input[6])?;
        let width = u32v(input[7])?;
        if count != sample_count { return Err(Error::DecodeError("isomp4: invalid run sample count")); }
        let duration_offset = if input[2] & 4 != 0 { Some(usizev(input[8])?) } else { None };
        let size_offset = if input[2] & 8 != 0 { Some(usizev(input[9])?) } else { None };
        for offset in [duration_offset, size_offset].into_iter().flatten() {
            if offset.checked_add(4).is_none_or(|end| end > width as usize) {
                return Err(Error::DecodeError("isomp4: invalid run field offset"));
            }
        }
        Ok(Self { flags, sample_count, data_offset: if input[2] & 1 != 0 { Some(u32v(input[3])? as i32) } else { None },
            first_sample_flags: if input[2] & 2 != 0 { Some(u32v(input[4])?) } else { None },
            source: Some(RunFields { start: input[5], count, width, duration_offset, size_offset }),
            sample_duration: Vec::new(), sample_size: Vec::new(), sample_flags: Vec::new(),
            total_sample_size: input[10], total_sample_duration: input[11] })
    }

    // Track fragment run atom flags.
    const DATA_OFFSET_PRESENT: u32 = 0x1;
    const FIRST_SAMPLE_FLAGS_PRESENT: u32 = 0x4;
    const SAMPLE_DURATION_PRESENT: u32 = 0x100;
    const SAMPLE_SIZE_PRESENT: u32 = 0x200;
    const SAMPLE_FLAGS_PRESENT: u32 = 0x400;
    const SAMPLE_COMPOSITION_TIME_OFFSETS_PRESENT: u32 = 0x800;

    /// Indicates if sample durations are provided.
    pub fn is_sample_duration_present(&self) -> bool {
        self.flags & TrunAtom::SAMPLE_DURATION_PRESENT != 0
    }

    // Indicates if the duration of the first sample is provided.
    pub fn is_first_sample_duration_present(&self) -> bool {
        match self.first_sample_flags {
            Some(flags) => flags & TrunAtom::FIRST_SAMPLE_FLAGS_PRESENT != 0,
            None => false,
        }
    }

    /// Indicates if sample sizes are provided.
    pub fn is_sample_size_present(&self) -> bool {
        self.flags & TrunAtom::SAMPLE_SIZE_PRESENT != 0
    }

    /// Indicates if the size for the first sample is provided.
    pub fn is_first_sample_size_present(&self) -> bool {
        match self.first_sample_flags {
            Some(flags) => flags & TrunAtom::SAMPLE_SIZE_PRESENT != 0,
            None => false,
        }
    }

    /// Indicates if sample flags are provided.
    #[allow(dead_code)]
    pub fn are_sample_flags_present(&self) -> bool {
        self.flags & TrunAtom::SAMPLE_FLAGS_PRESENT != 0
    }

    /// Indicates if sample composition time offsets are provided.
    #[allow(dead_code)]
    pub fn are_sample_composition_time_offsets_present(&self) -> bool {
        self.flags & TrunAtom::SAMPLE_COMPOSITION_TIME_OFFSETS_PRESENT != 0
    }

    /// Gets the total duration of all samples.
    pub fn total_duration(&self, default_dur: u32) -> u64 {
        if self.is_sample_duration_present() {
            self.total_sample_duration
        }
        else {
            // The duration of all samples in the track fragment are not explictly known.
            if self.sample_count > 0 && self.is_first_sample_duration_present() {
                // The first sample has an explictly recorded duration.
                u64::from(self.sample_duration[0])
                    + u64::from(self.sample_count - 1) * u64::from(default_dur)
            }
            else {
                // All samples have the default duration.
                u64::from(self.sample_count) * u64::from(default_dur)
            }
        }
    }

    /// Gets the total size of all samples.
    pub fn total_size(&self, default_size: u32) -> u64 {
        if self.is_sample_size_present() {
            self.total_sample_size
        }
        else if self.sample_count > 0 && self.is_first_sample_size_present() {
            u64::from(self.sample_size[0])
                + u64::from(self.sample_count - 1) * u64::from(default_size)
        }
        else {
            u64::from(self.sample_count) * u64::from(default_size)
        }
    }

    /// Get the timestamp and duration of a sample. The desired sample is specified by the
    /// trun-relative sample number, `sample_num_rel`.
    pub fn sample_timing(&self, sample_num_rel: u32, default_dur: u32) -> (u64, u32) {
        debug_assert!(sample_num_rel < self.sample_count);

        if self.is_sample_duration_present() {
            // All sample durations are unique.
            let ts = if sample_num_rel > 0 {
                self.sample_duration[..sample_num_rel as usize]
                    .iter()
                    .map(|&s| u64::from(s))
                    .sum::<u64>()
            }
            else {
                0
            };

            let dur = self.sample_duration[sample_num_rel as usize];

            (ts, dur)
        }
        else {
            // The duration of all samples in the track fragment are not unique.
            let ts = if sample_num_rel > 0 && self.is_first_sample_duration_present() {
                // The first sample has a unique duration.
                u64::from(self.sample_duration[0])
                    + u64::from(sample_num_rel - 1) * u64::from(default_dur)
            }
            else {
                // Zero or more samples with identical durations.
                u64::from(sample_num_rel) * u64::from(default_dur)
            };

            (ts, default_dur)
        }
    }

    /// Get the size of a sample. The desired sample is specified by the trun-relative sample
    /// number, `sample_num_rel`.
    pub fn sample_size(&self, sample_num_rel: u32, default_size: u32) -> u32 {
        debug_assert!(sample_num_rel < self.sample_count);

        if self.is_sample_size_present() {
            self.sample_size[sample_num_rel as usize]
        }
        else if sample_num_rel == 0 && self.is_first_sample_size_present() {
            self.sample_size[0]
        }
        else {
            default_size
        }
    }

    /// Get the byte offset and size of a sample. The desired sample is specified by the
    /// trun-relative sample number, `sample_num_rel`.
    pub fn sample_offset(&self, sample_num_rel: u32, default_size: u32) -> (u64, u32) {
        debug_assert!(sample_num_rel < self.sample_count);

        if self.is_sample_size_present() {
            // All sample sizes are unique.
            let offset = if sample_num_rel > 0 {
                self.sample_size[..sample_num_rel as usize]
                    .iter()
                    .map(|&s| u64::from(s))
                    .sum::<u64>()
            }
            else {
                0
            };

            (offset, self.sample_size[sample_num_rel as usize])
        }
        else {
            // The size of all samples in the track are not unique.
            let offset = if sample_num_rel > 0 && self.is_first_sample_size_present() {
                // The first sample has a unique size.
                u64::from(self.sample_size[0])
                    + u64::from(sample_num_rel - 1) * u64::from(default_size)
            }
            else {
                // Zero or more identically sized samples.
                u64::from(sample_num_rel) * u64::from(default_size)
            };

            (offset, default_size)
        }
    }

    /// Get the sample number (relative to the trun) of the sample that contains timestamp `ts`.
    pub fn ts_sample(&self, ts_rel: u64, default_dur: u32) -> u32 {
        let mut sample_num = 0;
        let mut ts_delta = ts_rel;

        if self.is_sample_duration_present() {
            // If the sample durations are present, then each sample duration is independently
            // stored. Sum sample durations until the delta is reached.
            for &dur in &self.sample_duration {
                if u64::from(dur) > ts_delta {
                    break;
                }

                ts_delta -= u64::from(dur);
                sample_num += 1;
            }
        }
        else {
            if self.sample_count > 0 && self.is_first_sample_duration_present() {
                // The first sample duration is unique.
                let first_sample_dur = u64::from(self.sample_duration[0]);

                if ts_delta >= first_sample_dur {
                    ts_delta -= first_sample_dur;
                    sample_num += 1;
                }
                else {
                    ts_delta -= ts_delta;
                }
            }

            sample_num += ts_delta.checked_div(u64::from(default_dur)).unwrap_or(0) as u32;
        }

        sample_num
    }
}

impl Atom for TrunAtom {
    fn read<R: ReadAtom>(it: &mut AtomIterator<R>, _header: &AtomHeader) -> Result<Self> {
        let (_, flags) = it.read_extended_header()?;

        let sample_count = it.read_u32()?;

        let data_offset = match flags & TrunAtom::DATA_OFFSET_PRESENT {
            0 => None,
            _ => Some(bits::sign_extend_leq32_to_i32(it.read_u32()?, 32)),
        };

        let first_sample_flags = match flags & TrunAtom::FIRST_SAMPLE_FLAGS_PRESENT {
            0 => None,
            _ => Some(it.read_u32()?),
        };

        // If the first-sample-flags-present flag is set, then the sample-flags-present flag should
        // not be set. The samples after the first shall use the default sample flags defined in the
        // tfhd or mvex atoms.
        if first_sample_flags.is_some() && (flags & TrunAtom::SAMPLE_FLAGS_PRESENT != 0) {
            return decode_error(
                "isomp4: sample-flag-present and first-sample-flags-present flags are set",
            );
        }

        let has_duration = flags & Self::SAMPLE_DURATION_PRESENT != 0;
        let has_size = flags & Self::SAMPLE_SIZE_PRESENT != 0;
        let has_flags = flags & Self::SAMPLE_FLAGS_PRESENT != 0;
        let has_composition_offset = flags & Self::SAMPLE_COMPOSITION_TIME_OFFSETS_PRESENT != 0;
        let width = 4 * (u32::from(has_duration) + u32::from(has_size)
            + u32::from(has_flags) + u32::from(has_composition_offset));
        let source = it.fixed_table_position(u64::from(width) * u64::from(sample_count))?
            .map(|start| RunFields {
                start, count: sample_count, width,
                duration_offset: has_duration.then_some(0),
                size_offset: has_size.then_some(if has_duration { 4 } else { 0 }),
            });

        let mut sample_duration = Vec::new();
        let mut sample_size = Vec::new();
        let mut sample_flags = Vec::new();

        let mut total_sample_size = 0;
        let mut total_sample_duration = 0;

        for _ in 0..sample_count {
            if (flags & TrunAtom::SAMPLE_DURATION_PRESENT) != 0 {
                let duration = it.read_u32()?;
                total_sample_duration += u64::from(duration);
                if source.is_none() { sample_duration.push(duration); }
            }

            if (flags & TrunAtom::SAMPLE_SIZE_PRESENT) != 0 {
                let size = it.read_u32()?;
                total_sample_size += u64::from(size);
                if source.is_none() { sample_size.push(size); }
            }

            if (flags & TrunAtom::SAMPLE_FLAGS_PRESENT) != 0 {
                let value = it.read_u32()?;
                if source.is_none() { sample_flags.push(value); }
            }

            // Ignoring composition time for now since it's a video thing...
            if (flags & TrunAtom::SAMPLE_COMPOSITION_TIME_OFFSETS_PRESENT) != 0 {
                // For version 0, this is a u32.
                // For version 1, this is a i32.
                let _ = it.read_u32()?;
            }
        }

        Ok(TrunAtom {
            flags,
            data_offset,
            source,
            sample_count,
            first_sample_flags,
            sample_duration,
            sample_size,
            sample_flags,
            total_sample_size,
            total_sample_duration,
        })
    }
}

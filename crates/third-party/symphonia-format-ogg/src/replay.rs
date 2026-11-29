// Symphonia
// Copyright (c) 2019-2026 The Project Symphonia Developers.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

use std::io::{Seek, SeekFrom};

use symphonia_core::errors::Result;
use symphonia_core::io::{MediaSourceStream, ReadBytes};

use super::mappings::{self, Mapper};
use super::page::PageReader;

/// A single effective BOS declaration. Repeated declarations for the same serial replace the
/// preceding mapper only when the later page actually contains an identification packet.
pub struct BosDeclaration {
    pub serial: u32,
    pub mapper: Box<dyn Mapper>,
}

/// Enumerate the next effective declaration in serial order without retaining the BOS set.
/// Every declaration is detected in source order, including those outside this iteration's result,
/// because detection itself can fail. The returned offset is the original read position before
/// the first non-BOS page, including any bytes skipped by page synchronization.
pub fn next_bos_declaration(
    reader: &mut MediaSourceStream<'_>,
    pages: &mut PageReader,
    group_start: u64,
    after: Option<u32>,
    skip_flac_metadata: bool,
) -> Result<(Option<BosDeclaration>, u64)> {
    reader.seek(SeekFrom::Start(group_start))?;
    pages.try_next_page(reader)?;

    let mut selected: Option<BosDeclaration> = None;
    loop {
        let header = pages.header();
        if !header.is_first_page {
            unreachable!("the first non-BOS page is handled after each BOS read");
        }

        if let Some(packet) = pages.first_packet() {
            if let Some(mapper) = mappings::detect(header.serial, packet, skip_flac_metadata, true)?
            {
                let eligible = after.is_none_or(|serial| header.serial > serial);
                if eligible
                    && selected
                        .as_ref()
                        .is_none_or(|item| header.serial <= item.serial)
                {
                    selected = Some(BosDeclaration {
                        serial: header.serial,
                        mapper,
                    });
                }
            }
        }

        let next_start = reader.pos();
        pages.try_next_page(reader)?;
        if !pages.header().is_first_page {
            return Ok((selected, next_start));
        }
    }
}

/// The first page that either queued data after a successful mapping operation, or failed while
/// mapping. `page_start` is the read position before synchronizing that page, as used by the
/// original reader's physical probes.
pub struct InitialEvent {
    pub page_start: u64,
    pub page_end: u64,
    pub outcome: Result<()>,
}

/// Replay a single logical stream through the startup pages, stopping at its first meaningful
/// event or at an already known earlier cutoff. A packet queued before a later error in the same
/// page does not count as a successful cutoff.
pub fn initial_event(
    reader: &mut MediaSourceStream<'_>,
    pages: &mut PageReader,
    data_start: u64,
    mut stream: super::logical::LogicalStream,
    serial: u32,
    cutoff: Option<u64>,
) -> Result<Option<InitialEvent>> {
    reader.seek(SeekFrom::Start(data_start))?;
    let mut page_start = data_start;
    loop {
        match pages.try_next_page(reader) {
            Ok(()) => (),
            // Unexpected EOF is also the normal signal that no later startup page exists.
            // Keep its position for comparison; the source wrapper separately reports actual
            // physical failures.
            Err(symphonia_core::errors::Error::IoError(error))
                if error.kind() != std::io::ErrorKind::UnexpectedEof =>
            {
                return Err(error.into());
            }
            Err(error) => {
                return Ok(Some(InitialEvent {
                    page_start,
                    page_end: reader.pos(),
                    outcome: Err(error),
                }));
            }
        }
        let page_end = reader.pos();
        if cutoff.is_some_and(|limit| page_end > limit) {
            return Ok(None);
        }
        let page = pages.page();
        if page.header.serial == serial {
            match stream.read_page_init(&page, true) {
                Ok(_) if stream.has_packets() => {
                    return Ok(Some(InitialEvent {
                        page_start,
                        page_end,
                        outcome: Ok(()),
                    }));
                }
                Ok(_) => (),
                Err(error) => {
                    return Ok(Some(InitialEvent {
                        page_start,
                        page_end,
                        outcome: Err(error),
                    }));
                }
            }
        }
        if cutoff.is_some_and(|limit| page_end >= limit) {
            return Ok(None);
        }
        page_start = page_end;
    }
}

/// Reconstruct one mapper's exact startup state through the common cutoff. The caller has already
/// established that no mapper failed before this position.
pub fn stream_at_cutoff(
    reader: &mut MediaSourceStream<'_>,
    pages: &mut PageReader,
    data_start: u64,
    cutoff: u64,
    serial: u32,
    mut stream: super::logical::LogicalStream,
) -> Result<super::logical::LogicalStream> {
    reader.seek(SeekFrom::Start(data_start))?;
    loop {
        pages.try_next_page(reader)?;
        let end = reader.pos();
        let page = pages.page();
        if page.header.serial == serial {
            stream.read_page_init(&page, true)?;
        }
        if end == cutoff {
            return Ok(stream);
        }
        if end > cutoff {
            return symphonia_core::errors::decode_error(
                "ogg: startup cutoff is not a page boundary",
            );
        }
    }
}

/// Scalar description of the startup state shared by all serial replays.
pub struct Startup {
    pub selected_serial: Option<u32>,
    pub serial_count: usize,
    pub data_start: u64,
    pub cutoff_start: u64,
    pub cutoff_end: u64,
}

/// Reproduce the first successful queued-data page across all effective BOS declarations.
/// Only one logical mapper and its bounded partial packet are alive in each pass.
pub fn find_startup(
    reader: &mut MediaSourceStream<'_>,
    pages: &mut PageReader,
    group_start: u64,
    skip_flac_metadata: bool,
) -> Result<Startup> {
    let mut after = None;
    let mut selected_serial = None;
    let mut serial_count = 0usize;
    let mut earliest: Option<InitialEvent> = None;
    let data_start = loop {
        let (declaration, data_start) =
            next_bos_declaration(reader, pages, group_start, after, skip_flac_metadata)?;
        let Some(declaration) = declaration else {
            break data_start;
        };
        serial_count = serial_count.checked_add(1).ok_or_else(|| {
            symphonia_core::errors::Error::DecodeError("ogg: logical stream count overflow")
        })?;
        if selected_serial.is_none()
            && declaration
                .mapper
                .track()
                .codec_params
                .as_ref()
                .and_then(|c| c.audio())
                .is_some()
        {
            selected_serial = Some(declaration.serial);
        }
        let serial = declaration.serial;
        let stream = super::logical::LogicalStream::new(declaration.mapper, true);
        if let Some(event) = initial_event(
            reader,
            pages,
            data_start,
            stream,
            serial,
            earliest.as_ref().map(|event| event.page_end),
        )? {
            if earliest
                .as_ref()
                .is_none_or(|old| event.page_start < old.page_start)
            {
                earliest = Some(event);
            }
        }
        if serial == u32::MAX {
            break data_start;
        }
        after = Some(serial);
    };

    let event = match earliest {
        Some(event) => event,
        None => {
            // No mapper was installed: the original initialization keeps trying physical pages
            // until a page read fails.
            reader.seek(SeekFrom::Start(data_start))?;
            loop {
                pages.try_next_page(reader)?;
            }
        }
    };
    event.outcome?;
    Ok(Startup {
        selected_serial,
        serial_count,
        data_start,
        cutoff_start: event.page_start,
        cutoff_end: event.page_end,
    })
}

/// Ask whether a serial had any effective BOS declaration. This query is used only to determine
/// physical probe boundaries, never for each emitted packet.
pub fn has_bos_serial(
    reader: &mut MediaSourceStream<'_>,
    group_start: u64,
    serial: u32,
) -> Result<bool> {
    let saved_pos = reader.pos();
    let result = (|| {
        reader.seek(SeekFrom::Start(group_start))?;
        let mut probe = PageReader::try_new(reader)?;
        loop {
            let header = probe.header();
            if !header.is_first_page {
                return Ok(false);
            }
            if header.serial == serial && probe.first_packet().is_some() {
                return Ok(true);
            }
            probe.try_next_page(reader)?;
        }
    })();
    reader.seek(SeekFrom::Start(saved_pos))?;
    result
}

/// Apply the original bounded start-page inspection to the retained stream. Until that stream's
/// first page is found, the original all-streams-probed condition cannot have fired; this lets us
/// stop at exactly the same unknown-serial and seekback boundaries without retaining a set.
pub fn probe_start(
    reader: &mut MediaSourceStream<'_>,
    pages: &mut PageReader,
    group_start: u64,
    cutoff_start: u64,
    cutoff_end: u64,
    selected_serial: u32,
    stream: &mut super::logical::LogicalStream,
) -> Result<()> {
    use super::page::OGG_PAGE_MAX_SIZE;
    use symphonia_core::io::{FiniteStream, ScopedStream};

    let Some(consumed) = cutoff_end.checked_sub(cutoff_start) else {
        return Ok(());
    };
    let Ok(max_page_size) = u64::try_from(OGG_PAGE_MAX_SIZE) else {
        return Ok(());
    };
    if consumed > max_page_size {
        return Ok(());
    }
    reader.seek(SeekFrom::Start(cutoff_start))?;
    pages.next_page(reader)?;
    let mut remaining = max_page_size - consumed;
    loop {
        let header = pages.header();
        if !has_bos_serial(reader, group_start, header.serial)? {
            break;
        }
        if header.serial == selected_serial {
            stream.inspect_start_page(&pages.page());
            break;
        }
        let mut scoped = ScopedStream::new(&mut *reader, remaining);
        let result = pages.try_next_page(&mut scoped);
        remaining -= scoped.bytes_read();
        match result {
            Ok(()) => (),
            Err(symphonia_core::errors::Error::IoError(error))
                if error.kind() != std::io::ErrorKind::UnexpectedEof =>
            {
                return Err(error.into());
            }
            Err(_) => break,
        }
    }
    reader.seek(SeekFrom::Start(cutoff_start))?;
    pages.next_page(reader)
}

fn scan_end(
    reader: &mut MediaSourceStream<'_>,
    pages: &mut PageReader,
    group_start: u64,
    end: u64,
    selected_serial: u32,
    stream: &mut super::logical::LogicalStream,
) -> Result<Option<u64>> {
    use symphonia_core::io::{FiniteStream, ScopedStream};
    let mut remaining = end.saturating_sub(reader.pos());
    let mut state = super::logical::InspectState::default();
    let mut upper_pos = None;
    loop {
        let header = pages.header();
        if !has_bos_serial(reader, group_start, header.serial)? {
            break;
        }
        if header.serial == selected_serial {
            stream.inspect_end_page(&mut state, &pages.page());
        }
        upper_pos = Some(reader.pos());
        let mut scoped = ScopedStream::new(&mut *reader, remaining);
        let result = pages.next_page(&mut scoped);
        remaining -= scoped.bytes_read();
        match result {
            Ok(()) => (),
            Err(symphonia_core::errors::Error::IoError(error))
                if error.kind() != std::io::ErrorKind::UnexpectedEof =>
            {
                return Err(error.into());
            }
            Err(_) => break,
        }
    }
    Ok(upper_pos)
}

/// Inspect the retained stream within the original end-probe window and chained-stream bisection.
pub fn probe_end(
    reader: &mut MediaSourceStream<'_>,
    pages: &mut PageReader,
    group_start: u64,
    cutoff_start: u64,
    total_len: u64,
    serial_count: usize,
    selected_serial: u32,
    stream: &mut super::logical::LogicalStream,
) -> Result<Option<u64>> {
    let linear = serial_count
        .checked_mul(super::page::OGG_PAGE_MAX_SIZE)
        .and_then(|v| u64::try_from(v).ok())
        .ok_or(symphonia_core::errors::Error::DecodeError(
            "ogg: probe window overflow",
        ))?;
    let start = if total_len >= linear && cutoff_start <= total_len - linear {
        total_len - linear
    } else {
        cutoff_start
    };
    reader.seek(SeekFrom::Start(start))?;
    pages.next_page(reader)?;
    let mut result = scan_end(
        reader,
        pages,
        group_start,
        total_len,
        selected_serial,
        stream,
    )?;
    if result.is_none() {
        let mut start = cutoff_start;
        let mut end = total_len;
        loop {
            let mid = start + (end - start) / 2;
            reader.seek(SeekFrom::Start(mid))?;
            match pages.next_page(reader) {
                Ok(()) => (),
                Err(symphonia_core::errors::Error::IoError(error))
                    if error.kind() != std::io::ErrorKind::UnexpectedEof =>
                {
                    return Err(error.into());
                }
                Err(_) => break,
            }
            if has_bos_serial(reader, group_start, pages.header().serial)? {
                start = mid;
            } else {
                end = mid;
            }
            if end - start < linear {
                break;
            }
        }
        reader.seek(SeekFrom::Start(start))?;
        pages.next_page(reader)?;
        result = scan_end(reader, pages, group_start, end, selected_serial, stream)?;
    }
    reader.seek(SeekFrom::Start(cutoff_start))?;
    pages.next_page(reader)?;
    Ok(result)
}

/// A logical error that the original interleaved reader would observe only after reaching a page.
pub struct DeferredError {
    pub page_start: u64,
    pub page_end: u64,
    pub error: symphonia_core::errors::Error,
}

pub struct TailSummary {
    pub error: Option<DeferredError>,
    pub incomplete: bool,
}

/// Replay unselected streams once through the group, retaining only the first chronological
/// logical error and the conjunction of their final-page states.
pub fn unselected_tail(
    reader: &mut MediaSourceStream<'_>,
    pages: &mut PageReader,
    group_start: u64,
    startup: &Startup,
    selected_serial: u32,
    skip_flac_metadata: bool,
) -> Result<TailSummary> {
    use symphonia_core::errors::Error;
    let mut after = None;
    let mut summary = TailSummary {
        error: None,
        incomplete: false,
    };
    loop {
        let (declaration, _) =
            next_bos_declaration(reader, pages, group_start, after, skip_flac_metadata)?;
        let Some(declaration) = declaration else {
            break;
        };
        let serial = declaration.serial;
        after = Some(serial);
        if serial != selected_serial {
            let initial = super::logical::LogicalStream::new(declaration.mapper, true);
            let mut stream = stream_at_cutoff(
                reader,
                pages,
                startup.data_start,
                startup.cutoff_end,
                serial,
                initial,
            )?;
            while stream.next_packet().is_some() {}
            loop {
                let page_start = reader.pos();
                if summary
                    .error
                    .as_ref()
                    .is_some_and(|event| page_start >= event.page_start)
                {
                    break;
                }
                match pages.next_page(reader) {
                    Ok(()) => (),
                    Err(Error::IoError(error))
                        if error.kind() == std::io::ErrorKind::UnexpectedEof =>
                    {
                        summary.incomplete |= !stream.has_read_last_page().unwrap_or(true);
                        break;
                    }
                    Err(error) => return Err(error),
                }
                let page = pages.page();
                if page.header.is_first_page {
                    summary.incomplete |= !stream.has_read_last_page().unwrap_or(true);
                    break;
                }
                if page.header.serial == serial {
                    if let Err(error) = stream.read_page(&page) {
                        summary.error = Some(DeferredError {
                            page_start,
                            page_end: reader.pos(),
                            error,
                        });
                        break;
                    }
                    while stream.next_packet().is_some() {}
                }
            }
        }
        if serial == u32::MAX {
            break;
        }
    }
    Ok(summary)
}

/// Sequential view of setup packets as concatenated by the stock Vorbis mapper. One page and one
/// bounded partial packet are retained; later setup packets are loaded only as the parser reads.
struct SetupConcat<'a, 's> {
    reader: &'a mut MediaSourceStream<'s>,
    pages: PageReader,
    stream: super::logical::LogicalStream,
    serial: u32,
    cutoff: u64,
    current_page: bool,
    done: bool,
    packets: std::collections::VecDeque<Box<[u8]>>,
    packet_offset: usize,
}

impl<'a, 's> SetupConcat<'a, 's> {
    fn new(
        reader: &'a mut MediaSourceStream<'s>,
        startup: &Startup,
        serial: u32,
        mapper: Box<dyn Mapper>,
    ) -> Result<Self> {
        reader.seek(SeekFrom::Start(startup.data_start))?;
        let pages = PageReader::try_new(reader)?;
        Ok(Self {
            reader,
            pages,
            stream: super::logical::LogicalStream::new(mapper, true),
            serial,
            cutoff: startup.cutoff_end,
            current_page: true,
            done: false,
            packets: Default::default(),
            packet_offset: 0,
        })
    }

    fn fill_packets(&mut self) -> std::io::Result<()> {
        while self.packets.is_empty() && !self.done {
            if !self.current_page {
                self.pages
                    .try_next_page(&mut *self.reader)
                    .map_err(std::io::Error::other)?;
            }
            self.current_page = false;
            let end = self.reader.pos();
            if end > self.cutoff {
                return Err(std::io::Error::other(
                    "ogg: setup replay passed startup cutoff",
                ));
            }
            let page = self.pages.page();
            if page.header.serial == self.serial {
                self.stream
                    .read_page_collect_setup(&page, &mut self.packets)
                    .map_err(std::io::Error::other)?;
                while self.stream.next_packet().is_some() {}
            }
            self.done = end == self.cutoff;
        }
        Ok(())
    }
}

impl std::io::Read for SetupConcat<'_, '_> {
    fn read(&mut self, output: &mut [u8]) -> std::io::Result<usize> {
        if output.is_empty() {
            return Ok(0);
        }
        self.fill_packets()?;
        let Some(packet) = self.packets.front() else {
            return Ok(0);
        };
        let remaining = &packet[self.packet_offset..];
        let count = remaining.len().min(output.len());
        output[..count].copy_from_slice(&remaining[..count]);
        self.packet_offset += count;
        if self.packet_offset == packet.len() {
            self.packets.pop_front();
            self.packet_offset = 0;
        }
        Ok(count)
    }
}

/// Materialize only the prefix actually consumed by the decoder's setup parser. If the parser
/// rejects the concatenation, retain the bytes it consumed so the decoder retains its refusal.
pub fn vorbis_config(
    reader: &mut MediaSourceStream<'_>,
    pages: &mut PageReader,
    group_start: u64,
    startup: &Startup,
    serial: u32,
    ident: &[u8],
    setup_prefix: fn(&[u8], &mut dyn ReadBytes) -> Result<u64>,
) -> Result<Box<[u8]>> {
    use std::io::Read;
    use symphonia_core::io::{MediaSourceStreamOptions, ReadOnlySource};

    let make_mapper = |reader: &mut MediaSourceStream<'_>, pages: &mut PageReader| {
        let (declaration, _) =
            next_bos_declaration(reader, pages, group_start, serial.checked_sub(1), true)?;
        let declaration = declaration.ok_or(symphonia_core::errors::Error::DecodeError(
            "ogg: selected serial missing during setup replay",
        ))?;
        if declaration.serial != serial {
            return symphonia_core::errors::decode_error(
                "ogg: selected serial changed during setup replay",
            );
        }
        Ok(declaration.mapper)
    };
    let mapper = make_mapper(reader, pages)?;
    let prefix_len = {
        let concat = SetupConcat::new(reader, startup, serial, mapper)?;
        let source = ReadOnlySource::new(concat);
        let mut input =
            MediaSourceStream::new(Box::new(source), MediaSourceStreamOptions::default());
        match setup_prefix(ident, &mut input) {
            Ok(len) => len,
            Err(symphonia_core::errors::Error::IoError(error))
                if error.kind() != std::io::ErrorKind::UnexpectedEof =>
            {
                return Err(error.into());
            }
            Err(_) => input.pos(),
        }
    };
    let prefix_len = usize::try_from(prefix_len).map_err(|_| {
        symphonia_core::errors::Error::DecodeError("ogg: Vorbis setup prefix exceeds address space")
    })?;
    let total_len =
        ident
            .len()
            .checked_add(prefix_len)
            .ok_or(symphonia_core::errors::Error::DecodeError(
                "ogg: Vorbis configuration length overflow",
            ))?;
    let mut config = Vec::with_capacity(total_len);
    config.extend_from_slice(ident);
    config.resize(total_len, 0);
    let mapper = make_mapper(reader, pages)?;
    let mut concat = SetupConcat::new(reader, startup, serial, mapper)?;
    concat.read_exact(&mut config[ident.len()..])?;
    Ok(config.into_boxed_slice())
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use symphonia_core::checksum::Crc32;
    use symphonia_core::io::{MediaSourceStream, MediaSourceStreamOptions, Monitor};

    use super::{find_startup, next_bos_declaration};
    use crate::page::PageReader;

    fn page(serial: u32, sequence: u32, flags: u8, packets: &[&[u8]]) -> Vec<u8> {
        let mut bytes = b"OggS\0".to_vec();
        bytes.push(flags);
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&serial.to_le_bytes());
        bytes.extend_from_slice(&sequence.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.push(u8::try_from(packets.len()).expect("test page has at most 255 packets"));
        for packet in packets {
            bytes.push(u8::try_from(packet.len()).expect("test packets fit a single segment"));
        }
        for packet in packets {
            bytes.extend_from_slice(packet);
        }
        let mut crc = Crc32::new(0);
        crc.process_buf_bytes(&bytes);
        bytes[22..26].copy_from_slice(&crc.crc().to_le_bytes());
        bytes
    }

    fn opus_header() -> &'static [u8] {
        b"OpusHead\x01\x01\x38\x01\x80\xbb\x00\x00\x00\x00\x00"
    }

    fn source(bytes: Vec<u8>) -> MediaSourceStream<'static> {
        MediaSourceStream::new(
            Box::new(Cursor::new(bytes)),
            MediaSourceStreamOptions::default(),
        )
    }

    #[test]
    fn startup_chooses_lowest_audio_serial_at_first_data_page() {
        let mut bytes = page(99, 0, 2, &[opus_header()]);
        bytes.extend(page(3, 0, 2, &[opus_header()]));
        let comment = b"OpusTags\0\0\0\0\0\0\0\0";
        bytes.extend(page(99, 1, 4, &[comment, b"\0"]));
        let expected_end = u64::try_from(bytes.len()).expect("fixture length fits u64");
        let mut reader = source(bytes);
        let mut pages = PageReader::try_new(&mut reader).expect("valid first page");
        let startup = find_startup(&mut reader, &mut pages, 0, true).expect("valid startup");
        assert_eq!(startup.serial_count, 2);
        assert_eq!(startup.selected_serial, Some(3));
        assert_eq!(startup.cutoff_end, expected_end);
    }

    #[test]
    fn duplicate_bos_last_identification_replaces_mapper() {
        let mut bytes = page(7, 0, 2, &[opus_header()]);
        bytes.extend(page(7, 0, 2, &[b"unknown"]));
        bytes.extend(page(7, 1, 4, &[b"body"]));
        let mut reader = source(bytes);
        let mut pages = PageReader::try_new(&mut reader).expect("valid first page");
        let (declaration, _) =
            next_bos_declaration(&mut reader, &mut pages, 0, None, true).expect("valid BOS pages");
        let declaration = declaration.expect("one effective serial");
        assert_eq!(declaration.serial, 7);
        assert_eq!(declaration.mapper.name(), "null");
    }

    #[test]
    fn batch_replay_matches_selected_packets_and_unselected_eos() {
        use crate::OggReader;
        use symphonia_core::errors::Error;
        use symphonia_core::formats::{FormatOptions, FormatReader};

        fn unused_prefix(
            _: &[u8],
            _: &mut dyn symphonia_core::io::ReadBytes,
        ) -> symphonia_core::errors::Result<u64> {
            unreachable!("Opus does not use the Vorbis setup parser")
        }
        for other_eos in [false, true] {
            let mut bytes = page(99, 0, 2, &[opus_header()]);
            bytes.extend(page(3, 0, 2, &[opus_header()]));
            let comment = b"OpusTags\0\0\0\0\0\0\0\0";
            bytes.extend(page(
                99,
                1,
                if other_eos { 4 } else { 0 },
                &[comment, b"\0"],
            ));
            bytes.extend(page(3, 1, 4, &[comment, b"\0"]));
            let mut stock = OggReader::try_new(source(bytes.clone()), FormatOptions::default())
                .expect("stock reader opens");
            let mut batch = OggReader::try_new_batch_with_setup(
                source(bytes),
                FormatOptions::default(),
                unused_prefix,
            )
            .expect("batch reader opens");
            assert_eq!(batch.tracks()[0].id, 3);
            assert!(matches!(
                batch.seek(
                    symphonia_core::formats::SeekMode::Accurate,
                    symphonia_core::formats::SeekTo::Timestamp {
                        ts: symphonia_core::units::Timestamp::ZERO,
                        track_id: 3,
                    },
                ),
                Err(Error::SeekError(
                    symphonia_core::errors::SeekErrorKind::Unseekable
                ))
            ));
            let mut stock_packets = Vec::new();
            let stock_eof = loop {
                match stock.next_packet() {
                    Ok(Some(packet)) if packet.track_id == 3 => stock_packets.push(packet),
                    Ok(Some(_)) => (),
                    Ok(None) => break true,
                    Err(Error::IoError(err)) if err.kind() == std::io::ErrorKind::UnexpectedEof => {
                        break false;
                    }
                    Err(err) => panic!("unexpected stock error: {err}"),
                }
            };
            let mut batch_packets = Vec::new();
            let batch_eof = loop {
                match batch.next_packet() {
                    Ok(Some(packet)) => batch_packets.push(packet),
                    Ok(None) => break true,
                    Err(Error::IoError(err)) if err.kind() == std::io::ErrorKind::UnexpectedEof => {
                        break false;
                    }
                    Err(err) => panic!("unexpected batch error: {err}"),
                }
            };
            assert_eq!(stock_eof, other_eos);
            assert_eq!(batch_eof, stock_eof);
            assert_eq!(stock_packets.len(), batch_packets.len());
            for (left, right) in stock_packets.iter().zip(&batch_packets) {
                assert_eq!(left.track_id, right.track_id);
                assert_eq!(left.pts, right.pts);
                assert_eq!(left.dur, right.dur);
                assert_eq!(left.trim_start, right.trim_start);
                assert_eq!(left.trim_end, right.trim_end);
                assert_eq!(left.data, right.data);
            }
        }
    }

    #[test]
    fn incomplete_chained_bos_uses_previous_stream_final_flags() {
        use crate::OggReader;
        use symphonia_core::errors::Error;
        use symphonia_core::formats::{FormatOptions, FormatReader};
        fn unused_prefix(
            _: &[u8],
            _: &mut dyn symphonia_core::io::ReadBytes,
        ) -> symphonia_core::errors::Result<u64> {
            unreachable!("Opus does not use the Vorbis setup parser")
        }
        for other_eos in [false, true] {
            let mut bytes = page(99, 0, 2, &[opus_header()]);
            bytes.extend(page(3, 0, 2, &[opus_header()]));
            let comment = b"OpusTags\0\0\0\0\0\0\0\0";
            bytes.extend(page(
                99,
                1,
                if other_eos { 4 } else { 0 },
                &[comment, b"\0"],
            ));
            bytes.extend(page(3, 1, 4, &[comment, b"\0"]));
            bytes.extend(page(11, 0, 2, &[opus_header()]));
            let mut stock = OggReader::try_new(source(bytes.clone()), FormatOptions::default())
                .expect("stock opens first group");
            let mut batch = OggReader::try_new_batch_with_setup(
                source(bytes),
                FormatOptions::default(),
                unused_prefix,
            )
            .expect("batch opens first group");
            fn ends_cleanly(reader: &mut dyn FormatReader) -> bool {
                loop {
                    match reader.next_packet() {
                        Ok(Some(_)) => (),
                        Ok(None) => return true,
                        Err(Error::IoError(err))
                            if err.kind() == std::io::ErrorKind::UnexpectedEof =>
                        {
                            return false;
                        }
                        Err(err) => panic!("unexpected demux error: {err}"),
                    }
                }
            }
            assert_eq!(ends_cleanly(&mut stock), other_eos);
            assert_eq!(ends_cleanly(&mut batch), other_eos);
        }
    }

    #[test]
    fn complete_chained_group_initializes_before_reset() {
        use crate::OggReader;
        use symphonia_core::errors::Error;
        use symphonia_core::formats::{FormatOptions, FormatReader};
        fn unused_prefix(
            _: &[u8],
            _: &mut dyn symphonia_core::io::ReadBytes,
        ) -> symphonia_core::errors::Result<u64> {
            unreachable!("Opus does not use the Vorbis setup parser")
        }
        let comment = b"OpusTags\0\0\0\0\0\0\0\0";
        let mut bytes = page(3, 0, 2, &[opus_header()]);
        bytes.extend(page(3, 1, 4, &[comment, b"\0"]));
        bytes.extend(page(11, 0, 2, &[opus_header()]));
        bytes.extend(page(11, 1, 4, &[comment, b"\0"]));
        let mut stock = OggReader::try_new(source(bytes.clone()), FormatOptions::default())
            .expect("stock opens");
        let mut batch = OggReader::try_new_batch_with_setup(
            source(bytes),
            FormatOptions::default(),
            unused_prefix,
        )
        .expect("batch opens");
        for reader in [
            &mut stock as &mut dyn FormatReader,
            &mut batch as &mut dyn FormatReader,
        ] {
            assert_eq!(
                reader
                    .next_packet()
                    .expect("first packet")
                    .expect("packet exists")
                    .track_id,
                3
            );
            assert!(matches!(reader.next_packet(), Err(Error::ResetRequired)));
            assert_eq!(reader.tracks()[0].id, 11);
            assert_eq!(
                reader
                    .next_packet()
                    .expect("new group packet")
                    .expect("packet exists")
                    .track_id,
                11
            );
        }
    }

    #[test]
    fn unknown_serial_stops_physical_probe_before_selected_stream() {
        use crate::OggReader;
        use symphonia_core::formats::{FormatOptions, FormatReader};
        fn unused_prefix(
            _: &[u8],
            _: &mut dyn symphonia_core::io::ReadBytes,
        ) -> symphonia_core::errors::Result<u64> {
            unreachable!("Opus does not use the Vorbis setup parser")
        }
        let comment = b"OpusTags\0\0\0\0\0\0\0\0";
        let mut bytes = page(99, 0, 2, &[opus_header()]);
        bytes.extend(page(3, 0, 2, &[opus_header()]));
        bytes.extend(page(99, 1, 4, &[comment, b"\0"]));
        bytes.extend(page(55, 0, 0, &[b"unknown"]));
        bytes.extend(page(3, 1, 4, &[comment, b"\0"]));
        let mut stock = OggReader::try_new(source(bytes.clone()), FormatOptions::default())
            .expect("stock opens");
        let mut batch = OggReader::try_new_batch_with_setup(
            source(bytes),
            FormatOptions::default(),
            unused_prefix,
        )
        .expect("batch opens");
        let stock_track = stock
            .tracks()
            .iter()
            .find(|track| track.id == 3)
            .expect("selected track");
        let batch_track = &batch.tracks()[0];
        assert_eq!(stock_track.start_ts, batch_track.start_ts);
        assert_eq!(stock_track.num_frames, batch_track.num_frames);
        assert_eq!(stock_track.delay, batch_track.delay);
        let stock_packet = loop {
            match stock.next_packet().expect("stock packet read") {
                Some(packet) if packet.track_id == 3 => break packet,
                Some(_) => (),
                None => panic!("selected packet missing"),
            }
        };
        let batch_packet = batch
            .next_packet()
            .expect("batch packet read")
            .expect("selected packet");
        assert_eq!(stock_packet.pts, batch_packet.pts);
        assert_eq!(stock_packet.dur, batch_packet.dur);
        assert_eq!(stock_packet.trim_start, batch_packet.trim_start);
        assert_eq!(stock_packet.trim_end, batch_packet.trim_end);
        assert_eq!(stock_packet.data, batch_packet.data);
    }

    #[test]
    fn replay_propagates_seek_io_failure() {
        use crate::OggReader;
        use std::io::{self, Read, Seek, SeekFrom};
        use symphonia_core::errors::Error;
        use symphonia_core::formats::FormatOptions;
        use symphonia_core::io::MediaSource;

        struct FailingSeek(Cursor<Vec<u8>>);
        impl Read for FailingSeek {
            fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
                self.0.read(buffer)
            }
        }
        impl Seek for FailingSeek {
            fn seek(&mut self, _: SeekFrom) -> io::Result<u64> {
                Err(io::Error::other("injected replay seek failure"))
            }
        }
        impl MediaSource for FailingSeek {
            fn is_seekable(&self) -> bool {
                true
            }
            fn byte_len(&self) -> Option<u64> {
                u64::try_from(self.0.get_ref().len()).ok()
            }
        }
        fn unused_prefix(
            _: &[u8],
            _: &mut dyn symphonia_core::io::ReadBytes,
        ) -> symphonia_core::errors::Result<u64> {
            unreachable!("Opus does not use the Vorbis setup parser")
        }
        let mut bytes = page(3, 0, 2, &[opus_header()]);
        bytes.extend(page(3, 1, 4, &[b"OpusTags\0\0\0\0\0\0\0\0", b"\0"]));
        let reader = MediaSourceStream::new(
            Box::new(FailingSeek(Cursor::new(bytes))),
            Default::default(),
        );
        match OggReader::try_new_batch_with_setup(reader, FormatOptions::default(), unused_prefix) {
            Err(Error::IoError(error)) => {
                assert_eq!(error.to_string(), "injected replay seek failure")
            }
            Err(error) => panic!("incorrect error category: {error}"),
            Ok(_) => panic!("seek failure must be returned"),
        }
    }

    #[test]
    fn legacy_batch_keeps_opus_comments_and_chapters() {
        use crate::OggReader;
        use symphonia_core::formats::{FormatOptions, FormatReader};
        let comments = [
            "TITLE=Example",
            "CHAPTER001=00:00:00.000",
            "CHAPTER001NAME=Beginning",
        ];
        let mut tags = b"OpusTags".to_vec();
        tags.extend_from_slice(&0u32.to_le_bytes());
        tags.extend_from_slice(
            &u32::try_from(comments.len())
                .expect("comment count fits u32")
                .to_le_bytes(),
        );
        for comment in comments {
            tags.extend_from_slice(
                &u32::try_from(comment.len())
                    .expect("comment length fits u32")
                    .to_le_bytes(),
            );
            tags.extend_from_slice(comment.as_bytes());
        }
        let mut bytes = page(3, 0, 2, &[opus_header()]);
        bytes.extend(page(3, 1, 4, &[&tags, b"\0"]));
        let mut reader = OggReader::try_new_batch(source(bytes), FormatOptions::default())
            .expect("legacy batch reader opens");
        assert!(reader.chapters().is_some(), "chapter side data is retained");
        let metadata = reader.metadata();
        let revision = metadata.current().expect("comment metadata is retained");
        assert!(!revision.media.tags.is_empty(), "title comment is retained");
    }

    #[test]
    fn start_probe_propagates_non_eof_read_failure() {
        use crate::logical::LogicalStream;
        use crate::mappings;
        use std::io::{self, Read, Seek, SeekFrom};
        use symphonia_core::errors::Error;
        use symphonia_core::io::MediaSource;

        struct FailProbeRead {
            cursor: Cursor<Vec<u8>>,
            fail_at: u64,
            armed: bool,
        }
        impl Read for FailProbeRead {
            fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
                if self.armed {
                    self.armed = false;
                    return Err(io::Error::other("injected probe read failure"));
                }
                self.cursor.read(buffer)
            }
        }
        impl Seek for FailProbeRead {
            fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
                let position = self.cursor.seek(to)?;
                if position == self.fail_at {
                    self.armed = true;
                }
                Ok(position)
            }
        }
        impl MediaSource for FailProbeRead {
            fn is_seekable(&self) -> bool {
                true
            }
            fn byte_len(&self) -> Option<u64> {
                u64::try_from(self.cursor.get_ref().len()).ok()
            }
        }
        let mut bytes = page(99, 0, 2, &[opus_header()]);
        bytes.extend(page(3, 0, 2, &[opus_header()]));
        let cutoff_start = u64::try_from(bytes.len()).expect("fixture length fits u64");
        bytes.extend(page(99, 1, 0, &[b"OpusTags\0\0\0\0\0\0\0\0", b"\0"]));
        let cutoff_end = u64::try_from(bytes.len()).expect("fixture length fits u64");
        bytes.extend(page(3, 1, 4, &[b"OpusTags\0\0\0\0\0\0\0\0", b"\0"]));
        let source = FailProbeRead {
            cursor: Cursor::new(bytes),
            fail_at: cutoff_end,
            armed: false,
        };
        let mut reader = MediaSourceStream::new(Box::new(source), Default::default());
        let mut pages = PageReader::try_new(&mut reader).expect("first page");
        let mapper = mappings::detect(3, opus_header(), true, true)
            .expect("mapper detection")
            .expect("Opus mapper");
        let mut stream = LogicalStream::new(mapper, true);
        match super::probe_start(
            &mut reader,
            &mut pages,
            0,
            cutoff_start,
            cutoff_end,
            3,
            &mut stream,
        ) {
            Err(Error::IoError(error)) => {
                assert_eq!(error.to_string(), "injected probe read failure")
            }
            Err(error) => panic!("incorrect error category: {error}"),
            Ok(()) => panic!("probe read failure must be returned"),
        }
    }
}

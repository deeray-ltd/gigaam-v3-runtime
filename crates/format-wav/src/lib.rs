// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 Yuriy Krasilnikov
// Copyright (C) 2026 Deeray Ltd.

mod wav;
use gigaam_audio::{
    AudioFile, DecodedAudio, EncodedAudio, FileDecoder, FileDecoderProvider, FileFormatMatch,
};
use std::path::Path;
pub use wav::parse_wav;
pub fn read_wav(path: &Path) -> Result<DecodedAudio, String> {
    let bytes = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    parse_wav(&bytes)
}
pub fn open_encoded(encoded: EncodedAudio) -> Result<FileDecoder, String> {
    let (bytes, _) = encoded.into_parts();
    Ok(FileDecoder::from_reader(Box::new(wav::WavReader::open(
        std::io::Cursor::new(bytes),
    )?)))
}

/// Format provider supplied by the build composition.
pub struct Wave;

impl FileDecoderProvider for Wave {
    fn name(&self) -> &'static str {
        "wav"
    }

    fn identify(&self, prefix: &[u8], _hint: Option<&str>) -> FileFormatMatch {
        if wav::is_riff_wave(prefix) {
            FileFormatMatch::Exact
        } else {
            FileFormatMatch::None
        }
    }

    fn open(&self, source: Box<dyn AudioFile>, _hint: Option<&str>) -> Result<FileDecoder, String> {
        Ok(FileDecoder::from_reader(Box::new(wav::WavReader::open(
            source,
        )?)))
    }
}

#[cfg(test)]
mod request_context_tests {
    use super::*;
    use gigaam_audio::{AudioContext, AudioError, AudioScratch, FileDecoders};
    use std::io::{self, Cursor, Read, Seek, SeekFrom};
    use std::num::NonZeroUsize;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };

    struct Source {
        data: Cursor<Vec<u8>>,
        fail_data: bool,
        at_data: bool,
    }
    impl Read for Source {
        fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
            if self.fail_data && self.at_data {
                return Err(AudioError::Storage("injected spool failure".into()).into_io());
            }
            self.data.read(bytes)
        }
    }
    impl Seek for Source {
        fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
            let result = self.data.seek(pos)?;
            if matches!(pos, SeekFrom::Start(44)) {
                self.at_data = true;
            }
            Ok(result)
        }
    }
    fn wave() -> Vec<u8> {
        let mut bytes = b"RIFF".to_vec();
        bytes.extend_from_slice(&40_u32.to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16_u32.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&16000_u32.to_le_bytes());
        bytes.extend_from_slice(&32000_u32.to_le_bytes());
        bytes.extend_from_slice(&2_u16.to_le_bytes());
        bytes.extend_from_slice(&16_u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&4_u32.to_le_bytes());
        bytes.extend_from_slice(&[0, 0, 0, 0]);
        bytes
    }
    fn open(fail_data: bool, cancelled: Arc<AtomicBool>) -> Result<FileDecoder, AudioError> {
        let source = Source {
            data: Cursor::new(wave()),
            fail_data,
            at_data: false,
        };
        let context = AudioContext::new(
            move || {
                if cancelled.load(Ordering::SeqCst) {
                    Err(AudioError::Cancelled("cancelled".into()))
                } else {
                    Ok(())
                }
            },
            || -> Result<Box<dyn AudioScratch>, AudioError> {
                Err(AudioError::Storage("unused".into()))
            },
        );
        FileDecoders::new(vec![Arc::new(Wave)])
            .unwrap()
            .open_with_context(Box::new(source), None, context)
    }
    #[test]
    fn stock_wave_preserves_storage_failure_after_selection_and_is_terminal() {
        let mut decoder = open(true, Arc::new(AtomicBool::new(false))).unwrap();
        let error = decoder
            .next_chunk_typed(NonZeroUsize::new(4).unwrap())
            .unwrap_err();
        assert!(
            matches!(&error, AudioError::Storage(message) if message.contains("injected spool failure"))
        );
        assert_eq!(
            decoder
                .next_chunk_typed(NonZeroUsize::new(4).unwrap())
                .unwrap_err(),
            error
        );
    }
    #[test]
    fn stock_wave_preserves_cancellation_after_open() {
        let cancelled = Arc::new(AtomicBool::new(false));
        let mut decoder = open(false, cancelled.clone()).unwrap();
        cancelled.store(true, Ordering::SeqCst);
        let error = decoder
            .next_chunk_typed(NonZeroUsize::new(4).unwrap())
            .unwrap_err();
        assert!(matches!(&error, AudioError::Cancelled(message) if message.contains("cancelled")));
        assert_eq!(
            decoder
                .next_chunk_typed(NonZeroUsize::new(4).unwrap())
                .unwrap_err(),
            error
        );
    }
}

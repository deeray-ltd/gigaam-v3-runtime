// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 Yuriy Krasilnikov
// Copyright (C) 2026 Deeray Ltd.

//! Statically linked format selection for one file route.

use crate::{AudioContext, AudioError, AudioFile, EncodedAudio, FileDecoder};
use std::io::{Cursor, Seek};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FileFormatMatch {
    None,
    Fallback,
    Exact,
}

pub trait FileDecoderProvider: Send + Sync {
    fn name(&self) -> &'static str;
    fn identify(&self, prefix: &[u8], hint: Option<&str>) -> FileFormatMatch;
    fn open(&self, source: Box<dyn AudioFile>, hint: Option<&str>) -> Result<FileDecoder, String>;
    fn open_with_context(
        &self,
        source: Box<dyn AudioFile>,
        hint: Option<&str>,
        _context: AudioContext,
    ) -> Result<FileDecoder, AudioError> {
        self.open(source, hint).map_err(AudioError::Input)
    }
}

#[derive(Clone)]
pub struct FileDecoders(Arc<[Arc<dyn FileDecoderProvider>]>);

impl FileDecoders {
    pub fn new(providers: Vec<Arc<dyn FileDecoderProvider>>) -> Result<Self, String> {
        for (index, provider) in providers.iter().enumerate() {
            let name = provider.name();
            if name.is_empty() || providers[..index].iter().any(|prior| prior.name() == name) {
                return Err(format!("invalid or duplicate file decoder name: {name:?}"));
            }
        }
        Ok(Self(providers.into()))
    }

    pub fn open_encoded(&self, encoded: EncodedAudio) -> Result<FileDecoder, String> {
        let (bytes, hint) = encoded.into_parts();
        self.open(Box::new(Cursor::new(bytes)), hint.as_deref())
    }

    pub fn open(
        &self,
        source: Box<dyn AudioFile>,
        hint: Option<&str>,
    ) -> Result<FileDecoder, String> {
        self.open_impl(source, hint, None)
            .map_err(|error| error.to_string())
    }

    pub fn open_with_context(
        &self,
        source: Box<dyn AudioFile>,
        hint: Option<&str>,
        context: AudioContext,
    ) -> Result<FileDecoder, AudioError> {
        self.open_impl(source, hint, Some(context))
    }

    fn open_impl(
        &self,
        mut source: Box<dyn AudioFile>,
        hint: Option<&str>,
        context: Option<AudioContext>,
    ) -> Result<FileDecoder, AudioError> {
        const PROBE_BYTES: usize = 4096;
        if let Some(context) = &context {
            context.checkpoint()?;
        }
        source.rewind().map_err(AudioError::from_input_io)?;
        let mut prefix = [0; PROBE_BYTES];
        let mut filled = 0;
        while filled < prefix.len() {
            if let Some(context) = &context {
                context.checkpoint()?;
            }
            let count = source
                .read(&mut prefix[filled..])
                .map_err(AudioError::from_input_io)?;
            if count == 0 {
                break;
            }
            filled = filled
                .checked_add(count)
                .filter(|&next| next <= prefix.len())
                .ok_or_else(|| {
                    AudioError::Input(
                        "file decoder source reported an invalid byte count".to_owned(),
                    )
                })?;
        }
        if let Some(context) = &context {
            context.checkpoint()?;
        }
        source.rewind().map_err(AudioError::from_input_io)?;
        if filled == 0 {
            return Err(AudioError::Input(
                "encoded audio bytes must not be empty".into(),
            ));
        }
        let mut exact = None;
        let mut fallback = None;
        let mut ambiguous_fallback = false;
        for provider in self.0.iter() {
            match provider.identify(&prefix[..filled], hint) {
                FileFormatMatch::None => {}
                FileFormatMatch::Fallback => {
                    ambiguous_fallback |= fallback.replace(provider).is_some();
                }
                FileFormatMatch::Exact => {
                    if exact.replace(provider).is_some() {
                        return Err(AudioError::Input(
                            "ambiguous audio format on this route".into(),
                        ));
                    }
                }
            }
        }
        let provider = match (exact, fallback) {
            (Some(provider), _) => provider,
            (None, Some(provider)) if !ambiguous_fallback => provider,
            (None, Some(_)) => {
                return Err(AudioError::Input(
                    "ambiguous fallback audio format on this route".into(),
                ));
            }
            (None, None) => {
                return Err(AudioError::Input(
                    "audio format is unavailable on this route".into(),
                ));
            }
        };
        match context {
            Some(context) => {
                let fault = crate::context::SourceFault::default();
                let source = Box::new(crate::context::RequestSource::new(
                    source,
                    context.clone(),
                    fault.clone(),
                ));
                let checkpoint_context = context.clone();
                let checkpoint_fault = fault.clone();
                let monitored_context = AudioContext::new(
                    move || match checkpoint_fault.get() {
                        Some(error) => Err(error),
                        None => checkpoint_context
                            .checkpoint()
                            .map_err(|error| checkpoint_fault.record(error)),
                    },
                    move || context.create_scratch(),
                );
                let result = provider.open_with_context(source, hint, monitored_context);
                if let Some(error) = fault.get() {
                    return Err(error.with_terminal_diagnostic(result.as_ref().err()));
                }
                result.map(|mut decoder| {
                    decoder.set_source_fault(fault);
                    decoder
                })
            }
            None => provider.open(source, hint).map_err(AudioError::Input),
        }
    }
}

#[cfg(test)]
mod context_tests {
    use super::*;
    use crate::{AudioError, AudioScratch};
    use std::io::{self, Read, Seek, SeekFrom};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct FailingSource;
    impl Read for FailingSource {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
            Err(AudioError::Cancelled("cancelled in read".into()).into_io())
        }
    }
    impl Seek for FailingSource {
        fn seek(&mut self, _: SeekFrom) -> io::Result<u64> {
            Ok(0)
        }
    }
    fn context() -> AudioContext {
        AudioContext::new(
            || Ok(()),
            || -> Result<Box<dyn AudioScratch>, AudioError> {
                Err(AudioError::Storage("no scratch".into()))
            },
        )
    }
    #[test]
    fn source_cancellation_survives_io_and_is_not_retried() {
        let decoders = FileDecoders::new(vec![]).unwrap();
        let error = match decoders.open_with_context(Box::new(FailingSource), None, context()) {
            Err(error) => error,
            Ok(_) => panic!("unexpected decoder"),
        };
        assert_eq!(error, AudioError::Cancelled("cancelled in read".into()));
        assert_ne!(
            AudioError::Cancelled("x".into()).into_io().kind(),
            io::ErrorKind::Interrupted
        );
    }
    #[test]
    fn checkpoint_stops_before_source_probe() {
        let calls = Arc::new(AtomicUsize::new(0));
        let seen = calls.clone();
        let context = AudioContext::new(
            move || {
                seen.fetch_add(1, Ordering::SeqCst);
                Err(AudioError::Cancelled("stop".into()))
            },
            || Err(AudioError::Storage("unused".into())),
        );
        let decoders = FileDecoders::new(vec![]).unwrap();
        assert!(
            matches!(decoders.open_with_context(Box::new(FailingSource), None, context), Err(AudioError::Cancelled(message)) if message == "stop")
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }
}

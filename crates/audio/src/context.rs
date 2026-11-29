// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 Yuriy Krasilnikov
// Copyright (C) 2026 Deeray Ltd.

use std::io::{Read, Seek, Write};
use std::sync::Arc;

/// Failure category retained across format, replay and request boundaries.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AudioError {
    Input(String),
    Storage(String),
    Cancelled(String),
}
impl std::fmt::Display for AudioError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Input(s) | Self::Storage(s) | Self::Cancelled(s) => f.write_str(s),
        }
    }
}
impl std::error::Error for AudioError {}

/// Caller-owned seekable storage, charged and reclaimed by its implementation.
pub trait AudioScratch: Read + Write + Seek + Send + Sync {}
impl<T: Read + Write + Seek + Send + Sync> AudioScratch for T {}

/// Resources retained by a decoder for the lifetime of an individual request.
#[derive(Clone)]
pub struct AudioContext {
    checkpoint: Arc<dyn Fn() -> Result<(), AudioError> + Send + Sync>,
    create_scratch: Arc<dyn Fn() -> Result<Box<dyn AudioScratch>, AudioError> + Send + Sync>,
}
impl AudioContext {
    pub fn new(
        checkpoint: impl Fn() -> Result<(), AudioError> + Send + Sync + 'static,
        create_scratch: impl Fn() -> Result<Box<dyn AudioScratch>, AudioError> + Send + Sync + 'static,
    ) -> Self {
        Self {
            checkpoint: Arc::new(checkpoint),
            create_scratch: Arc::new(create_scratch),
        }
    }
    pub fn checkpoint(&self) -> Result<(), AudioError> {
        (self.checkpoint)()
    }
    pub fn create_scratch(&self) -> Result<Box<dyn AudioScratch>, AudioError> {
        (self.create_scratch)()
    }
}
impl Default for AudioContext {
    fn default() -> Self {
        Self::new(
            || Ok(()),
            || {
                Err(AudioError::Storage(
                    "audio scratch storage is unavailable".into(),
                ))
            },
        )
    }
}

impl AudioError {
    /// Preserve a typed cause carried through a synchronous I/O interface.
    pub fn from_input_io(error: std::io::Error) -> Self {
        error
            .get_ref()
            .and_then(|cause| cause.downcast_ref::<Self>())
            .cloned()
            .unwrap_or_else(|| Self::Input(error.to_string()))
    }

    /// Retain the observed source category and cause alongside a distinct terminal diagnostic.
    pub(crate) fn with_terminal_diagnostic(self, terminal: Option<&Self>) -> Self {
        let Some(terminal) = terminal.filter(|terminal| *terminal != &self) else {
            return self;
        };
        match self {
            Self::Input(message) => Self::Input(format!("{message}; {terminal}")),
            Self::Storage(message) => Self::Storage(format!("{message}; {terminal}")),
            Self::Cancelled(message) => Self::Cancelled(format!("{message}; {terminal}")),
        }
    }

    /// `Other` prevents standard readers from automatically retrying cancellation.
    pub fn into_io(self) -> std::io::Error {
        std::io::Error::other(self)
    }
}

/// A request's first observed source or cancellation failure, shared with its decoder.
#[derive(Clone, Default)]
pub(crate) struct SourceFault(Arc<std::sync::Mutex<Option<AudioError>>>);
impl SourceFault {
    pub(crate) fn get(&self) -> Option<AudioError> {
        self.0
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .clone()
    }
    pub(crate) fn record(&self, error: AudioError) -> AudioError {
        let mut fault = self.0.lock().unwrap_or_else(|poison| poison.into_inner());
        fault.get_or_insert(error).clone()
    }
}

pub(crate) struct RequestSource {
    source: Box<dyn crate::AudioFile>,
    context: AudioContext,
    fault: SourceFault,
}
impl RequestSource {
    pub(crate) fn new(
        source: Box<dyn crate::AudioFile>,
        context: AudioContext,
        fault: SourceFault,
    ) -> Self {
        Self {
            source,
            context,
            fault,
        }
    }
    fn checkpoint(&self) -> std::io::Result<()> {
        self.context.checkpoint().map_err(|error| {
            self.fault.record(error.clone());
            error.into_io()
        })
    }
    fn source_error(&self, error: std::io::Error) -> std::io::Error {
        if error.kind() == std::io::ErrorKind::Interrupted {
            return error;
        }
        let error = AudioError::from_input_io(error);
        self.fault.record(error.clone());
        error.into_io()
    }
}
impl Read for RequestSource {
    fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
        self.checkpoint()?;
        self.source
            .read(bytes)
            .map_err(|error| self.source_error(error))
    }
}
impl Seek for RequestSource {
    fn seek(&mut self, position: std::io::SeekFrom) -> std::io::Result<u64> {
        self.checkpoint()?;
        self.source
            .seek(position)
            .map_err(|error| self.source_error(error))
    }
}

#[cfg(test)]
mod diagnostic_tests {
    use super::AudioError;

    #[test]
    fn exact_typed_error_is_not_repeated() {
        let error = AudioError::Storage("source failed".into());
        assert_eq!(error.clone().with_terminal_diagnostic(Some(&error)), error);
    }
}

#[cfg(test)]
mod source_error_tests {
    use super::{AudioContext, AudioError, RequestSource, SourceFault};
    use std::io::{self, Read, Seek, SeekFrom};

    struct DistinctFailures;
    impl Read for DistinctFailures {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
            Err(AudioError::Storage("read failed".into()).into_io())
        }
    }
    impl Seek for DistinctFailures {
        fn seek(&mut self, _: SeekFrom) -> io::Result<u64> {
            Err(AudioError::Input("restore seek failed".into()).into_io())
        }
    }

    #[test]
    fn operations_return_their_own_failure_while_first_fault_remains_sticky() {
        let fault = SourceFault::default();
        let mut source = RequestSource::new(
            Box::new(DistinctFailures),
            AudioContext::default(),
            fault.clone(),
        );
        let read_error = AudioError::from_input_io(source.read(&mut [0]).unwrap_err());
        let seek_error = AudioError::from_input_io(source.seek(SeekFrom::Start(0)).unwrap_err());
        assert_eq!(read_error, AudioError::Storage("read failed".into()));
        assert_eq!(seek_error, AudioError::Input("restore seek failed".into()));
        assert_eq!(fault.get(), Some(AudioError::Storage("read failed".into())));
    }
}

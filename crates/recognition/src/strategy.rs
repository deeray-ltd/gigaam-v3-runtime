// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 Yuriy Krasilnikov
// Copyright (C) 2026 Deeray Ltd.

//! Strategy registration, capability admission and bounded decoding interfaces.
pub use crate::ctc::CtcSilencePolicy;
pub use crate::{ExecutionControl, FrameLabelKind, FrameLabels, ScoreDetail, Token};
pub use half::f16;

pub struct Rows<'a, T> {
    values: &'a [T],
    width: usize,
}
impl<'a, T> Rows<'a, T> {
    pub fn new(values: &'a [T], frames: usize, width: usize) -> Result<Self, String> {
        if width == 0 || frames.checked_mul(width) != Some(values.len()) {
            return Err("invalid row geometry".into());
        }
        Ok(Self { values, width })
    }
    pub fn values(&self) -> &'a [T] {
        self.values
    }
    pub fn len(&self) -> usize {
        self.values.len() / self.width
    }
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
    pub fn width(&self) -> usize {
        self.width
    }
    pub fn row(&self, index: usize) -> Result<&'a [T], String> {
        self.values
            .chunks_exact(self.width)
            .nth(index)
            .ok_or_else(|| "frame outside output".into())
    }
}

pub struct CtcInput<'a> {
    rows: Rows<'a, f32>,
    blank: usize,
    silence: CtcSilencePolicy,
    detail: ScoreDetail,
    control: &'a ExecutionControl,
    requested_output: OutputRequest,
}
impl<'a> CtcInput<'a> {
    /// Returns the admitted request. A silence request also requests labels for mask validation.
    pub fn requested_output(&self) -> OutputRequest {
        self.requested_output
    }
    pub fn rows(&self) -> &Rows<'a, f32> {
        &self.rows
    }
    pub fn blank(&self) -> usize {
        self.blank
    }
    pub fn silence(&self) -> CtcSilencePolicy {
        self.silence
    }
    pub fn detail(&self) -> ScoreDetail {
        self.detail
    }
    pub fn control(&self) -> &ExecutionControl {
        self.control
    }
    pub fn new(
        rows: Rows<'a, f32>,
        blank: usize,
        silence: CtcSilencePolicy,
        detail: ScoreDetail,
        control: &'a ExecutionControl,
    ) -> Result<Self, String> {
        control.checkpoint()?;
        if blank >= rows.width()
            || matches!(silence,CtcSilencePolicy::BlankAndSpace{space_token} if space_token >= rows.width())
        {
            return Err("invalid CTC labels".into());
        }
        for row in rows.values.chunks_exact(rows.width) {
            control.checkpoint()?;
            if row.iter().any(|x| !x.is_finite()) {
                return Err("nonfinite CTC row".into());
            }
        }
        Ok(Self {
            rows,
            blank,
            silence,
            detail,
            control,
            requested_output: OutputRequest {
                detail,
                ..OutputRequest::plain()
            },
        })
    }
}
pub struct CtcOutput {
    pub tokens: Vec<Token>,
    pub silence: Option<Vec<bool>>,
    pub labels: Option<FrameLabels>,
}
pub trait CtcStrategy: Send {
    fn search(&mut self, input: CtcInput<'_>) -> Result<CtcOutput, String>;
}
pub struct RnntOutput {
    pub tokens: Vec<Token>,
    pub silence: Option<Vec<bool>>,
}
pub trait RnntStrategy: Send {
    fn search(&mut self, input: RnntInput<'_>) -> Result<RnntOutput, String>;
}

pub enum RnntInput<'a> {
    F32F32(Context<'a, f32, f32>),
    F32F16(Context<'a, f32, f16>),
    F16F16(Context<'a, f16, f16>),
}
pub struct RnntMetadata<'a> {
    pub frame_count: usize,
    pub vocabulary: usize,
    pub blank: usize,
    pub max_symbols_per_step: usize,
    pub detail: ScoreDetail,
    pub control: &'a ExecutionControl,
}
impl RnntInput<'_> {
    pub fn metadata(&self) -> RnntMetadata<'_> {
        match self {
            Self::F32F32(ctx) => ctx.metadata(),
            Self::F32F16(ctx) => ctx.metadata(),
            Self::F16F16(ctx) => ctx.metadata(),
        }
    }
}
// Private storage is owned by its hypothesis. No public constructors, Clone, or references.
pub struct PredictionState<H> {
    pub(crate) decoder: Vec<H>,
    pub(crate) hidden: Vec<H>,
    pub(crate) cell: Vec<H>,
}
pub(crate) trait Head<F, H>: Send {
    fn start(&mut self, blank: usize) -> Result<PredictionState<H>, String>;
    fn prepare(&mut self, frame: &[F]) -> Result<(), String>;
    fn select(&mut self, frame: &[F], state: &PredictionState<H>) -> Result<usize, String>;
    fn scored(&mut self, frame: &[F], state: &PredictionState<H>) -> Result<(usize, f64), String>;
    fn logits(&mut self, frame: &[F], state: &PredictionState<H>) -> Result<Vec<f32>, String>;
    fn advance(&mut self, token: usize, state: &mut PredictionState<H>) -> Result<(), String>;
    fn child(
        &mut self,
        token: usize,
        state: &PredictionState<H>,
    ) -> Result<PredictionState<H>, String>;
}
pub struct Context<'a, F, H> {
    rows: Rows<'a, F>,
    head: &'a mut dyn Head<F, H>,
    control: &'a ExecutionControl,
    blank: usize,
    vocabulary: usize,
    max_symbols_per_step: usize,
    detail: ScoreDetail,
}
impl<'a, F, H> Context<'a, F, H> {
    pub(crate) fn new(
        rows: Rows<'a, F>,
        head: &'a mut dyn Head<F, H>,
        control: &'a ExecutionControl,
        blank: usize,
        vocabulary: usize,
        max_symbols_per_step: usize,
        detail: ScoreDetail,
    ) -> Result<Self, String> {
        control.checkpoint()?;
        if vocabulary == 0 || blank >= vocabulary || max_symbols_per_step == 0 {
            return Err("invalid RNN-T geometry".into());
        }
        Ok(Self {
            rows,
            head,
            control,
            blank,
            vocabulary,
            max_symbols_per_step,
            detail,
        })
    }

    pub(crate) fn into_parts(
        self,
    ) -> (
        Rows<'a, F>,
        &'a mut dyn Head<F, H>,
        &'a ExecutionControl,
        usize,
        usize,
        usize,
        ScoreDetail,
    ) {
        (
            self.rows,
            self.head,
            self.control,
            self.blank,
            self.vocabulary,
            self.max_symbols_per_step,
            self.detail,
        )
    }
    fn metadata(&self) -> RnntMetadata<'_> {
        RnntMetadata {
            frame_count: self.frame_count(),
            vocabulary: self.vocabulary,
            blank: self.blank,
            max_symbols_per_step: self.max_symbols_per_step,
            detail: self.detail,
            control: self.control,
        }
    }
    pub fn control(&self) -> &ExecutionControl {
        self.control
    }
    pub fn blank(&self) -> usize {
        self.blank
    }
    pub fn vocabulary(&self) -> usize {
        self.vocabulary
    }
    pub fn max_symbols_per_step(&self) -> usize {
        self.max_symbols_per_step
    }
    pub fn detail(&self) -> ScoreDetail {
        self.detail
    }
    pub fn frame_count(&self) -> usize {
        self.rows.len()
    }
    pub fn start(&mut self) -> Result<PredictionState<H>, String> {
        self.control.checkpoint()?;
        let value = self.head.start(self.blank)?;
        self.control.checkpoint()?;
        Ok(value)
    }
    pub fn prepare(&mut self, index: usize) -> Result<Prepared<'_, F, H>, String> {
        self.control.checkpoint()?;
        let row = self.rows.row(index)?;
        self.head.prepare(row)?;
        self.control.checkpoint()?;
        Ok(Prepared {
            row,
            head: self.head,
            control: self.control,
            blank: self.blank,
            vocabulary: self.vocabulary,
        })
    }
}
pub struct Prepared<'a, F, H> {
    row: &'a [F],
    head: &'a mut dyn Head<F, H>,
    control: &'a ExecutionControl,
    blank: usize,
    vocabulary: usize,
}
impl<F, H> Prepared<'_, F, H> {
    pub fn values(&self) -> &[F] {
        self.row
    }
    pub fn select(&mut self, state: &PredictionState<H>) -> Result<usize, String> {
        self.control.checkpoint()?;
        let value = self.head.select(self.row, state)?;
        if value >= self.vocabulary {
            return Err("invalid joint selection".into());
        }
        self.control.checkpoint()?;
        Ok(value)
    }
    pub fn select_scored(&mut self, state: &PredictionState<H>) -> Result<(usize, f64), String> {
        self.control.checkpoint()?;
        let value = self.head.scored(self.row, state)?;
        if value.0 >= self.vocabulary || !value.1.is_finite() || value.1 > 0.0 {
            return Err("invalid scored joint selection".into());
        }
        self.control.checkpoint()?;
        Ok(value)
    }
    pub fn distribution(&mut self, state: &PredictionState<H>) -> Result<Vec<f32>, String> {
        self.control.checkpoint()?;
        let row = self.head.logits(self.row, state)?;
        if row.len() != self.vocabulary || row.iter().any(|v| !v.is_finite()) {
            return Err("invalid joint row".into());
        }
        self.control.checkpoint()?;
        Ok(row)
    }
    fn emission(&self, token: usize) -> Result<(), String> {
        self.control.checkpoint()?;
        if token == self.blank || token >= self.vocabulary {
            return Err("invalid nonblank emission".into());
        }
        Ok(())
    }
    pub fn advance(&mut self, token: usize, state: &mut PredictionState<H>) -> Result<(), String> {
        self.emission(token)?;
        self.head.advance(token, state)?;
        self.control.checkpoint()
    }
    pub fn child(
        &mut self,
        token: usize,
        state: &PredictionState<H>,
    ) -> Result<PredictionState<H>, String> {
        self.emission(token)?;
        let value = self.head.child(token, state)?;
        self.control.checkpoint()?;
        Ok(value)
    }
}

use gigaam_model_package::{ModelFamily, VariantArtifacts, VariantPackage};
use std::collections::BTreeMap;
use std::num::NonZeroUsize;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
/// Package geometry captured when a strategy is prepared.
pub struct StrategyGeometry {
    pub vocabulary: usize,
    pub blank: usize,
    pub max_symbols_per_step: Option<usize>,
}
pub use crate::SilenceCapability;
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
/// Output semantics declared by a prepared strategy.
pub struct StrategyCapabilities {
    pub token_scores: bool,
    pub labels: Option<FrameLabelKind>,
    pub silence: Option<SilenceCapability>,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LabelRequest {
    None,
    Any,
    Kind(FrameLabelKind),
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
/// Output semantics requested for one decoding call.
pub struct OutputRequest {
    pub detail: ScoreDetail,
    pub labels: LabelRequest,
    pub silence: Option<SilenceCapability>,
}
impl OutputRequest {
    pub fn plain() -> Self {
        Self {
            detail: ScoreDetail::None,
            labels: LabelRequest::None,
            silence: None,
        }
    }
}
/// Strategy-owned parameter names and values.
pub type DecodingParameters = BTreeMap<String, String>;
#[derive(Clone, Debug)]
pub struct DecodingRequest {
    id: String,
    parameters: DecodingParameters,
    cli_width: Option<String>,
    env_width: Option<String>,
}
impl DecodingRequest {
    pub fn resolve(
        cli_id: Option<&str>,
        env_id: Option<&str>,
        cli_width: Option<&str>,
        env_width: Option<&str>,
        params: &[String],
    ) -> Result<Self, String> {
        let id = match (cli_id, env_id) {
            (Some(a), Some(b)) if a != b => return Err("decoding settings conflict".into()),
            (Some(a), _) | (_, Some(a)) => a,
            _ => "greedy",
        };
        if id.is_empty() {
            return Err("empty strategy ID".into());
        }
        let mut parameters = BTreeMap::new();
        for value in params {
            let (key, val) = value
                .split_once('=')
                .ok_or("parameter requires KEY=VALUE")?;
            if key.is_empty() || parameters.insert(key.to_owned(), val.to_owned()).is_some() {
                return Err("empty or duplicate parameter".into());
            }
        }
        // Parse both legacy widths even when the chosen factory is custom.
        for value in [cli_width, env_width].into_iter().flatten() {
            parse_width(value)?;
        }
        if let (Some(a), Some(b)) = (cli_width, env_width)
            && parse_width(a)? != parse_width(b)?
        {
            return Err("beam width settings conflict".into());
        }
        Ok(Self {
            id: id.into(),
            parameters,
            cli_width: cli_width.map(str::to_owned),
            env_width: env_width.map(str::to_owned),
        })
    }
    pub fn legacy_mode(&self) -> Result<crate::DecodingMode, String> {
        if self.parameters.keys().any(|key| key != "width") {
            return Err("unsupported decoding parameters".into());
        }
        let mut width = self
            .parameters
            .get("width")
            .map(|v| parse_width(v))
            .transpose()?;
        for value in [self.cli_width.as_deref(), self.env_width.as_deref()]
            .into_iter()
            .flatten()
        {
            let parsed = parse_width(value)?;
            if width.is_some_and(|prior| prior != parsed) {
                return Err("beam width settings conflict".into());
            }
            width = Some(parsed);
        }
        match (self.id.as_str(), width) {
            ("greedy", None) => Ok(crate::DecodingMode::Greedy),
            ("greedy", Some(_)) => Err("beam width requires beam decoding".into()),
            ("beam", Some(width)) => Ok(crate::DecodingMode::Beam { width }),
            ("beam", None) => Err("beam decoding requires explicit width".into()),
            _ => Err("legacy packages require built-in decoding".into()),
        }
    }
    pub fn builtin(mode: crate::DecodingMode) -> Self {
        match mode {
            crate::DecodingMode::Greedy => Self {
                id: "greedy".into(),
                parameters: BTreeMap::new(),
                cli_width: None,
                env_width: None,
            },
            crate::DecodingMode::Beam { width } => Self {
                id: "beam".into(),
                parameters: BTreeMap::from([("width".into(), width.to_string())]),
                cli_width: None,
                env_width: None,
            },
        }
    }
}
fn parse_width(value: &str) -> Result<NonZeroUsize, String> {
    if value.is_empty() || !value.bytes().all(|v| v.is_ascii_digit()) {
        return Err("beam width must be a positive integer".into());
    }
    value
        .parse()
        .map_err(|_| "beam width must be a positive integer".into())
}
/// Registers a family-specific strategy and prepares its configuration.
pub trait StrategyFactory: Send + Sync {
    fn identity(&self) -> (ModelFamily, &str);
    fn prepare(
        &self,
        geometry: StrategyGeometry,
        parameters: &DecodingParameters,
    ) -> Result<Box<dyn PreparedStrategy>, String>;
}
/// Reusable prepared configuration from which independent strategies are created.
pub trait PreparedStrategy: Send + Sync {
    fn capabilities(&self) -> StrategyCapabilities;
    /// Returns normalized, nonsecret parameters suitable for diagnostics and persisted evidence.
    /// Do not include private configuration or secrets.
    fn effective_parameters(&self) -> DecodingParameters;
    fn create(&self) -> Strategy;
}
pub enum Strategy {
    Ctc(Box<dyn CtcStrategy>),
    Rnnt(Box<dyn RnntStrategy>),
}
#[derive(Clone, Debug)]
/// Immutable identity, capabilities and reportable parameters of a selection.
pub struct StrategyDescriptor {
    id: String,
    family: ModelFamily,
    capabilities: StrategyCapabilities,
    parameters: DecodingParameters,
    legacy_mode: Option<crate::DecodingMode>,
}
impl StrategyDescriptor {
    pub fn id(&self) -> &str {
        &self.id
    }
    pub fn family(&self) -> ModelFamily {
        self.family
    }
    pub fn capabilities(&self) -> StrategyCapabilities {
        self.capabilities
    }
    pub fn parameters(&self) -> &DecodingParameters {
        &self.parameters
    }
    pub fn legacy_mode(&self) -> Option<crate::DecodingMode> {
        self.legacy_mode
    }
    pub fn admit(&self, output: OutputRequest) -> Result<(), String> {
        if matches!(output.detail, ScoreDetail::TokenLogProbabilities)
            && !self.capabilities.token_scores
        {
            return Err("token scores unavailable".into());
        }
        if match output.labels {
            LabelRequest::None => false,
            LabelRequest::Any => self.capabilities.labels.is_none(),
            LabelRequest::Kind(kind) => self.capabilities.labels != Some(kind),
        } {
            return Err("frame labels unavailable".into());
        }
        if output.silence.is_some() && output.silence != self.capabilities.silence {
            return Err("silence capability unavailable".into());
        }
        Ok(())
    }
}
fn validate_capabilities(family: ModelFamily, caps: StrategyCapabilities) -> Result<(), String> {
    let valid = matches!(
        (family, caps.labels, caps.silence),
        (ModelFamily::Ctc, _, None)
            | (
                ModelFamily::Ctc,
                Some(FrameLabelKind::GreedyArgmax),
                Some(SilenceCapability::LegacyBlank)
            )
            | (
                ModelFamily::Ctc,
                Some(FrameLabelKind::CtcRepresentativePath),
                Some(SilenceCapability::RepresentativeAlignment)
            )
            | (
                ModelFamily::Rnnt,
                None,
                None | Some(SilenceCapability::TokenAbsence)
            )
    );
    if valid {
        Ok(())
    } else {
        Err("invalid family capabilities".into())
    }
}
pub struct StrategyRegistry {
    factories: BTreeMap<(u8, String), (Box<dyn StrategyFactory>, bool)>,
}
fn family_key(f: ModelFamily) -> u8 {
    match f {
        ModelFamily::Ctc => 0,
        ModelFamily::Rnnt => 1,
    }
}
fn geometry(pack: &VariantPackage) -> Result<StrategyGeometry, String> {
    Ok(StrategyGeometry {
        vocabulary: pack
            .tokenizer()
            .blank_id()
            .checked_add(1)
            .ok_or("strategy vocabulary overflow")?,
        blank: pack.tokenizer().blank_id(),
        max_symbols_per_step: match pack.artifacts() {
            VariantArtifacts::Ctc(_) => None,
            VariantArtifacts::Rnnt(r) => Some(r.max_symbols_per_step()),
        },
    })
}
impl Default for StrategyRegistry {
    fn default() -> Self {
        Self::new()
    }
}
impl StrategyRegistry {
    pub fn new() -> Self {
        Self {
            factories: BTreeMap::new(),
        }
    }
    pub fn with_builtins() -> Self {
        let mut s = Self::new();
        for family in [ModelFamily::Ctc, ModelFamily::Rnnt] {
            for id in ["greedy", "beam"] {
                s.factories.insert(
                    (family_key(family), id.into()),
                    (Box::new(BuiltinFactory { family, id }), true),
                );
            }
        }
        s
    }
    pub fn register(&mut self, factory: Box<dyn StrategyFactory>) -> Result<(), String> {
        let (family, id) = factory.identity();
        if id.is_empty() {
            return Err("empty strategy ID".into());
        }
        let key = (family_key(family), id.to_owned());
        if self.factories.contains_key(&key) {
            return Err("duplicate registration".into());
        }
        self.factories.insert(key, (factory, false));
        Ok(())
    }
    pub fn prepare(
        &self,
        pack: &VariantPackage,
        request: &DecodingRequest,
    ) -> Result<PreparedSelection, String> {
        let family = pack.variant().family();
        let g = geometry(pack)?;
        if g.vocabulary == 0
            || g.blank >= g.vocabulary
            || (family == ModelFamily::Rnnt && g.max_symbols_per_step == Some(0))
        {
            return Err("invalid strategy geometry".into());
        }
        let (factory, builtin) = self
            .factories
            .get(&(family_key(family), request.id.clone()))
            .ok_or("unknown strategy for family")?;
        let mut parameters = request.parameters.clone();
        let mut width = if *builtin || request.cli_width.is_some() || request.env_width.is_some() {
            parameters
                .get("width")
                .map(|v| parse_width(v))
                .transpose()?
        } else {
            None
        };
        for value in [request.cli_width.as_deref(), request.env_width.as_deref()]
            .into_iter()
            .flatten()
        {
            let n = parse_width(value)?;
            if width.is_some_and(|old| old != n) {
                return Err("beam width settings conflict".into());
            }
            width = Some(n);
        }
        if let Some(n) = width {
            parameters.insert("width".into(), n.to_string());
        }
        let prepared = factory.prepare(g, &parameters)?;
        let caps = prepared.capabilities();
        validate_capabilities(family, caps)?;
        let legacy_mode = if *builtin && request.id == "greedy" && parameters.is_empty() {
            Some(crate::DecodingMode::Greedy)
        } else if *builtin && request.id == "beam" && parameters.len() == 1 {
            width.map(|width| crate::DecodingMode::Beam { width })
        } else {
            None
        };
        if let Some(mode) = legacy_mode {
            crate::validate_variant_mode(pack, mode)?;
        }
        let descriptor = StrategyDescriptor {
            id: request.id.clone(),
            family,
            capabilities: caps,
            parameters: prepared.effective_parameters(),
            legacy_mode,
        };
        Ok(PreparedSelection {
            descriptor,
            geometry: g,
            prepared,
        })
    }
}
struct BuiltinFactory {
    family: ModelFamily,
    id: &'static str,
}
struct BuiltinPrepared {
    family: ModelFamily,
    mode: crate::DecodingMode,
}
impl StrategyFactory for BuiltinFactory {
    fn identity(&self) -> (ModelFamily, &str) {
        (self.family, self.id)
    }
    fn prepare(
        &self,
        _: StrategyGeometry,
        params: &DecodingParameters,
    ) -> Result<Box<dyn PreparedStrategy>, String> {
        let mode = match self.id {
            "greedy" if params.is_empty() => crate::DecodingMode::Greedy,
            "beam" if params.len() == 1 => crate::DecodingMode::Beam {
                width: parse_width(
                    params
                        .get("width")
                        .ok_or("beam decoding requires explicit width")?,
                )?,
            },
            "beam" if params.is_empty() => {
                return Err("beam decoding requires explicit width".into());
            }
            _ => return Err("unsupported decoding parameters".into()),
        };
        Ok(Box::new(BuiltinPrepared {
            family: self.family,
            mode,
        }))
    }
}
impl PreparedStrategy for BuiltinPrepared {
    fn capabilities(&self) -> StrategyCapabilities {
        StrategyCapabilities {
            token_scores: true,
            labels: match (self.family, self.mode) {
                (ModelFamily::Ctc, crate::DecodingMode::Greedy) => {
                    Some(FrameLabelKind::GreedyArgmax)
                }
                (ModelFamily::Ctc, crate::DecodingMode::Beam { .. }) => {
                    Some(FrameLabelKind::CtcRepresentativePath)
                }
                _ => None,
            },
            silence: Some(match (self.family, self.mode) {
                (ModelFamily::Ctc, crate::DecodingMode::Greedy) => SilenceCapability::LegacyBlank,
                (ModelFamily::Ctc, crate::DecodingMode::Beam { .. }) => {
                    SilenceCapability::RepresentativeAlignment
                }
                (ModelFamily::Rnnt, _) => SilenceCapability::TokenAbsence,
            }),
        }
    }
    fn effective_parameters(&self) -> DecodingParameters {
        match self.mode {
            crate::DecodingMode::Greedy => BTreeMap::new(),
            crate::DecodingMode::Beam { width } => {
                BTreeMap::from([("width".into(), width.to_string())])
            }
        }
    }
    fn create(&self) -> Strategy {
        match self.family {
            ModelFamily::Ctc => Strategy::Ctc(crate::ctc::builtin_strategy(self.mode)),
            ModelFamily::Rnnt => Strategy::Rnnt(crate::ort_rnnt::builtin_strategy(self.mode)),
        }
    }
}
/// A prepared strategy bound to the package geometry used during preparation.
pub struct PreparedSelection {
    descriptor: StrategyDescriptor,
    geometry: StrategyGeometry,
    prepared: Box<dyn PreparedStrategy>,
}
impl PreparedSelection {
    pub fn descriptor(&self) -> &StrategyDescriptor {
        &self.descriptor
    }
    pub fn validate_package(&self, pack: &VariantPackage) -> Result<(), String> {
        if self.descriptor.family != pack.variant().family() || self.geometry != geometry(pack)? {
            return Err("package differs from prepared geometry".into());
        }
        Ok(())
    }
    pub fn create(&self) -> Result<BoundStrategy, String> {
        let strategy = self.prepared.create();
        if !matches!(
            (&strategy, self.descriptor.family),
            (Strategy::Ctc(_), ModelFamily::Ctc) | (Strategy::Rnnt(_), ModelFamily::Rnnt)
        ) {
            return Err("factory family mismatch".into());
        }
        Ok(BoundStrategy {
            descriptor: self.descriptor.clone(),
            geometry: self.geometry,
            strategy,
        })
    }
}
pub struct BoundStrategy {
    descriptor: StrategyDescriptor,
    geometry: StrategyGeometry,
    strategy: Strategy,
}
fn tokens_valid(tokens: &[Token], g: StrategyGeometry, r: OutputRequest, frames: usize) -> bool {
    tokens.iter().all(|t| {
        t.id() < g.vocabulary
            && t.id() != g.blank
            && t.frame() < frames
            && (matches!(r.detail, ScoreDetail::None) || t.log_probability().is_some())
    }) && tokens.windows(2).all(|w| w[0].frame() <= w[1].frame())
}
pub fn validate_ctc(
    out: &CtcOutput,
    g: StrategyGeometry,
    r: OutputRequest,
    caps: StrategyCapabilities,
    frames: usize,
    policy: CtcSilencePolicy,
) -> Result<Option<Vec<bool>>, String> {
    if !tokens_valid(&out.tokens, g, r, frames)
        || out.tokens.windows(2).any(|w| w[0].frame() >= w[1].frame())
    {
        return Err("invalid tokens".into());
    }
    let labels = out.labels.as_ref();
    if r.labels != LabelRequest::None && labels.is_none() {
        return Err("missing labels".into());
    }
    let mut derived = None;
    if let Some(labels) = labels {
        if Some(labels.kind()) != caps.labels
            || labels.values().len() != frames
            || labels.values().iter().any(|x| *x >= g.vocabulary)
        {
            return Err("invalid labels".into());
        }
        let mut previous = None;
        let mut occurrences = Vec::new();
        for (frame, &id) in labels.values().iter().enumerate() {
            if id != g.blank && previous != Some(id) {
                occurrences.push((id, frame));
            }
            previous = Some(id);
        }
        if occurrences
            != out
                .tokens
                .iter()
                .map(|t| (t.id(), t.frame()))
                .collect::<Vec<_>>()
        {
            return Err("labels do not match token occurrences".into());
        }
        if caps.silence.is_some() {
            let expected = labels.values().iter().map(|&id| id == g.blank || matches!(policy, CtcSilencePolicy::BlankAndSpace { space_token } if id == space_token)).collect::<Vec<_>>();
            if out.silence.as_ref().is_some_and(|mask| *mask != expected) {
                return Err("silence mask differs from labels".into());
            }
            derived = Some(expected);
        }
    }
    if out.silence.is_some() && (caps.silence.is_none() || labels.is_none()) {
        return Err("unsupported silence mask".into());
    }
    if r.silence.is_some() && derived.is_none() {
        return Err("missing labels for silence".into());
    }
    Ok(derived)
}
pub fn validate_rnnt(
    out: &RnntOutput,
    g: StrategyGeometry,
    r: OutputRequest,
    frames: usize,
    max: usize,
) -> Result<Vec<bool>, String> {
    if r.labels != LabelRequest::None || !tokens_valid(&out.tokens, g, r, frames) {
        return Err("invalid rnnt tokens".into());
    }
    let mut counts = vec![0usize; frames];
    for t in &out.tokens {
        counts[t.frame()] += 1;
        if counts[t.frame()] > max {
            return Err("too many symbols".into());
        }
    }
    let derived = counts.iter().map(|n| *n == 0).collect::<Vec<_>>();
    if out.silence.as_ref().is_some_and(|mask| *mask != derived) {
        return Err("invalid rnnt silence".into());
    }
    Ok(derived)
}
impl BoundStrategy {
    #[cfg(test)]
    pub(crate) fn for_test(
        geometry: StrategyGeometry,
        capabilities: StrategyCapabilities,
        strategy: Box<dyn CtcStrategy>,
    ) -> Self {
        Self {
            descriptor: StrategyDescriptor {
                id: "test".into(),
                family: ModelFamily::Ctc,
                capabilities,
                parameters: BTreeMap::new(),
                legacy_mode: None,
            },
            geometry,
            strategy: Strategy::Ctc(strategy),
        }
    }
    pub fn descriptor(&self) -> &StrategyDescriptor {
        &self.descriptor
    }
    pub fn ctc(
        &mut self,
        mut input: CtcInput<'_>,
        output: OutputRequest,
    ) -> Result<CtcOutput, String> {
        self.descriptor.admit(output)?;
        let frames = input.rows().len();
        let policy = input.silence();
        if input.rows().width() != self.geometry.vocabulary
            || input.blank() != self.geometry.blank
            || input.detail() != output.detail
        {
            return Err("input differs from prepared geometry or detail".into());
        }
        let control = input.control().clone();
        input.requested_output = if output.silence.is_some() && output.labels == LabelRequest::None
        {
            OutputRequest {
                labels: LabelRequest::Any,
                ..output
            }
        } else {
            output
        };
        control.checkpoint()?;
        let mut out = match &mut self.strategy {
            Strategy::Ctc(s) => s.search(input)?,
            _ => return Err("strategy family mismatch".into()),
        };
        control.checkpoint()?;
        let derived = validate_ctc(
            &out,
            self.geometry,
            output,
            self.descriptor.capabilities,
            frames,
            policy,
        )?;
        if output.silence.is_some() && out.silence.is_none() {
            out.silence = derived;
        }
        control.checkpoint()?;
        Ok(out)
    }
    pub fn rnnt(
        &mut self,
        input: RnntInput<'_>,
        output: OutputRequest,
    ) -> Result<RnntOutput, String> {
        self.descriptor.admit(output)?;
        let meta = input.metadata();
        let frames = meta.frame_count;
        let max = meta.max_symbols_per_step;
        let control = meta.control.clone();
        if meta.vocabulary != self.geometry.vocabulary
            || meta.blank != self.geometry.blank
            || Some(max) != self.geometry.max_symbols_per_step
            || meta.detail != output.detail
        {
            return Err("input differs from prepared geometry or detail".into());
        }
        control.checkpoint()?;
        let mut out = match &mut self.strategy {
            Strategy::Rnnt(s) => s.search(input)?,
            _ => return Err("strategy family mismatch".into()),
        };
        control.checkpoint()?;
        if out.silence.is_some() && self.descriptor.capabilities.silence.is_none() {
            return Err("undeclared silence".into());
        }
        let mask = validate_rnnt(&out, self.geometry, output, frames, max)?;
        if output.silence.is_some() && out.silence.is_none() {
            out.silence = Some(mask);
        }
        control.checkpoint()?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn request_rejects_conflicts_and_duplicate_parameters() {
        assert!(DecodingRequest::resolve(Some("greedy"), Some("beam"), None, None, &[]).is_err());
        assert!(DecodingRequest::resolve(None, None, Some("2"), Some("3"), &[]).is_err());
        assert!(
            DecodingRequest::resolve(None, None, None, None, &["x=1".into(), "x=2".into()])
                .is_err()
        );
        assert!(
            DecodingRequest::resolve(Some("custom"), None, None, None, &["width=wide".into()])
                .is_ok()
        );
    }
    #[test]
    fn bound_ctc_exposes_admitted_silence_and_required_labels() -> Result<(), String> {
        struct TestStrategy;
        impl CtcStrategy for TestStrategy {
            fn search(&mut self, input: CtcInput<'_>) -> Result<CtcOutput, String> {
                let request = input.requested_output();
                if request.silence != Some(SilenceCapability::LegacyBlank)
                    || request.labels != LabelRequest::Any
                {
                    return Err("missing output request".into());
                }
                Ok(CtcOutput {
                    tokens: vec![],
                    silence: None,
                    labels: Some(FrameLabels::new(FrameLabelKind::GreedyArgmax, vec![0])),
                })
            }
        }
        let caps = StrategyCapabilities {
            token_scores: false,
            labels: Some(FrameLabelKind::GreedyArgmax),
            silence: Some(SilenceCapability::LegacyBlank),
        };
        let mut bound = BoundStrategy {
            descriptor: StrategyDescriptor {
                id: "test".into(),
                family: ModelFamily::Ctc,
                capabilities: caps,
                parameters: BTreeMap::new(),
                legacy_mode: None,
            },
            geometry: StrategyGeometry {
                vocabulary: 2,
                blank: 0,
                max_symbols_per_step: None,
            },
            strategy: Strategy::Ctc(Box::new(TestStrategy)),
        };
        let control = ExecutionControl::without_deadline();
        let values = [0.0, -1.0];
        let input = CtcInput::new(
            Rows::new(&values, 1, 2)?,
            0,
            CtcSilencePolicy::BlankOnly,
            ScoreDetail::None,
            &control,
        )?;
        assert_eq!(input.requested_output(), OutputRequest::plain());
        let output = bound.ctc(
            input,
            OutputRequest {
                silence: Some(SilenceCapability::LegacyBlank),
                ..OutputRequest::plain()
            },
        )?;
        assert_eq!(output.silence, Some(vec![true]));
        Ok(())
    }
    #[test]
    fn family_capabilities_preserve_label_and_silence_meaning() {
        let mut caps = StrategyCapabilities {
            token_scores: false,
            labels: Some(FrameLabelKind::CtcRepresentativePath),
            silence: Some(SilenceCapability::LegacyBlank),
        };
        assert!(validate_capabilities(ModelFamily::Ctc, caps).is_err());
        caps.silence = Some(SilenceCapability::RepresentativeAlignment);
        assert!(validate_capabilities(ModelFamily::Ctc, caps).is_ok());
        caps.labels = Some(FrameLabelKind::GreedyArgmax);
        assert!(validate_capabilities(ModelFamily::Ctc, caps).is_err());
        caps.labels = None;
        caps.silence = Some(SilenceCapability::TokenAbsence);
        assert!(validate_capabilities(ModelFamily::Rnnt, caps).is_ok());
        assert!(validate_capabilities(ModelFamily::Ctc, caps).is_err());
        caps.silence = Some(SilenceCapability::Unknown);
        assert!(validate_capabilities(ModelFamily::Rnnt, caps).is_err());
        assert!(validate_capabilities(ModelFamily::Ctc, caps).is_err());
    }
    #[test]
    fn output_admission_checks_requested_semantics() {
        let descriptor = StrategyDescriptor {
            id: "custom".into(),
            family: ModelFamily::Ctc,
            capabilities: StrategyCapabilities {
                token_scores: false,
                labels: Some(FrameLabelKind::GreedyArgmax),
                silence: Some(SilenceCapability::LegacyBlank),
            },
            parameters: BTreeMap::new(),
            legacy_mode: None,
        };
        assert!(descriptor.admit(OutputRequest::plain()).is_ok());
        assert!(
            descriptor
                .admit(OutputRequest {
                    detail: ScoreDetail::TokenLogProbabilities,
                    ..OutputRequest::plain()
                })
                .is_err()
        );
        assert!(
            descriptor
                .admit(OutputRequest {
                    labels: LabelRequest::Kind(FrameLabelKind::CtcRepresentativePath),
                    ..OutputRequest::plain()
                })
                .is_err()
        );
        assert!(
            descriptor
                .admit(OutputRequest {
                    silence: Some(SilenceCapability::TokenAbsence),
                    ..OutputRequest::plain()
                })
                .is_err()
        );
    }
    #[test]
    fn emitted_labels_and_masks_must_match_tokens() {
        let g = StrategyGeometry {
            vocabulary: 3,
            blank: 0,
            max_symbols_per_step: None,
        };
        let caps = StrategyCapabilities {
            token_scores: true,
            labels: Some(FrameLabelKind::GreedyArgmax),
            silence: Some(SilenceCapability::LegacyBlank),
        };
        let request = OutputRequest {
            detail: ScoreDetail::None,
            labels: LabelRequest::Any,
            silence: Some(SilenceCapability::LegacyBlank),
        };
        let out = CtcOutput {
            tokens: vec![Token::new(1, 1)],
            labels: Some(FrameLabels::new(
                FrameLabelKind::GreedyArgmax,
                vec![0, 1, 1],
            )),
            silence: None,
        };
        assert_eq!(
            validate_ctc(&out, g, request, caps, 3, CtcSilencePolicy::BlankOnly),
            Ok(Some(vec![true, false, false]))
        );
        let wrong = CtcOutput {
            silence: Some(vec![true, true, false]),
            ..out
        };
        assert!(validate_ctc(&wrong, g, request, caps, 3, CtcSilencePolicy::BlankOnly).is_err());
    }
}

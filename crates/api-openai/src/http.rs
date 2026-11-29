// SPDX-License-Identifier: LGPL-3.0-or-later
// Copyright (C) 2026 Yuriy Krasilnikov
// Copyright (C) 2026 Deeray Ltd.
//
// This file is part of GigaAM v3 Runtime, free software distributed under
// the terms of the GNU Lesser General Public License, either version 3 of the
// License, or (at your option) any later version. See COPYING.LESSER and COPYING
// for the full terms. There is NO WARRANTY, to the extent permitted by law.

//! OpenAI batch HTTP routes and multipart adaptation.

use crate::openai::{ApiError, Input, MultipartField};
use axum::{
    Router,
    extract::{Request, State},
    http::{StatusCode, header::CONTENT_TYPE},
    response::Response,
    routing::{get, post},
};
use gigaam_service_host::{
    AdmissionRefusal,
    batch::{
        AdmittedWorkResult, BatchModel, BatchRequest, BatchService, TranscribeError, UploadError,
        UploadReservation,
    },
    wire::{RequestId, json_ok, with_request_id},
};
use gigaam_transcription::{BatchChannelPolicy, TurnGap};
use std::time::Instant;

pub(crate) fn routes(state: BatchService) -> Router {
    Router::new()
        .route("/v1/audio/transcriptions", post(openai_transcribe))
        .route("/v1/models", get(openai_models))
        .with_state(state)
}

fn complete_early_response(
    state: &BatchService,
    id: &RequestId,
    started: Instant,
    response: Response,
) -> Response {
    state.record_access(id.text(), response.status().as_u16(), started, 0, "unknown");
    with_request_id(response, id)
}

async fn openai_models(State(state): State<BatchService>) -> Response {
    use gigaam_service_host::wire::json::{Json, obj};
    let variant = state.variant();
    let mut names = vec![variant.as_str()];
    match variant.family() {
        gigaam_model_package::ModelFamily::Ctc => names.extend(["gigaam-v3", "gigaam-v3-ctc"]),
        gigaam_model_package::ModelFamily::Rnnt => names.push("gigaam-v3-rnnt"),
    }
    let data = names
        .into_iter()
        .map(|id| {
            obj(vec![
                ("id", Json::str(id)),
                ("object", Json::str("model")),
                ("created", Json::Int(0)),
                ("owned_by", Json::str("local")),
            ])
        })
        .collect();
    json_ok(
        obj(vec![
            ("object", Json::str("list")),
            ("data", Json::Array(data)),
        ])
        .to_string(),
    )
}

pub(super) async fn parse_openai_multipart(
    state: &BatchService,
    request: Request,
    reader: UploadReservation,
) -> Result<Input, ApiError> {
    let boundary = request
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| multra::parse_boundary(value).ok())
        .ok_or_else(|| ApiError::bad("Invalid `multipart/form-data` request", None))?;
    let limit = u64::try_from(state.upload_limit_bytes()).map_err(|_| {
        ApiError::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            "upload limit is not supported",
            None,
        )
    })?;
    let constraints = multra::Constraints::new().size_limit(
        multra::SizeLimit::new()
            .whole_stream(limit)
            .headers(limit)
            .preamble(limit)
            .boundary_padding(limit),
    );
    let mut multipart = multra::Multipart::try_with_constraints(
        request.into_body().into_data_stream(),
        boundary,
        constraints,
    )
    .map_err(openai_multipart_error)?;
    let mut fields = Vec::new();
    while let Some(mut field) = multipart
        .next_field()
        .await
        .map_err(openai_multipart_error)?
    {
        if fields.len() >= 16 {
            return Err(crate::openai::ApiError::bad(
                "too many multipart fields",
                None,
            ));
        }
        let name = field
            .name()
            .ok_or_else(|| crate::openai::ApiError::bad("field name is required", None))?
            .to_owned();
        if name == "file" {
            let filename = field.file_name().map(str::to_owned);
            let mut upload = None;
            while let Some(chunk) = field.chunk().await.map_err(openai_multipart_error)? {
                if chunk.is_empty() {
                    continue;
                }
                let scratch = match upload.take() {
                    Some(scratch) => scratch,
                    None => state.start_upload(&reader).map_err(openai_upload_error)?,
                };
                upload = Some(scratch.append(chunk).await.map_err(openai_upload_error)?);
            }
            let audio = match upload {
                Some(upload) => upload.into(),
                None => Vec::new().into(),
            };
            fields.push(MultipartField::File { filename, audio });
        } else {
            let mut bytes = Vec::new();
            while let Some(chunk) = field.chunk().await.map_err(openai_multipart_error)? {
                if chunk.len() > 16 * 1024 - bytes.len() {
                    return Err(ApiError::bad("multipart text field exceeds 16 KiB", None));
                }
                bytes.extend_from_slice(&chunk);
            }
            fields.push(MultipartField::Text { name, bytes });
        }
    }
    crate::openai::parse_fields_for_variant(fields, state.variant())
}

fn openai_multipart_error(error: multra::Error) -> ApiError {
    let status = match &error {
        multra::Error::StreamSizeExceeded { .. } => StatusCode::PAYLOAD_TOO_LARGE,
        multra::Error::StreamReadFailed(_) | multra::Error::LockFailure => {
            StatusCode::INTERNAL_SERVER_ERROR
        }
        _ => StatusCode::BAD_REQUEST,
    };
    ApiError::new(status, error.to_string(), None)
}

fn openai_upload_error(_: std::io::Error) -> ApiError {
    ApiError::new(
        StatusCode::SERVICE_UNAVAILABLE,
        "upload storage unavailable",
        None,
    )
}

pub(super) async fn openai_transcribe(
    State(state): State<BatchService>,
    request: Request,
) -> Response {
    state.record_request();
    let started = Instant::now();
    let request_id = match RequestId::from_headers(request.headers()) {
        Ok(id) => id,
        Err(error) => {
            state.record_error();
            return crate::openai::ApiError::bad(error, None).response();
        }
    };
    let (input, reader) = match state
        .read_upload(|reader| parse_openai_multipart(&state, request, reader))
        .await
    {
        Ok(input) => input,
        Err(UploadError::Refused(refusal)) => {
            state.record_refusal(refusal);
            return complete_early_response(&state, &request_id, started, openai_refusal(refusal));
        }
        Err(UploadError::Parse(error)) => {
            state.record_error();
            return complete_early_response(&state, &request_id, started, error.response());
        }
        Err(UploadError::TimedOut) => {
            state.record_timeout();
            return complete_early_response(
                &state,
                &request_id,
                started,
                crate::openai::ApiError::new(StatusCode::REQUEST_TIMEOUT, "upload timeout", None)
                    .response(),
            );
        }
    };
    if let Err(error) = state.admit_scores(input.segment) {
        state.record_error();
        return complete_early_response(
            &state,
            &request_id,
            started,
            crate::openai::ApiError::bad(error, None).response(),
        );
    }
    let bytes = input.audio.len();
    let model = match input.engine {
        crate::openai::Engine::Ctc => "ctc",
        crate::openai::Engine::Rnnt => "rnnt",
    };
    let mut reader = Some(reader);
    let admission = match state.admit(&mut reader) {
        Ok(admission) => admission,
        Err(refusal) => {
            drop(input);
            drop(reader);
            state.record_refusal(refusal);
            return complete_early_response(&state, &request_id, started, openai_refusal(refusal));
        }
    };
    let gap = TurnGap::new(1.0).expect("one second is a valid OpenAI segment grouping gap");
    let request = BatchRequest {
        model: match input.engine {
            crate::openai::Engine::Ctc => BatchModel::Ctc,
            crate::openai::Engine::Rnnt => BatchModel::Rnnt,
        },
        extension: input.extension.clone(),
        audio: input.audio,
        channel_policy: BatchChannelPolicy::single_output(),
        turn_gap: gap,
        vad: input.vad,
        scored: input.segment,
        downmix: true,
    };
    let format = input.format;
    let result = state
        .execute_file(
            admission,
            request_id.text().to_owned(),
            started,
            request,
            move |mut result, mut writer| {
                let duration = result.duration;
                let (_, words) = result.replay();
                crate::openai_response::write_stored(
                    words,
                    crate::openai_response::StoredProjectionInput {
                        duration,
                        format,
                        word: input.word,
                        segment: input.segment,
                        gap,
                    },
                    &mut writer,
                )
            },
        )
        .await;
    let response = match result {
        AdmittedWorkResult::Completed(Ok(file)) => {
            let length = file.len();
            Response::builder()
                .header(axum::http::header::CONTENT_TYPE, format.content_type())
                .header(axum::http::header::CONTENT_LENGTH, length)
                .body(file.into_body())
                .expect("static response headers are valid")
        }
        AdmittedWorkResult::Refused(refusal) => {
            state.record_refusal(refusal);
            openai_refusal(refusal)
        }
        AdmittedWorkResult::Completed(Err(error)) => {
            state.record_error();
            let (status, message) = match error {
                TranscribeError::BadRequest(message)
                | TranscribeError::UnsupportedCapability(message) => {
                    (StatusCode::BAD_REQUEST, message)
                }
                TranscribeError::Unavailable(message) => (StatusCode::SERVICE_UNAVAILABLE, message),
            };
            crate::openai::ApiError::new(status, message, None).response()
        }
        AdmittedWorkResult::WorkerFailure => {
            state.record_error();
            crate::openai::ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "internal worker error",
                None,
            )
            .response()
        }
        AdmittedWorkResult::TimedOut => {
            state.record_timeout();
            crate::openai::ApiError::new(StatusCode::GATEWAY_TIMEOUT, "processing timeout", None)
                .response()
        }
    };
    state.record_access(
        request_id.text(),
        response.status().as_u16(),
        started,
        bytes,
        model,
    );
    with_request_id(response, &request_id)
}

fn openai_refusal(refusal: AdmissionRefusal) -> Response {
    let message = match refusal {
        AdmissionRefusal::Overloaded => "service overloaded, retry later",
        AdmissionRefusal::Draining => "draining",
    };
    crate::openai::ApiError::new(StatusCode::SERVICE_UNAVAILABLE, message, None).response()
}

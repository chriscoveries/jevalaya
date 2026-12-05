//! Local Ollaya client using the shared System One wire transport.
//! Kept separate from the routing trait until explicit Ollaya routing and
//! parity tests land. It must never be reported as the paid Jev backend.

use std::net::SocketAddr;
use std::time::Duration;

use jevalaya_router_core::{BackendError, BackendResult, Checkpoint, PredictRequest};
use serde_json::{Map, Value};

use super::SystemOneTransport;

/// One loopback Ollaya daemon. Remote endpoints are deliberately excluded
/// from the first migration step. No proxy, redirects or implicit retries.
pub struct OllayaClient {
    transport: SystemOneTransport,
}

impl OllayaClient {
    pub fn new(
        address: SocketAddr,
        timeout: Duration,
        api_key: Option<String>,
    ) -> Result<Self, BackendError> {
        if !address.ip().is_loopback() || address.port() == 0 {
            return Err(BackendError::Unavailable("Ollaya requires a loopback address and nonzero port".into()));
        }
        let api_key = api_key.unwrap_or_else(|| "local".into());
        if api_key.is_empty() {
            return Err(BackendError::MissingCredential("OLLAYA_API_KEY".into()));
        }
        let client = reqwest::Client::builder()
            .timeout(timeout)
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|_| BackendError::Transport("Ollaya client build failed".into()))?;
        Ok(Self {
            transport: SystemOneTransport {
                endpoint: format!("http://{address}/v1/systemone"),
                api_key,
                client,
                request_timeout: timeout,
                max_attempts: 1,
                backoff: Vec::new(),
            },
        })
    }

    /// Preserve Jevalaya checkpoint selection instead of invoking Ollaya's
    /// language router again. The daemon must already have the model pulled.
    pub fn model_for_checkpoint(checkpoint: Checkpoint) -> &'static str {
        match checkpoint {
            Checkpoint::English => "laya:en",
            Checkpoint::Multilingual => "laya:multilingual",
            Checkpoint::TypedDecisions => "laya:typed-decisions",
        }
    }

    pub async fn predict(&self, request: &PredictRequest) -> Result<BackendResult, BackendError> {
        self.predict_model(
            Self::model_for_checkpoint(request.checkpoint),
            &request.state,
            &request.questions,
        ).await
    }

    /// Explicit model calls support future calibrated escalation experiments.
    /// Use the strict System One route: Ollaya refuses truncated states here
    /// instead of silently answering a shortened input.
    pub async fn predict_model(
        &self,
        model: &str,
        state: &Value,
        questions: &Map<String, Value>,
    ) -> Result<BackendResult, BackendError> {
        if model.trim().is_empty() {
            return Err(BackendError::Unavailable("Ollaya model must be explicit".into()));
        }
        let result = self.transport.predict(model, state, questions, true).await?;
        // The shared validator already checks choice distributions. Reject
        // missing/invalid scalar fields for the other two decision shapes.
        for (id, question) in questions {
            let answer = &result.answers[id];
            let expected = question.get("type").and_then(Value::as_str);
            if answer.get("type").and_then(Value::as_str) != expected {
                return Err(BackendError::InvalidResponse("Ollaya answer type mismatch".into()));
            }
            let unit_interval = |field: &str| {
                answer.get(field).and_then(Value::as_f64)
                    .is_some_and(|p| p.is_finite() && (0.0..=1.0).contains(&p))
            };
            match expected {
                Some("noul") if !unit_interval("noul") => {
                    return Err(BackendError::InvalidResponse("invalid Ollaya noul probability".into()));
                }
                Some("score") => {
                    let levels = question.get("criteria").and_then(Value::as_array)
                        .map(Vec::len).filter(|n| *n >= 2)
                        .ok_or_else(|| BackendError::InvalidResponse("invalid score criteria".into()))?;
                    let score_valid = answer.get("score").and_then(Value::as_f64)
                        .is_some_and(|s| s.is_finite() && (0.0..=(levels - 1) as f64).contains(&s));
                    if !score_valid || !unit_interval("confidence") {
                        return Err(BackendError::InvalidResponse("invalid Ollaya score".into()));
                    }
                }
                _ => {}
            }
        }
        Ok(result)
    }
}

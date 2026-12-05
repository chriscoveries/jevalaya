//! Live smoke test against a separately installed Ollaya daemon.
use std::{net::SocketAddr, time::Duration};
use jevalaya_backend_jev::OllayaClient;
use serde_json::json;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let address: SocketAddr = std::env::var("OLLAYA_ADDR")
        .unwrap_or_else(|_| "127.0.0.1:11435".into()).parse()?;
    let model = std::env::args().nth(1).unwrap_or_else(|| "laya:en".into());
    let key = std::env::var("OLLAYA_API_KEY").ok();
    let client = OllayaClient::new(address, Duration::from_secs(30), key)?;
    let questions = json!({
        "topic": {"type": "choice", "instructions": "What is the topic?", "criteria": ["billing", "shipping"]},
        "urgent": {"type": "noul", "instructions": "Is the customer requesting an urgent response?"},
        "severity": {"type": "score", "instructions": "How severe is the issue?", "criteria": ["minor", "moderate", "severe"]}
    });
    let answer = client.predict_model(
        &model,
        &json!("My invoice was charged twice; please refund the extra charge today."),
        questions.as_object().expect("static question object"),
    ).await?;
    println!("{}", serde_json::to_string_pretty(&json!({
        "model": answer.model, "answers": answer.answers, "usage": answer.usage,
        "latency_ms": answer.latency_ms
    }))?);
    Ok(())
}

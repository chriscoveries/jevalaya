# Ollaya migration: stage 1

Tracking issue: [#1](https://github.com/chriscoveries/jevalaya/issues/1).

Ollaya is the intended general-purpose inference runtime. Keep the native ANE adapter and the
existing public API. The HTTP client is intentionally a separate local transport consumer for now:
no public routing or paid Jev fallback is changed in this stage. No Python or new Cargo
dependencies are required to run the contract smoke example.

## Local smoke

Install the Apple Silicon MLX Ollaya distribution from its
[releases](https://github.com/ollaya-dev/ollaya/releases). Record the version, device and model digest.
With its daemon bound to loopback, run:

```sh
ollaya serve
# In another terminal:
ollaya pull laya:en
ollaya pull laya:multilingual
ollaya pull laya:typed-decisions
cargo test --locked -p jevalaya-backend-jev
cargo run --locked -p jevalaya-backend-jev --example ollaya_smoke -- laya:en
cargo run --locked -p jevalaya-backend-jev --example ollaya_smoke -- laya:multilingual
cargo run --locked -p jevalaya-backend-jev --example ollaya_smoke -- laya:typed-decisions
```

The smoke client accepts a loopback socket address in `OLLAYA_ADDR` (default
`127.0.0.1:11435`) and the optional `OLLAYA_API_KEY` from the environment.
It never reads the TypeSafe key, uses a proxy, follows a redirect, pulls models or calls Jev.
It sends choice, noul and score questions through the strict `/v1/systemone` endpoint
and prints the reported serving model, answers, token usage and measured round-trip time.
The fixture is synthetic; do not use confidential state in logs.

## Before production routing

- Compile and run existing Jev tests plus the local client tests.
- Run real Ollaya smoke and compare decisions/probabilities against old MLX on the Mac.
- Measure actual device, memory, latency and calibration separately.
- Preserve strict truncation refusal and explicit model selection.
- Add an explicit Ollaya backend kind/receipt and honest readiness; never report it as Jev or
  guarantee MLX when Ollaya can use other devices.
- Then remove PyO3 and Python after migration; keep rollback until parity is established.

Upstream contract: [Ollaya API](https://github.com/ollaya-dev/ollaya/blob/main/docs/api.md).

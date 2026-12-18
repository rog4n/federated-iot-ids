# Federated IoT Intrusion Detection System

A prototype federated anomaly detection system for network-edge environments, combining zero-dependency C-based traffic analysis with Python-based model aggregation.

## Overview

This project explores distributed network anomaly detection in which edge clients build local statistical models from live network traffic and exchange model parameters with a central aggregation server.

The focus is maintaining stable, continual adaptation to evolving network behavior without routinely transferring raw packet captures to the aggregation server.

## Architecture

- **Edge client (C):** Passively captures IPv4 TCP/UDP traffic via `libpcap`, tracks up to `64` concurrent flows (`OBS_MAX_PACKETS = 20` or `OBS_MAX_US = 100 ms` windows; `1 s` idle timeout), extracts 10 flow-level features, and scores observations via Cholesky-based Mahalanobis distance.
- **Local model training (Safe Bootstrap):** Learns z-score normalization parameters and a regularized 10D Gaussian model (`Σ + 1e-2·I`) from `256` operator-verified safe windows, then calibrates the initial detection threshold on `128` held-out safe windows using Weibull $P_{99}$ quantile estimation.
- **Continual adaptation:** Maintains a rolling `256`-window FIFO (`128` oldest for Gaussian estimation, `128` newest for held-out threshold calibration). Every `64` newly admitted windows, the client EMA-blends (`α = 0.25`) the new `mean`, `cov`, and `threshold` with the current model (`0.75 × old + 0.25 × new`) and recomputes the Cholesky factor. Detection is decoupled from learning via a dynamic soft admission band (`score ≤ 2.0 × threshold`) to prevent tail-censoring drift.
- **Federation server (Python):** Receives client model parameters over TCP, converts locally normalized models into a common feature space, aggregates their statistical parameters, and returns a global model.
- **Model persistence:** Serializes local models in a versioned binary format (`AIDSLM01`, v1) for reuse across detection and federation sessions.

## Technical Stack

- C (`libpcap`, `libm`, POSIX sockets)
- Python / NumPy
- Multivariate statistics and linear algebra (Welford's online covariance, Cholesky decomposition, Mahalanobis distance, Weibull plotting-position quantiles)

## Current Capabilities

- Passive IPv4 TCP/UDP flow tracking and bidirectional canonicalization
- Ten-dimensional flow feature representation (`sbytes`, `smean`, `sload`, `dbytes`, `ct_state_ttl`, `rate`, `dmean`, `dttl`, `dinpkt`, `proto`)
- Mahalanobis-distance anomaly scoring with diagonal Tikhonov regularization (`1e-2`)
- Safe-traffic bootstrap (`256` train / `128` validate) and Weibull $P_{99}$ threshold calibration
- Stabilized continual adaptation (EMA blending, soft-band admission, rolling `256`-window FIFO)
- Static vs. adaptive runtime toggle (`capture <iface> [model_file] [0]` disables learning)
- End-of-capture flow table flushing for accurate evaluation accounting
- Binary model persistence (`364` bytes on disk: `16`-byte header + `87` floats) and `.npy`-framed TCP parameter exchange (`87` floats / `348`-byte payload)

## Current Status

This project is an experimental prototype. Detection performance has been evaluated on controlled live loopback (`lo0`) traffic; adversarial robustness, multi-host federation, and real-world network traffic require systematic testing.

The current server configuration binds to the loopback interface and expects two clients. Multi-host deployment requires additional networking configuration and testing.

### Usage Modes

```text
bootstrap <interface> [model_file]       # Train & calibrate initial model on verified-safe traffic
capture   <interface> [model_file] [0]   # Run detection (append 0 to disable continual learning)
federate  [model_file]                   # Exchange local model with aggregation server
```

## Evaluation

Controlled live loopback (`lo0`) benchmarks were run after a `256`-window safe bootstrap and `128`-window held-out validation phase ($P_{99}$ calibration). Mixed traffic consisted of benign HTTP request/response flows alongside two synthetic attack classes: asymmetric TCP data exfiltration bursts and periodic UDP C2 beacons (tagged on port `9999` strictly for ground-truth metric accounting and isolating the soft admission band during testing).

### 5,000-Flow Stationary Benchmark (80% Benign / 20% Attack)

Workload sequence: `2,000` benign → `500` TCP exfiltration → `2,000` benign → `500` UDP C2 beacon (`4,000` benign / `1,000` attack total; ~57–59 continual adaptation rebuilds over the adaptive runs).

| Configuration | TP | FP | TN | FN | Precision | Recall | F1-Score | FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Adaptive — Before Fix** (right-censored FIFO + `floorf`, EMA `α = 0.25`) | 999 | 954 | 3,046 | 0 | 0.5115 | 1.0000 | 0.6768 | 23.85% |
| **Static Baseline** (frozen bootstrap, learning disabled) | 998 | 103 | 3,897 | 0 | 0.9064 | 1.0000 | 0.9509 | 2.57% |
| **Adaptive — After Fix** (soft-band `2.0×` + Weibull $P_{99}$, EMA `α = 0.25`) | **1,000** | **101** | **3,899** | **0** | **0.9083** | **1.0000** | **0.9519** | **2.53%** |

Decoupling FIFO admission from detection and switching to Weibull $P_{99}$ interpolation reduced adaptive false positives by **89.4%** (`954 → 101`), raised F1 from `0.6768` to `0.9519`, and brought continual adaptation in line with the frozen static baseline (`2.53%` vs. `2.57%` FPR) on stationary traffic.

### Prior 1,300-Flow Adaptation Ablation (800 Benign / 500 Attack)

Earlier ablation runs isolated the impact of FIFO sample size (`128` vs. `256`) and EMA blending versus hard covariance resets (note: higher attack share yields higher Precision than the 80/20 split above):

| Configuration | TP | FP | TN | FN | Precision | Recall | F1-Score | FPR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Adaptive — Hard Reset** (`128`-window FIFO, `64` train/cal, every `32`) | 499 | 115 | 685 | 0 | 0.8127 | 1.0000 | 0.8967 | 14.37% |
| **Adaptive — EMA `α = 0.25`** (`256`-window FIFO, `128` train/cal, every `64`, right-censored) | 500 | 25 | 775 | 0 | 0.9524 | 1.0000 | 0.9756 | 3.12% |
| **Static Baseline** (frozen bootstrap, learning disabled) | 500 | 14 | 786 | 0 | 0.9728 | 1.0000 | 0.9862 | 1.75% |

*(Note: Occasional 1–2 flow discrepancies in attack counts—e.g., `998/1,000` or `499/500`—arise from silent early exits on `window_packets < 2` or `duration_us == 0`, transient loopback capture drops during console logging, or ephemeral port reuse within `FLOW_IDLE_US`.)*

### Key Implementation Findings

- **Tail-Censoring Ratchet:** When `fifo_push()` admits only windows scoring `≤ threshold`, the upper benign tail is stripped before recalibration. Each rebuild narrows the estimated covariance and pulls the threshold downward—barely noticeable over ~8 rebuilds (`3.12%` FPR on `800` benign flows), but compounding to `23.85%` FPR over ~50+ rebuilds on `4,000` benign flows.
- **Soft Admission Band (`2.0 × threshold`):** Decoupling flagging from learning—still issuing `[DROP DECISION]` above `threshold` while admitting windows up to `2.0 × threshold` into the FIFO—preserves the upper tail so the model and threshold can adjust both upward and downward with normal traffic.
- **Weibull Quantile Calibration:** `floorf(q × (n - 1))` at `n = 128`, `q = 0.99` picks the `126`th smallest score (`E[F] = 126/129 ≈ 0.9767`, ~`2.33%` expected FPR even on uncensored data). Using the Weibull plotting position `pos = q × (n + 1) - 1` with linear interpolation targets `0.9900` expected out-of-sample coverage.
- **Sample-to-Parameter Ratio & EMA Blending:** Estimating a 10D symmetric covariance matrix (`55` unique terms) from `64` windows yields only `~1.16` windows per parameter. Doubling the FIFO to `256` (`128` train / `128` cal, `~2.33` windows per parameter) and EMA-blending (`0.75 × old + 0.25 × new`) reduced 1,300-flow adaptive FPR from `14.37%` to `3.12%`.
- **Loopback Deduplication & Flow Lifecycle:** Deduplicating identical consecutive packets (matching `ts_us`, `ip_id`, `tcp_seq`, and 4-tuple) avoids zero-delta rate spikes on loopback interfaces. Immediate eviction on bidirectional TCP `FIN`/`RST` prevents flow-table saturation (`MAX_FLOWS = 64`), and flushing active flows on exit recovers trailing short-lived UDP flows.
- **Covariance Conditioning:** Diagonal Tikhonov regularization (`Σ + 1e-2·I`) stabilizes Cholesky decomposition when baseline traffic contains low-variance protocol or TTL features.

## Security and Privacy Considerations

- **Passive Detection vs. Active Blocking:** `libpcap` only reads packet copies from the OS. `[DROP DECISION]` flags the flow internally without removing packets from the network path; real blocking requires kernel integration (e.g., `pf` tables on macOS, or `nftables`/NFQUEUE and eBPF/XDP on Linux).
- **Soft-Band Poisoning Risk:** In synthetic benchmarks, `ATTACK_MARKER_PORT = 9999` prevents labeled attacks from entering the `(threshold, 2.0 × threshold]` band. In unlabeled production traffic, admitting borderline flagged flows requires defenses such as rolling anomaly-rate spike gating or delayed confirmation to limit poisoning from low-and-slow attacks.
- **Model Exchange & Hardening:** Avoiding routine raw-capture uploads does not guarantee privacy or prevent information leakage. Authentication, transport encryption, malicious-client defenses, and deployment hardening are required before any non-experimental use.

## Planned Evaluation & Next Steps

- **Concept-drift benchmarks:** Shift benign HTTP payload sizes mid-stream (e.g., `64–512 B` → `2–4 KB`) to measure upward threshold adaptation and recovery versus a frozen static baseline.
- **Active enforcement prototype:** Integrate `[DROP DECISION]` with macOS `pf` tables (and evaluate `nftables`/NFQUEUE or eBPF/XDP on Linux).
- **Multi-client federated rounds & public datasets:** Evaluate accuracy and robustness across multi-client runs and public PCAP replays (e.g., UNSW-NB15).
- **Sensitivity & resource profiling:** Sweep threshold quantiles, window sizes, and `ADAPT_ADMIT_MULT`; benchmark CPU and memory usage on constrained edge hardware.
- **Communication overhead tracking:** Measure round-trip costs across the `87`-float (`348`-byte) payload plus `.npy` and TCP framing.

## Disclaimer

This repository is intended for research, learning, and authorized network-security testing. It is not a substitute for a validated production intrusion detection or prevention system.

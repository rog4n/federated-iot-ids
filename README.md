# Federated IoT Intrusion Detection System

A prototype federated anomaly detection system for network-edge environments, combining C-based traffic analysis with Python-based model aggregation.

## Overview

This project explores distributed network anomaly detection in which edge clients build local statistical models from network traffic and exchange model parameters with a central aggregation server.

The goal is to investigate continual adaptation to changing network behavior while avoiding the routine transfer of raw traffic to the aggregation server.

## Architecture

- **Edge client (C):** Captures IPv4 TCP/UDP traffic using libpcap, extracts flow-level features, and evaluates observations using Mahalanobis distance.
- **Local model training:** Learns normalization parameters and a Gaussian anomaly model from operator-verified safe traffic.
- **Continual adaptation:** Rebuilds local model statistics from a rolling FIFO of observations classified as normal and recalibrates the detection threshold.
- **Federation server (Python):** Receives client model parameters, converts locally normalized models into a common feature space, aggregates their statistical parameters, and returns a global model.
- **Model persistence:** Saves local models for subsequent detection and federation sessions.

## Technical Stack

- C
- Python
- NumPy
- TCP sockets
- libpcap
- Multivariate statistics and linear algebra

## Current Capabilities

- IPv4 TCP/UDP flow observation
- Ten-dimensional flow feature representation
- Mahalanobis-distance anomaly scoring
- Safe-traffic bootstrap and threshold calibration
- Continual local model adaptation
- Statistical model aggregation across clients
- Binary model persistence and parameter exchange

## Current Status

This project is an experimental prototype. Detection quality, false-positive rates, robustness to adversarial traffic, and performance under realistic network conditions require systematic evaluation.

The current server configuration binds to the loopback interface and expects two clients. Multi-host deployment requires additional networking configuration and testing.

## Preliminary Evaluation

Initial live loopback (`lo0`) testing was conducted using a 256-window safe bootstrap phase and a 128-window held-out validation phase ($P_{99}$ threshold calibration), followed by a mixed evaluation workload of 80 benign HTTP request/response windows and 50 synthetic anomalous windows (asymmetric data exfiltration bursts and periodic C2 beacons)[cite: 2, 3].

| Metric | Value | Notes |
| :--- | :--- | :--- |
| **True Positives (TP)** | 50 | Anomalous flows flagged (`50/50`) |
| **False Positives (FP)** | 8 | Benign HTTP flows flagged (`8/80`) |
| **True Negatives (TN)** | 72 | Benign HTTP flows allowed (`72/80`) |
| **False Negatives (FN)** | 0 | Missed anomalous flows (`0/50`) |
| **Precision** | 0.8621 | `TP / (TP + FP)` |
| **Recall** | 1.0000 | `TP / (TP + FN)` |
| **F1-Score** | 0.9259 | Harmonic mean of precision and recall |
| **False Positive Rate (FPR)** | 0.1000 | 10.00% false alarm rate across benign test windows[cite: 3] |

### Key Implementation Findings

- **Loopback Deduplication:** Live capture on loopback interfaces observes duplicate packet passes with identical timestamps and 4-tuples; deduplicating immediate identical packets prevents zero-delta inter-arrival artifacts and artificial rate inflation.
- **Connection Lifecycle Eviction:** Evicting flows immediately upon bidirectional TCP `FIN` or `RST` prevents flow-table saturation (`MAX_FLOWS = 64`) and premature evaluation of truncated connections under high connection churn[cite: 2].
- **Covariance Conditioning:** Applying diagonal Tikhonov regularization ($\Sigma + \lambda I$) stabilizes Cholesky decomposition when low-variance protocol or TTL features occur in local baseline traffic[cite: 2].

## Security and Privacy Considerations

The federation protocol exchanges model parameters rather than routinely uploading raw packet captures[cite: 2]. However, model exchange alone does not guarantee privacy or prevent information leakage.

The current prototype should not be considered production-ready network protection. Authentication, transport security, malicious-client defenses, and deployment hardening require further work.

## Planned Evaluation

- Detection performance across multi-client federated rounds and public benchmark replays (e.g., UNSW-NB15 PCAPs)
- False-positive and false-negative sensitivity across threshold quantiles and window sizes
- Adaptation stability under shifting benign traffic distributions
- Communication overhead per federation round (`89` floats / `356` bytes payload plus `.npy` framing)[cite: 2]
- CPU and memory footprint on constrained edge targets
- Comparison against non-federated local-only baselines

## Disclaimer

This repository is intended for research, learning, and authorized network-security testing. It is not a substitute for a validated production intrusion detection or prevention system.

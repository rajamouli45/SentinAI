# SentinAI: Real-Time Card Fraud Detection & Risk Operations Console

SentinAI is an end-to-end, real-time **card payment fraud detection pipeline and fintech risk operations console** modeled after modern payment risk platforms such as Stripe Radar. It combines leakage-free streaming feature engineering, bipartite entity-graph analysis, ensemble machine learning (Isolation Forest + LightGBM with SHAP attribution), deterministic policy guardrails, and an automated LangGraph investigation agent behind a FastAPI backend and a Next.js operations dashboard.

---

## 🌐 Live Links (Local Development)

When running the backend and dashboard locally:

- **Risk Operations Dashboard (Web UI):** http://localhost:3000
- **FastAPI Backend Health Check:** http://127.0.0.1:8000/api/v1/health
- **Interactive API Docs (Swagger UI):** http://127.0.0.1:8000/docs

> **Note:** If you deploy the frontend (e.g., Vercel) and backend (e.g., Render / Railway / Fly.io), set `NEXT_PUBLIC_API_URL` on the frontend to your deployed API URL and replace the URLs above with your public production link.

---

## 🎯 Use Cases

- **Real-Time Transaction Screening:** Score incoming card payment events in milliseconds and enforce canonical risk actions (`ALLOW`, `MONITOR`, `STEP_UP_AUTH`, `TEMPORARY_HOLD`).
- **Fraud Ring & Shared-Infrastructure Detection:** Uncover coordinated abuse across customers sharing devices, IP addresses, or card fingerprints using a rolling NetworkX bipartite graph.
- **Explainable Risk Operations:** Surface triggered heuristic rules, LightGBM SHAP feature drivers, counterfactual safety targets, and customer behavioral baselines instead of opaque scores.
- **Automated AI Case Triage:** Run a LangGraph investigation workflow to synthesize graph topology, SHAP explanations, model consensus, and a recommended analyst playbook.
- **Cost-Calibrated Policy Tuning:** Balance fraud chargeback exposure (false negatives) against customer friction / manual review costs (false positives at ₹150 per review) using cost-sensitivity analysis and live what-if policy simulation.

---

## 🚀 Key Architectural Pillars

SentinAI merges four independent detection signals into a unified `0–100` composite risk score via `RiskAggregator`:

1. **Stateful Streaming Feature Extractor (`features/extractor.py`):**
   Computes strictly chronological, leakage-free velocity and behavioral features (1m / 5m / 1h transaction counts, device/IP sharing counts, ticket-size deviation, transaction intervals, and 1-hour city changes) before committing event state.
2. **NetworkX Entity Graph Engine (`detection/graph.py` — 30% weight):**
   Maintains a 1-hour sliding-window bipartite graph linking `customer_id`, `device_id`, `ip_hash`, and `fingerprint_hash` to measure connected accounts and shared infrastructure.
3. **Rule Engine & Pattern Classifier (`detection/rules.py` — 20% weight):**
   Evaluates tiered velocity, shared-device, shared-IP, high-ticket, and geo-anomaly rules with per-rule point attribution (`evaluate_detailed`) and automatic risk typology classification (`coordinated_abuse_ring`, `fingerprint_reuse`, `shared_device`, `shared_ip`, `velocity_spike`, `geo_anomaly`, `amount_anomaly`, or `normal`).
4. **Unsupervised & Supervised ML Models (`ml/` — Isolation Forest 20% + LightGBM 30%):**
   - **Isolation Forest:** Flags multi-dimensional statistical outliers normalized to `[0, 100]`.
   - **LightGBM + SHAP (`ml/shap_desc.py`):** Computes fraud probability, top directional SHAP drivers (`INCREASES_RISK` / `REDUCES_RISK`), and counterfactual feature changes needed to reduce risk below threshold.
5. **Deterministic Policy Guardrails (`policy/engine.py`):**
   Enforces hard decision bounds (`>= 90` → `TEMPORARY_HOLD`, `75–89` → `STEP_UP_AUTH`, `40–74` → `MONITOR`, `< 40` → `ALLOW`) so automated agents cannot override critical safety limits.
6. **LangGraph Investigation Agent (`agents/investigator.py`, `agents/tools.py`):**
   Queries transaction metadata, triggered rules, 1-hour entity graph neighborhoods, SHAP attributions, and customer baseline history to produce a structured risk memo, model consensus score, and step-by-step analyst playbook (uses Gemini via `GEMINI_API_KEY` if set, or a deterministic local analyst fallback).

---

## 🖥️ Operations Dashboard (`apps/dashboard`)

- **Overview Tab:** Live KPI cards, transaction risk timeline sparkline, risk score distribution histogram, Model Consensus & Operating Cost summary, interactive **Active Entity Infrastructure Graph**, Top Risk Hotspots (Cities), and Detected Typologies.
- **Transactions Explorer:** Searchable transaction log with decision filter pills (`ALL`, `ALLOW`, `MONITOR`, `STEP_UP_AUTH`, `TEMPORARY_HOLD`), pattern column, and **Export CSV**.
- **Investigations View:** Detailed metadata, Component Signals & Consensus bars, Triggered Heuristic Rules, Customer Behavioral Baseline comparison, SHAP feature attribution bars, transaction-focused Entity Network Graph, AI Investigation Assessment + Recommended Analyst Playbook, Counterfactual Safety Logic, **Confirm Fraud / Mark Legit** analyst disposition controls, and **Export Case JSON**.
- **Models & Policy Simulator:** Architecture weights table and an interactive **Policy & Weight What-If Simulator** to test custom ensemble weights and thresholds against loaded evaluations.
- **Developer Tools Sandbox:** Slide-out event simulator with preset profiles (`Normal transaction`, `Velocity Spike`, `Shared Device Abuse`) and a **Live Detection Inspector** showing risk tier, pattern, latency, triggered rules, and top SHAP drivers.

---

## 🔌 REST API Reference (`apps/api/main.py`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/v1/health` | Service status, version, active graph node/edge counts, and evaluation count |
| `POST` | `/api/v1/detect` | Real-time risk scoring with breakdown, triggered rules, top SHAP drivers, graph/streaming context, and latency |
| `POST` | `/api/v1/detect/batch` | Chronological batch scoring (up to 100 transactions) with aggregate summary |
| `POST` | `/api/v1/investigate` | Runs the LangGraph Investigation Agent for a `transaction_id` |
| `GET` | `/api/v1/transactions` | Lists evaluated transactions with optional `limit`, `decision`, `pattern`, and `search` filters |
| `GET` | `/api/v1/transactions/{tx_id}` | Full record and rule attribution for a single transaction |
| `POST` | `/api/v1/transactions/{tx_id}/feedback` | Records analyst verdict (`CONFIRMED_FRAUD` / `LEGITIMATE`) and refreshes operating cost metrics |
| `GET` | `/api/v1/graph` | Returns entity graph nodes/edges (global top hubs or 2-hop neighborhood via `?transaction_id=...`) |
| `GET` | `/api/v1/metrics` | Decision distribution, pattern breakdown, score histogram, risky cities/merchants, model agreement, and INR operating costs |
| `POST` | `/api/v1/simulate-policy` | Simulates alternative ensemble weights and decision thresholds across loaded evaluations |

---

## 📊 System Validation Benchmarks

### 1. Model Performance (Validation Dataset: 20,000 transactions, 1,990 fraud cases)

| Model | Precision | Recall | F1-Score | PR-AUC | ROC-AUC | Med Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Heuristic Rules | 1.0000 | 0.9176 | 0.9570 | 0.9258 | 0.9588 | 0.0312 ms |
| Isolation Forest | 0.9731 | 0.9457 | 0.9592 | 0.9889 | 0.9976 | 5.2570 ms |
| LightGBM Supervised | 0.9970 | 0.9940 | 0.9955 | 0.9987 | 0.9999 | 1.3833 ms |

### 2. Cost Sensitivity & Decision Calibration
- **False Positive Review Cost:** ₹150 per review
- **Optimal Decision Threshold:** 10.0%
- **Slippage Fraud Avoided:** 99.8%

---

## 🛠️ Repository Structure

```text
├── agents/                      # LangGraph investigation workflow & context tools
├── apps/
│   ├── api/                     # FastAPI backend server & Dockerfile
│   └── dashboard/               # Next.js 16 operations console & EntityGraphCanvas
├── data/                        # Synthetic data generator & generated splits
├── detection/                   # Heuristic rules, pattern inference, NetworkX graph, aggregator
├── evaluation/                  # Benchmarking, bootstrap evaluation, split preparation & reports
├── features/                    # Leakage-free streaming feature extractor & schemas
├── ml/                          # LightGBM & Isolation Forest training, prediction, SHAP wrapper
├── policy/                      # Cost-sensitivity evaluation & deterministic policy guardrails
├── scripts/                     # Automation & helper scripts
├── tests/                       # Pytest test suite (pipeline, API, bootstrap, validation)
└── docker-compose.yml           # Multi-container API + Dashboard orchestration
```

---

## ⚙️ Setup and Installation

### Option A: Local Development

**Prerequisites:** Python 3.11+ and Node.js 18+

1. **Backend (FastAPI):**
   ```bash
   python -m venv venv
   # Windows:
   .\venv\Scripts\activate
   # macOS/Linux:
   source venv/bin/activate

   pip install -r requirements.txt
   # Optional: enable live Gemini investigation memos (otherwise uses deterministic local analyst)
   set GEMINI_API_KEY="your-api-key"

   python -m uvicorn apps.api.main:app --host 127.0.0.1 --port 8000
   ```

2. **Frontend (Next.js Dashboard):**
   ```bash
   cd apps/dashboard
   npm install
   npm run dev
   ```
   Open http://localhost:3000 in your browser.

### Option B: Docker Compose

```bash
docker compose up --build
```

---

## 🧪 Verification and Testing

```bash
# Backend integration & ML/policy tests
pytest tests/

# Frontend typecheck & lint
npm --prefix apps/dashboard run lint
```

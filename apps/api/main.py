import os
import json
import time
import pickle
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Literal
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from features.extractor import StreamingFeatureExtractor
from detection.graph import EntityGraphEngine
from detection.rules import RuleEngine, infer_risk_pattern
from detection.aggregator import RiskAggregator
from agents.investigator import SentinAIInvestigatorAgent
from policy.engine import PolicyEngine
from ml.train import FEATURES_KEYS
from ml.shap_desc import get_shap_explainer

# In-memory database & state registries
MODEL_DIR = "ml/models"
metadata_path = os.path.join(MODEL_DIR, "model_metadata.json")
iforest_path = os.path.join(MODEL_DIR, "isolation_forest.pkl")
lgb_path = os.path.join(MODEL_DIR, "lightgbm_model.pkl")

# Lazy loading of ML Models
with open(metadata_path, 'r', encoding='utf-8') as f:
    model_metadata = json.load(f)
with open(iforest_path, 'rb') as f:
    iforest = pickle.load(f)
with open(lgb_path, 'rb') as f:
    lgb_model = pickle.load(f)

# Stateful Engines
ext = StreamingFeatureExtractor()
graph_engine = EntityGraphEngine()
rule_engine = RuleEngine()
aggregator = RiskAggregator()
policy_engine = PolicyEngine()
agent = SentinAIInvestigatorAgent()

# Historical registry of evaluated predictions
evaluated_transactions: List[Dict[str, Any]] = []
transaction_lookup: Dict[str, Dict[str, Any]] = {}
_seeded = False


def load_historical_predictions():
    """Load pre-evaluated validation predictions to seed frontend stats."""
    global _seeded
    if _seeded:
        return
    _seeded = True
    pred_file = "data/generated/val_predictions.jsonl"
    if not os.path.exists(pred_file):
        return

    count = 0
    with open(pred_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                record = json.loads(line)
                evaluated_transactions.append(record)
                transaction_lookup[record["transaction_id"]] = record

                # Seed the stateful feature and graph engines
                ext.update_state(record)
                graph_engine.update_graph(record)

                count += 1
                if count >= 3000:
                    break
    print(f"Server seeded with {count} historical predictions, feature and graph states updated.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_historical_predictions()
    yield


app = FastAPI(title="SentinAI Risk Management API", version="2.0.0", lifespan=lifespan)

# Enable CORS for Next.js Frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Seed immediately if imported directly (e.g., TestClient without lifespan context manager)
load_historical_predictions()


# Pydantic Schemas for incoming payloads
class PaymentMethodSchema(BaseModel):
    type: str
    fingerprint_hash: str
    card_network: str


class DeviceSchema(BaseModel):
    device_id: str
    ip_hash: str
    geo_city: str
    user_agent_hash: str


class TransactionEventSchema(BaseModel):
    timestamp: str
    merchant_id: str
    customer_id: str
    amount_inr: float
    payment_method: PaymentMethodSchema
    device: DeviceSchema


class BatchDetectSchema(BaseModel):
    transactions: List[TransactionEventSchema] = Field(..., min_length=1, max_length=100)


class AnalystFeedbackSchema(BaseModel):
    verdict: Literal["CONFIRMED_FRAUD", "LEGITIMATE"]
    analyst_note: Optional[str] = None


class PolicySimulationSchema(BaseModel):
    w_rules: float = Field(0.20, ge=0.0, le=1.0)
    w_iforest: float = Field(0.20, ge=0.0, le=1.0)
    w_lgb: float = Field(0.30, ge=0.0, le=1.0)
    w_graph: float = Field(0.30, ge=0.0, le=1.0)
    monitor_threshold: float = Field(40.0, ge=0.0, le=100.0)
    step_up_threshold: float = Field(75.0, ge=0.0, le=100.0)
    hold_threshold: float = Field(90.0, ge=0.0, le=100.0)
    fp_cost_inr: float = Field(150.0, ge=0.0)


def _get_risk_tier(score: float) -> str:
    if score >= 90.0:
        return "CRITICAL"
    if score >= 75.0:
        return "HIGH"
    if score >= 40.0:
        return "MEDIUM"
    return "LOW"


def _score_and_record_transaction(event: Dict[str, Any]) -> Dict[str, Any]:
    """Shared scoring, explainability, state update, and persistence pipeline."""
    t_start = time.perf_counter()

    tx_idx = len(evaluated_transactions) + 1
    event["transaction_id"] = f"TX{tx_idx:06d}"

    # 1. Extract features (leakage-free)
    std_feats = ext.extract_features(event)
    graph_feats = graph_engine.get_features(event)
    all_feats = {**std_feats, **graph_feats}

    # 2. Score models using feature-named DataFrame to prevent sklearn/lgb warnings
    row_df = pd.DataFrame([[std_feats[k] for k in FEATURES_KEYS]], columns=FEATURES_KEYS)

    rules_detail = rule_engine.evaluate_detailed(std_feats)
    rules_score = float(rules_detail["score"])
    triggered_rules = rules_detail["triggered_rules"]

    raw_if = -iforest.score_samples(row_df)[0]
    iforest_min_raw = model_metadata["iforest_min_raw"]
    iforest_max_raw = model_metadata["iforest_max_raw"]
    iforest_score = float(np.clip((raw_if - iforest_min_raw) / (iforest_max_raw - iforest_min_raw) * 100.0, 0.0, 100.0))

    lgb_score = float(lgb_model.predict_proba(row_df)[0, 1] * 100.0)
    graph_score = float(graph_feats["graph_risk_score"])

    # 3. Aggregate Risk Score & Policy Decision
    aggregate_score, breakdown = aggregator.aggregate(
        rules_score=rules_score,
        iforest_score=iforest_score,
        lgb_score=lgb_score,
        graph_score=graph_score,
    )
    policy_decision = policy_engine.evaluate(aggregate_score)
    detected_pattern = infer_risk_pattern(std_feats, graph_feats)

    # 4. Instant SHAP top drivers
    try:
        shap_summary = get_shap_explainer(lgb_path).explain_summary(std_feats, top_k=5)
        top_shap_drivers = shap_summary["top_drivers"]
    except Exception:
        top_shap_drivers = []

    # 5. Commit state updates chronologically
    ext.update_state(event)
    graph_engine.update_graph(event)

    latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

    streaming_signals = {
        "cust_tx_1m": std_feats.get("cust_tx_1m", 0),
        "cust_tx_5m": std_feats.get("cust_tx_5m", 0),
        "cust_tx_1h": std_feats.get("cust_tx_1h", 0),
        "accounts_per_device_1h": std_feats.get("accounts_per_device_1h", 0),
        "accounts_per_ip_1h": std_feats.get("accounts_per_ip_1h", 0),
        "cards_per_device_1h": std_feats.get("cards_per_device_1h", 0),
        "city_change_1h": std_feats.get("city_change_1h", 0),
        "cust_avg_amount_diff": std_feats.get("cust_avg_amount_diff", 0.0),
    }

    pred_record = {
        "transaction_id": event["transaction_id"],
        "timestamp": event["timestamp"],
        "customer_id": event["customer_id"],
        "merchant_id": event["merchant_id"],
        "amount_inr": event["amount_inr"],
        "is_fraud": 0,
        "pattern": detected_pattern,
        "device": event["device"],
        "payment_method": event["payment_method"],
        "features": all_feats,
        "triggered_rules": triggered_rules,
        "top_shap_drivers": top_shap_drivers,
        "latency_ms": latency_ms,
        "scores": {
            "rules": rules_score,
            "iforest": iforest_score,
            "lightgbm": lgb_score,
            "graph_score": graph_score,
            "aggregate": aggregate_score,
        },
        "breakdown": breakdown,
        "decision": policy_decision,
    }

    evaluated_transactions.append(pred_record)
    transaction_lookup[pred_record["transaction_id"]] = pred_record

    import agents.tools
    if agents.tools._predictions_cache is None:
        agents.tools._load_predictions_cache()
    agents.tools._predictions_cache[pred_record["transaction_id"]] = pred_record

    return {
        "transaction_id": pred_record["transaction_id"],
        "risk_score": aggregate_score,
        "risk_tier": _get_risk_tier(aggregate_score),
        "decision": policy_decision,
        "detected_pattern": detected_pattern,
        "breakdown": breakdown,
        "triggered_rules": triggered_rules,
        "top_shap_drivers": top_shap_drivers,
        "graph_context": graph_feats,
        "streaming_signals": streaming_signals,
        "latency_ms": latency_ms,
    }


@app.get("/api/v1/health")
def health():
    return {
        "status": "HEALTHY",
        "version": "2.0.0",
        "active_graph_nodes": len(graph_engine.graph.nodes),
        "active_graph_edges": len(graph_engine.graph.edges),
        "evaluated_transactions": len(evaluated_transactions),
    }


@app.post("/api/v1/detect")
def detect_risk(txn_schema: TransactionEventSchema):
    """
    Online transaction risk detection route.
    Performs chronological feature extraction, model scoring, SHAP attribution, and policy enforcement.
    """
    return _score_and_record_transaction(txn_schema.model_dump())


@app.post("/api/v1/detect/batch")
def detect_risk_batch(batch_schema: BatchDetectSchema):
    """Score a chronological batch of up to 100 transactions in sequence."""
    results = [_score_and_record_transaction(txn.model_dump()) for txn in batch_schema.transactions]
    decision_counts: Dict[str, int] = {"ALLOW": 0, "MONITOR": 0, "STEP_UP_AUTH": 0, "TEMPORARY_HOLD": 0}
    for res in results:
        decision_counts[res["decision"]] = decision_counts.get(res["decision"], 0) + 1

    return {
        "count": len(results),
        "results": results,
        "summary": {
            "decision_distribution": decision_counts,
            "mean_risk_score": round(float(np.mean([r["risk_score"] for r in results])), 2),
            "avg_latency_ms": round(float(np.mean([r["latency_ms"] for r in results])), 2),
        },
    }


@app.post("/api/v1/investigate")
def investigate_txn(payload: Dict[str, str]):
    """Runs LangGraph Risk Investigation Agent on a target transaction ID."""
    tx_id = payload.get("transaction_id")
    if not tx_id:
        raise HTTPException(status_code=400, detail="Missing transaction_id.")

    import agents.tools
    if agents.tools._predictions_cache is None:
        agents.tools._load_predictions_cache()

    for record in evaluated_transactions:
        agents.tools._predictions_cache[record["transaction_id"]] = record

    if tx_id not in agents.tools._predictions_cache:
        raise HTTPException(status_code=404, detail=f"Transaction {tx_id} not found in evaluated database.")

    try:
        investigation_state = agent.run_investigation(tx_id)
        return investigation_state
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent investigation failed: {str(e)}")


@app.get("/api/v1/transactions")
def get_transactions(
    limit: int = 100,
    decision: Optional[str] = None,
    pattern: Optional[str] = None,
    search: Optional[str] = None,
):
    """Retrieve historical sandbox evaluated logs with optional filtering."""
    items = evaluated_transactions[::-1]
    if decision:
        items = [t for t in items if t.get("decision") == decision]
    if pattern:
        items = [t for t in items if t.get("pattern") == pattern]
    if search:
        q = search.lower()
        items = [
            t for t in items
            if q in t["transaction_id"].lower()
            or q in t["customer_id"].lower()
            or q in t["merchant_id"].lower()
            or q in t.get("pattern", "").lower()
        ]
    return items[:limit]


@app.get("/api/v1/transactions/{tx_id}")
def get_transaction_by_id(tx_id: str):
    """Retrieve full record and on-demand rule attribution for a specific transaction."""
    record = transaction_lookup.get(tx_id)
    if not record:
        raise HTTPException(status_code=404, detail=f"Transaction {tx_id} not found.")

    enriched = dict(record)
    if "triggered_rules" not in enriched and enriched.get("features"):
        enriched["triggered_rules"] = rule_engine.evaluate_detailed(enriched["features"])["triggered_rules"]
    return enriched


@app.post("/api/v1/transactions/{tx_id}/feedback")
def submit_analyst_feedback(tx_id: str, payload: AnalystFeedbackSchema):
    """Record analyst disposition (CONFIRMED_FRAUD or LEGITIMATE) and refresh operating metrics."""
    record = transaction_lookup.get(tx_id)
    if not record:
        raise HTTPException(status_code=404, detail=f"Transaction {tx_id} not found.")

    record["is_fraud"] = 1 if payload.verdict == "CONFIRMED_FRAUD" else 0
    record["analyst_feedback"] = {
        "verdict": payload.verdict,
        "analyst_note": payload.analyst_note or "",
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }

    import agents.tools
    if agents.tools._predictions_cache is not None and tx_id in agents.tools._predictions_cache:
        agents.tools._predictions_cache[tx_id] = record

    return {
        "transaction_id": tx_id,
        "is_fraud": record["is_fraud"],
        "analyst_feedback": record["analyst_feedback"],
        "metrics": get_metrics_summary(),
    }


def _classify_node_group(node: str) -> str:
    if node.startswith("C_") or node.startswith("cust_"):
        return "customer"
    if node.startswith("dev_"):
        return "device"
    if node.startswith("ip_"):
        return "ip"
    if node.startswith("fp_") or node.startswith("card_"):
        return "card"
    return "infrastructure"


@app.get("/api/v1/graph")
def get_graph_nodes(transaction_id: Optional[str] = Query(default=None), max_nodes: int = 120):
    """Retrieve elements of active entity graph, optionally centered on a transaction's 2-hop neighborhood."""
    nodes = []
    edges = []

    if transaction_id:
        record = transaction_lookup.get(transaction_id)
        if not record:
            raise HTTPException(status_code=404, detail=f"Transaction {transaction_id} not found.")
        seed_nodes = [
            record["customer_id"],
            record["device"]["device_id"],
            record["device"]["ip_hash"],
            record["payment_method"]["fingerprint_hash"],
        ]
        selected_set = set()
        for s in seed_nodes:
            if graph_engine.graph.has_node(s):
                selected_set.add(s)
                for nbr in graph_engine.graph.neighbors(s):
                    selected_set.add(nbr)
                    if len(selected_set) >= max_nodes:
                        break
            else:
                selected_set.add(s)
        selected_nodes = list(selected_set)[:max_nodes]
    else:
        # Prefer high-degree hub nodes so visualization highlights shared infrastructure
        ranked = sorted(graph_engine.graph.degree(), key=lambda x: x[1], reverse=True)
        selected_nodes = [n for n, _ in ranked[:max_nodes]]
        selected_set = set(selected_nodes)

    for node in selected_nodes:
        deg = graph_engine.graph.degree(node) if graph_engine.graph.has_node(node) else 0
        nodes.append({
            "id": node,
            "label": node,
            "group": _classify_node_group(node),
            "degree": deg,
        })

    seen_edges = set()
    for u, v in graph_engine.graph.edges(selected_nodes):
        if u in selected_set and v in selected_set:
            key = (min(u, v), max(u, v))
            if key not in seen_edges:
                seen_edges.add(key)
                edges.append({"from": u, "to": v})

    return {"nodes": nodes, "edges": edges}


@app.get("/api/v1/metrics")
def get_metrics_summary():
    """Returns rich analytics metadata, pattern breakdown, risk spectrum, and KPI costs summary."""
    if not evaluated_transactions:
        return {}

    decisions = [t["decision"] for t in evaluated_transactions]
    risk_scores = [t["scores"]["aggregate"] for t in evaluated_transactions]

    uniq_decisions, counts = np.unique(decisions, return_counts=True)
    decision_map = dict(zip(uniq_decisions, [int(c) for c in counts]))
    for act in ["ALLOW", "MONITOR", "STEP_UP_AUTH", "TEMPORARY_HOLD"]:
        decision_map.setdefault(act, 0)

    fp_cost_rate = 150.0
    false_positives = 0
    fn_loss = 0.0
    pattern_counts: Dict[str, int] = {}
    histogram = {"0-20": 0, "20-40": 0, "40-60": 0, "60-75": 0, "75-90": 0, "90+": 0}
    city_stats: Dict[str, Dict[str, Any]] = {}
    merchant_stats: Dict[str, Dict[str, Any]] = {}
    reviewed_count = 0
    confirmed_fraud = 0
    marked_legit = 0
    agreement_count = 0

    for t in evaluated_transactions:
        score = float(t["scores"]["aggregate"])
        is_fraud = t.get("is_fraud", 0)
        is_blocked = 1 if t["decision"] in ["STEP_UP_AUTH", "TEMPORARY_HOLD"] else 0

        if is_fraud == 0 and is_blocked == 1:
            false_positives += 1
        elif is_fraud == 1 and is_blocked == 0:
            fn_loss += float(t["amount_inr"])

        pat = t.get("pattern", "normal")
        pattern_counts[pat] = pattern_counts.get(pat, 0) + 1

        if score < 20:
            histogram["0-20"] += 1
        elif score < 40:
            histogram["20-40"] += 1
        elif score < 60:
            histogram["40-60"] += 1
        elif score < 75:
            histogram["60-75"] += 1
        elif score < 90:
            histogram["75-90"] += 1
        else:
            histogram["90+"] += 1

        city = t.get("device", {}).get("geo_city", "Unknown")
        cs = city_stats.setdefault(city, {"city": city, "count": 0, "high_risk": 0, "score_sum": 0.0})
        cs["count"] += 1
        cs["score_sum"] += score
        if score >= 75.0:
            cs["high_risk"] += 1

        merch = t.get("merchant_id", "Unknown")
        ms = merchant_stats.setdefault(merch, {"merchant_id": merch, "count": 0, "high_risk": 0, "score_sum": 0.0})
        ms["count"] += 1
        ms["score_sum"] += score
        if score >= 75.0:
            ms["high_risk"] += 1

        fb = t.get("analyst_feedback")
        if fb:
            reviewed_count += 1
            if fb["verdict"] == "CONFIRMED_FRAUD":
                confirmed_fraud += 1
            else:
                marked_legit += 1

        s = t["scores"]
        comp_vals = [s.get("rules", 0.0), s.get("iforest", 0.0), s.get("lightgbm", 0.0), s.get("graph_score", 0.0)]
        if (max(comp_vals) - min(comp_vals)) <= 35.0:
            agreement_count += 1

    fp_expense = false_positives * fp_cost_rate
    operating_cost = fn_loss + fp_expense

    top_risky_cities = sorted(
        [
            {
                "city": v["city"],
                "count": v["count"],
                "high_risk": v["high_risk"],
                "mean_score": round(v["score_sum"] / v["count"], 1),
            }
            for v in city_stats.values()
        ],
        key=lambda x: (x["high_risk"], x["mean_score"]),
        reverse=True,
    )[:5]

    top_risky_merchants = sorted(
        [
            {
                "merchant_id": v["merchant_id"],
                "count": v["count"],
                "high_risk": v["high_risk"],
                "mean_score": round(v["score_sum"] / v["count"], 1),
            }
            for v in merchant_stats.values()
        ],
        key=lambda x: (x["high_risk"], x["mean_score"]),
        reverse=True,
    )[:5]

    return {
        "total_evaluations": len(evaluated_transactions),
        "mean_risk_score": float(np.mean(risk_scores)),
        "max_risk_score": float(np.max(risk_scores)),
        "decision_distribution": decision_map,
        "pattern_distribution": pattern_counts,
        "score_histogram": histogram,
        "top_risky_cities": top_risky_cities,
        "top_risky_merchants": top_risky_merchants,
        "model_agreement_rate_pct": round((agreement_count / len(evaluated_transactions)) * 100.0, 1),
        "feedback_summary": {
            "reviewed_count": reviewed_count,
            "confirmed_fraud": confirmed_fraud,
            "marked_legitimate": marked_legit,
        },
        "operating_metrics": {
            "false_positives": false_positives,
            "false_positives_expense_inr": fp_expense,
            "false_negatives_loss_inr": fn_loss,
            "total_operating_cost_inr": operating_cost,
        },
    }


@app.post("/api/v1/simulate-policy")
def simulate_policy(sim: PolicySimulationSchema):
    """Simulate alternative ensemble weights and decision thresholds across loaded evaluations."""
    weight_sum = sim.w_rules + sim.w_iforest + sim.w_lgb + sim.w_graph
    if abs(weight_sum - 1.0) > 1e-3:
        raise HTTPException(status_code=400, detail=f"Weights must sum to 1.0 (got {weight_sum:.3f}).")
    if not (sim.monitor_threshold <= sim.step_up_threshold <= sim.hold_threshold):
        raise HTTPException(status_code=400, detail="Thresholds must satisfy monitor <= step_up <= hold.")

    decision_map = {"ALLOW": 0, "MONITOR": 0, "STEP_UP_AUTH": 0, "TEMPORARY_HOLD": 0}
    false_positives = 0
    fn_loss = 0.0
    scores_list = []

    for t in evaluated_transactions:
        s = t["scores"]
        new_score = (
            sim.w_rules * s.get("rules", 0.0)
            + sim.w_iforest * s.get("iforest", 0.0)
            + sim.w_lgb * s.get("lightgbm", 0.0)
            + sim.w_graph * s.get("graph_score", 0.0)
        )
        new_score = float(min(max(new_score, 0.0), 100.0))
        scores_list.append(new_score)

        if new_score >= sim.hold_threshold:
            dec = "TEMPORARY_HOLD"
        elif new_score >= sim.step_up_threshold:
            dec = "STEP_UP_AUTH"
        elif new_score >= sim.monitor_threshold:
            dec = "MONITOR"
        else:
            dec = "ALLOW"
        decision_map[dec] += 1

        is_fraud = t.get("is_fraud", 0)
        is_blocked = 1 if dec in ("STEP_UP_AUTH", "TEMPORARY_HOLD") else 0
        if is_fraud == 0 and is_blocked == 1:
            false_positives += 1
        elif is_fraud == 1 and is_blocked == 0:
            fn_loss += float(t["amount_inr"])

    fp_expense = false_positives * sim.fp_cost_inr
    total_cost = fp_expense + fn_loss

    baseline = get_metrics_summary().get("operating_metrics", {})
    baseline_cost = float(baseline.get("total_operating_cost_inr", total_cost))

    return {
        "total_evaluations": len(evaluated_transactions),
        "mean_risk_score": round(float(np.mean(scores_list)), 2) if scores_list else 0.0,
        "decision_distribution": decision_map,
        "operating_metrics": {
            "false_positives": false_positives,
            "false_positives_expense_inr": round(fp_expense, 2),
            "false_negatives_loss_inr": round(fn_loss, 2),
            "total_operating_cost_inr": round(total_cost, 2),
            "cost_delta_vs_baseline_inr": round(total_cost - baseline_cost, 2),
        },
    }

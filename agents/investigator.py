import os
import json
import math
from typing import Dict, Any, List, Optional, Tuple
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, END

from agents.tools import (
    get_transaction_details,
    get_entity_connections,
    get_shap_analysis,
    get_customer_history
)

# Define LangGraph TypedDict state schema to support key-level merging
class InvestigationState(TypedDict):
    transaction_id: str
    current_features: Dict[str, Any]
    risk_score: float
    graph_context: Dict[str, Any]
    shap_attributions: List[Any]
    counterfactual_memo: Dict[str, Any]
    investigation_history: List[Dict[str, Any]]
    baseline_comparison: Dict[str, Any]
    model_agreement: Dict[str, Any]
    recommended_playbook: List[str]
    final_memo: Dict[str, Any]
    policy_decision: str

# Deterministic safety policy rules (Phase 11 baseline integration)
def evaluate_deterministic_policy(state: InvestigationState) -> str:
    """
    Enforces deterministic bounds over the agent analysis.
    - If risk score >= 90: TEMPORARY_HOLD (no override allowed)
    - If risk score < 40: ALLOW (no override allowed)
    - Medium risk (40-89): Enforce LLM recommendation but bound or escalate if needed.
    """
    risk_score = state.get("risk_score", 0.0)
    llm_recommendation = state.get("final_memo", {}).get("recommendation", "MONITOR")
    
    if risk_score >= 90.0:
        return "TEMPORARY_HOLD"
    elif risk_score < 40.0:
        return "ALLOW"
    else:
        # Respect Agent recommendation within limits
        if llm_recommendation in ["ALLOW", "MONITOR", "STEP_UP_AUTH", "TEMPORARY_HOLD"]:
            return llm_recommendation
        return "MONITOR"  # safe fallback

# --- NODE MODULES ---

def load_details_node(state: InvestigationState) -> Dict[str, Any]:
    tx_id = state["transaction_id"]
    tx_details = get_transaction_details(tx_id)
    if "error" in tx_details:
        return {"final_memo": {"error": tx_details["error"]}, "policy_decision": "TEMPORARY_HOLD"}
        
    return {
        "current_features": tx_details, 
        "risk_score": tx_details["scores"]["aggregate"]
    }

def fetch_graph_node(state: InvestigationState) -> Dict[str, Any]:
    tx_id = state["transaction_id"]
    graph_ctx = get_entity_connections(tx_id)
    return {"graph_context": graph_ctx}

def fetch_shap_node(state: InvestigationState) -> Dict[str, Any]:
    tx_id = state["transaction_id"]
    shap_ctx = get_shap_analysis(tx_id)
    if "error" in shap_ctx:
        return {}
    return {
        "shap_attributions": shap_ctx["sorted_shap_contributions"],
        "counterfactual_memo": shap_ctx["counterfactual_recommendation"]
    }

def fetch_history_node(state: InvestigationState) -> Dict[str, Any]:
    cust_id = state["current_features"].get("customer_id", "")
    timestamp = state["current_features"].get("timestamp", "")
    history_ctx = get_customer_history(cust_id, timestamp)
    return {"investigation_history": [history_ctx]}

def _compute_baseline_comparison(features: Dict[str, Any], history: Dict[str, Any]) -> Dict[str, Any]:
    """Compare the current transaction against the customer's chronological baseline."""
    amount = float(features.get("amount_inr", 0.0))
    city = features.get("device", {}).get("geo_city")
    baseline = history.get("baseline_stats", {})
    avg_amt = float(baseline.get("avg_amount_inr", 0.0))
    typical_cities = baseline.get("typical_cities", [])
    past_count = int(history.get("num_past_transactions", 0))

    amount_multiplier = round(amount / avg_amt, 2) if avg_amt > 0 else None
    is_new_city = bool(city and typical_cities and city not in typical_cities)

    return {
        "past_transactions_count": past_count,
        "historical_avg_amount_inr": avg_amt,
        "historical_max_amount_inr": float(baseline.get("max_amount_inr", 0.0)),
        "current_amount_inr": amount,
        "amount_multiplier": amount_multiplier,
        "typical_cities": typical_cities,
        "current_city": city,
        "is_new_city": is_new_city,
        "prior_fraud_count": int(baseline.get("prior_fraud_count", 0)),
        "prior_escalations_count": int(baseline.get("prior_escalations_count", 0)),
    }


def _compute_model_agreement(scores: Dict[str, Any]) -> Dict[str, Any]:
    """Measure consensus across Rules, Isolation Forest, LightGBM, and Graph signals."""
    components = {
        "rules": float(scores.get("rules", 0.0)),
        "iforest": float(scores.get("iforest", 0.0)),
        "lightgbm": float(scores.get("lightgbm", 0.0)),
        "graph_score": float(scores.get("graph_score", 0.0)),
    }
    vals = list(components.values())
    mean_val = sum(vals) / len(vals)
    std_dev = math.sqrt(sum((v - mean_val) ** 2 for v in vals) / len(vals))
    spread = max(vals) - min(vals)

    if spread <= 25.0:
        status = "HIGH_AGREEMENT"
        confidence = 96
    elif spread <= 50.0:
        status = "MODERATE_DIVERGENCE"
        confidence = 86
    else:
        status = "MODEL_DISAGREEMENT"
        confidence = 74

    dominant_signal = max(components.items(), key=lambda x: x[1])[0]
    return {
        "status": status,
        "confidence_pct": confidence,
        "spread": round(spread, 2),
        "std_dev": round(std_dev, 2),
        "dominant_signal": dominant_signal,
        "component_scores": components,
    }


def _build_playbook(
    recommendation: str,
    pattern: str,
    graph: Dict[str, Any],
    baseline_cmp: Dict[str, Any],
    triggered_rules: List[Dict[str, Any]],
) -> List[str]:
    """Generate concrete next-step analyst actions tailored to the case evidence."""
    steps: List[str] = []
    linked_count = graph.get("linked_accounts_count", 0)
    dev_id = graph.get("device_id", "device")

    if recommendation == "TEMPORARY_HOLD":
        steps.append("Place temporary authorization hold and block automated settlement until analyst sign-off.")
    elif recommendation == "STEP_UP_AUTH":
        steps.append("Trigger 3DS2 / OTP step-up verification with the cardholder before capture.")
    elif recommendation == "MONITOR":
        steps.append("Allow with heightened velocity monitoring over the next 60 minutes.")
    else:
        steps.append("Approve transaction under standard clearing SLA; log benign signals.")

    if linked_count > 0:
        steps.append(
            f"Inspect {linked_count} linked customer account(s) sharing device {dev_id} or network infrastructure for ring behavior."
        )
    if pattern == "velocity_spike":
        steps.append("Audit recent 1-minute and 5-minute burst attempts for scripted card-testing or credential stuffing.")
    elif pattern in ("shared_device", "coordinated_abuse_ring", "fingerprint_reuse"):
        steps.append(f"Consider temporary velocity cap or quarantine on device {dev_id} and shared card fingerprint.")
    elif pattern == "geo_anomaly" or baseline_cmp.get("is_new_city"):
        steps.append("Verify geolocation shift against cardholder travel/session history.")

    if baseline_cmp.get("amount_multiplier") and baseline_cmp["amount_multiplier"] >= 3.0:
        steps.append(
            f"Confirm high ticket outlier ({baseline_cmp['amount_multiplier']}x customer historical average of INR {baseline_cmp['historical_avg_amount_inr']:,.0f})."
        )
    if triggered_rules:
        rule_names = ", ".join(r["rule_id"] for r in triggered_rules[:3])
        steps.append(f"Review triggered policy rules: {rule_names}.")

    return steps


def llm_investigate_node(state: InvestigationState) -> Dict[str, Any]:
    """
    Analyzes all compiled signals and output a structured memo.
    Uses actual Gemini API key if present, otherwise executes a high-fidelity Rule-Based Analyst.
    """
    api_key = os.environ.get("GEMINI_API_KEY")

    tx_id = state["transaction_id"]
    risk_score = state["risk_score"]
    features = state["current_features"]
    graph = state["graph_context"]
    shap_attr = state["shap_attributions"]
    cf = state["counterfactual_memo"]
    history = state["investigation_history"][0] if state["investigation_history"] else {}
    triggered_rules = features.get("triggered_rules", [])

    baseline_cmp = _compute_baseline_comparison(features, history)
    model_agreement = _compute_model_agreement(features.get("scores", {}))

    pattern = features.get("pattern", "normal")

    top_contributors = []
    if isinstance(shap_attr, list):
        top_contributors = shap_attr[:3]
    elif isinstance(shap_attr, dict):
        top_contributors = sorted(shap_attr.items(), key=lambda x: abs(x[1]), reverse=True)[:3]

    cf_changes = cf.get("recommended_changes", [])

    if not api_key:
        if risk_score >= 90.0:
            rec = "TEMPORARY_HOLD"
            justification = f"Ensemble aggregate risk score is extremely high ({risk_score:.1f}%). "
        elif risk_score >= 75.0:
            rec = "STEP_UP_AUTH"
            justification = f"Medium-high ensemble risk score ({risk_score:.1f}%). Step-up authentication requested."
        elif risk_score >= 40.0:
            rec = "MONITOR"
            justification = f"Elevated profile detected ({risk_score:.1f}%). Flagged for periodic monitoring."
        else:
            rec = "ALLOW"
            justification = f"Low risk profile risk score ({risk_score:.1f}%)."

        if pattern == "velocity_spike":
            justification += " Pattern matches Velocity Spike: rapid burst of transactions."
        elif pattern == "shared_device":
            justification += f" Pattern matches Shared Device abuse: {graph.get('linked_accounts_count', 0)} connected accounts sharing one device."
        elif pattern == "shared_ip":
            justification += f" Pattern matches Shared IP abuse: {graph.get('linked_accounts_count', 0)} accounts sharing one IP address."
        elif pattern == "fingerprint_reuse":
            justification += " Pattern matches Fingerprint Reuse: multiple cards/accounts on shared payment infrastructure."
        elif pattern == "coordinated_abuse_ring":
            justification += " Pattern matches Coordinated Abuse Ring: complex link topology involving shared IP, device, and cards."
        elif pattern == "geo_anomaly":
            justification += " Pattern matches Geo Anomaly: rapid city change within 1 hour."
        elif pattern == "amount_anomaly":
            justification += " Pattern matches Amount Anomaly: ticket size deviates strongly from customer baseline."

        if baseline_cmp.get("amount_multiplier") and baseline_cmp["amount_multiplier"] >= 2.5:
            justification += f" Amount is {baseline_cmp['amount_multiplier']}x customer average."

        playbook = _build_playbook(rec, pattern, graph, baseline_cmp, triggered_rules)
        rule_summary = ", ".join(r["rule_id"] for r in triggered_rules) if triggered_rules else "None"

        memo = {
            "analyst_memo": (
                f"AUTOMATED AGENT RISK REPORT - {tx_id}\n"
                f"Risk Score: {risk_score:.1f}% ({rec}) | Pattern: {pattern}\n"
                f"Model Consensus: {model_agreement['status']} ({model_agreement['confidence_pct']}% confidence, dominant: {model_agreement['dominant_signal']})\n"
                f"Triggered Rules: {rule_summary}\n"
                f"Investigation Justification: {justification}\n"
                f"Top SHAP features: {top_contributors}\n"
                f"Counterfactual safety target: {cf_changes}"
            ),
            "signals_evaluated": [
                "Streaming Velocity",
                "Heuristic Rules",
                "Entity Graph Neighbors",
                "SHAP Contributions",
                "Customer Baseline History",
            ],
            "recommendation": rec,
            "justification": justification,
            "detected_pattern": pattern,
            "confidence_pct": model_agreement["confidence_pct"],
            "triggered_rules": triggered_rules,
            "playbook": playbook,
        }
    else:
        from langchain_google_genai import ChatGoogleGenerativeAI
        from langchain_core.prompts import ChatPromptTemplate

        llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.0)

        prompt_txt = """
        You are SentinAI Risk Analyst. Review the following transaction investigation context:
        - Transaction ID: {tx_id}
        - Risk Score: {risk_score}
        - Primary Pattern: {pattern}
        - Triggered Rules: {triggered_rules}
        - Model Agreement: {model_agreement}
        - Customer Baseline Comparison: {baseline_cmp}
        - Associated Accounts: {linked_accounts}
        - SHAP Values: {top_contributors}
        - Counterfactual Safety changes: {cf_changes}
        - Customer Past Transactions: {past_txns}

        Analyze the details and synthesize a structured Risk Memo.
        Output your analysis EXACTLY as a JSON string with the fields:
        "analyst_memo" (string summary), "recommendation" (ALLOW/MONITOR/STEP_UP_AUTH/TEMPORARY_HOLD), "justification" (string phrase).
        """
        prompt = ChatPromptTemplate.from_template(prompt_txt)
        chain = prompt | llm

        try:
            res = chain.invoke({
                "tx_id": tx_id,
                "risk_score": risk_score,
                "pattern": pattern,
                "triggered_rules": json.dumps(triggered_rules),
                "model_agreement": json.dumps(model_agreement),
                "baseline_cmp": json.dumps(baseline_cmp),
                "linked_accounts": graph.get("linked_accounts", []),
                "top_contributors": top_contributors,
                "cf_changes": cf_changes,
                "past_txns": json.dumps(history.get("history", [])[:5]),
            })

            content = res.content.strip()
            if "```json" in content:
                content = content.split("```json")[-1].split("```")[0].strip()
            memo = json.loads(content)
            rec = memo.get("recommendation", "MONITOR")
            memo.setdefault("signals_evaluated", ["Streaming Velocity", "Heuristic Rules", "Entity Graph Neighbors", "SHAP Contributions", "Customer Baseline History"])
            memo["detected_pattern"] = pattern
            memo["confidence_pct"] = model_agreement["confidence_pct"]
            memo["triggered_rules"] = triggered_rules
            memo["playbook"] = _build_playbook(rec, pattern, graph, baseline_cmp, triggered_rules)
        except Exception as e:
            rec = "TEMPORARY_HOLD" if risk_score >= 75.0 else "MONITOR"
            memo = {
                "analyst_memo": f"Fallback alert on Gemini API error: {str(e)}",
                "signals_evaluated": ["Streaming Velocity", "Heuristic Rules", "Entity Graph Neighbors", "SHAP Contributions", "Customer Baseline History"],
                "recommendation": rec,
                "justification": "API fallback on error.",
                "detected_pattern": pattern,
                "confidence_pct": model_agreement["confidence_pct"],
                "triggered_rules": triggered_rules,
                "playbook": _build_playbook(rec, pattern, graph, baseline_cmp, triggered_rules),
            }

    return {
        "baseline_comparison": baseline_cmp,
        "model_agreement": model_agreement,
        "recommended_playbook": memo.get("playbook", []),
        "final_memo": memo,
    }

def policy_enforce_node(state: InvestigationState) -> Dict[str, Any]:
    decision = evaluate_deterministic_policy(state)
    return {"policy_decision": decision}

# --- GRAPH BUILDER ---

def build_investigator_graph() -> StateGraph:
    builder = StateGraph(InvestigationState)
    
    # Register Nodes
    builder.add_node("load_details", load_details_node)
    builder.add_node("fetch_graph", fetch_graph_node)
    builder.add_node("fetch_shap", fetch_shap_node)
    builder.add_node("fetch_history", fetch_history_node)
    builder.add_node("llm_investigate", llm_investigate_node)
    builder.add_node("policy_enforce", policy_enforce_node)
    
    # Establish Edges
    builder.set_entry_point("load_details")
    builder.add_edge("load_details", "fetch_graph")
    builder.add_edge("fetch_graph", "fetch_shap")
    builder.add_edge("fetch_shap", "fetch_history")
    builder.add_edge("fetch_history", "llm_investigate")
    builder.add_edge("llm_investigate", "policy_enforce")
    builder.add_edge("policy_enforce", END)
    
    return builder.compile()

class SentinAIInvestigatorAgent:
    def __init__(self):
        self.workflow = build_investigator_graph()

    def run_investigation(self, transaction_id: str) -> Dict[str, Any]:
        """
        Run the compiled LangGraph state workflow on the target transaction.
        """
        initial_state = {
            "transaction_id": transaction_id,
            "current_features": {},
            "risk_score": 0.0,
            "graph_context": {},
            "shap_attributions": [],
            "counterfactual_memo": {},
            "investigation_history": [],
            "baseline_comparison": {},
            "model_agreement": {},
            "recommended_playbook": [],
            "final_memo": {},
            "policy_decision": "PENDING"
        }
        
        final_state = self.workflow.invoke(initial_state)
        return final_state

if __name__ == "__main__":
    # Smoke test on first val transaction
    import json
    
    f_predictions = "data/generated/val_predictions.jsonl"
    if os.path.exists(f_predictions):
        with open(f_predictions, 'r') as f:
            first_txn = json.loads(f.readline())
        tx_id = first_txn["transaction_id"]
        
        print(f"Running LangGraph agent on transaction: {tx_id}...")
        agent = SentinAIInvestigatorAgent()
        result = agent.run_investigation(tx_id)
        
        print("\n=== Investigation Result State ===")
        print(json.dumps(result, indent=2))
    else:
        print("Run predictions pipeline (Phase 9) first to write val_predictions.jsonl.")

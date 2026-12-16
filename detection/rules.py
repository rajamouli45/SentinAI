from typing import Dict, Any, List, Optional


class RuleEngine:
    """Deterministic heuristic rule engine with detailed rule-trigger attribution."""

    def __init__(self):
        # Tiered rule specs grouped by mutually-exclusive severity tiers where appropriate
        pass

    def evaluate_detailed(self, features: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluate heuristic rules on the streaming feature vector.
        Returns total bounded score (0-100), uncapped score, and triggered rule details.
        """
        score = 0.0
        triggered_rules: List[Dict[str, Any]] = []

        def add_rule(
            rule_id: str,
            category: str,
            severity: str,
            points: float,
            threshold: str,
            observed_value: Any,
            description: str,
        ) -> None:
            nonlocal score
            score += points
            triggered_rules.append({
                "rule_id": rule_id,
                "category": category,
                "severity": severity,
                "points": points,
                "threshold": threshold,
                "observed_value": observed_value,
                "description": description,
            })

        # Rule 1: Customer Velocity spikes
        cust_tx_1m = features.get("cust_tx_1m", 0)
        cust_tx_5m = features.get("cust_tx_5m", 0)
        if cust_tx_1m >= 10:
            add_rule(
                "CUST_VELOCITY_1M_CRITICAL",
                "velocity",
                "HIGH",
                50.0,
                ">= 10 tx / 1m",
                cust_tx_1m,
                f"Customer executed {cust_tx_1m} transactions within 1 minute.",
            )
        elif cust_tx_1m >= 5:
            add_rule(
                "CUST_VELOCITY_1M_ELEVATED",
                "velocity",
                "MEDIUM",
                25.0,
                ">= 5 tx / 1m",
                cust_tx_1m,
                f"Customer executed {cust_tx_1m} transactions within 1 minute.",
            )

        if cust_tx_5m >= 20:
            add_rule(
                "CUST_VELOCITY_5M_CRITICAL",
                "velocity",
                "HIGH",
                30.0,
                ">= 20 tx / 5m",
                cust_tx_5m,
                f"Customer executed {cust_tx_5m} transactions within 5 minutes.",
            )
        elif cust_tx_5m >= 10:
            add_rule(
                "CUST_VELOCITY_5M_ELEVATED",
                "velocity",
                "MEDIUM",
                15.0,
                ">= 10 tx / 5m",
                cust_tx_5m,
                f"Customer executed {cust_tx_5m} transactions within 5 minutes.",
            )

        # Rule 2: Shared Device Abuse
        accounts_per_device_1h = features.get("accounts_per_device_1h", 0)
        cards_per_device_1h = features.get("cards_per_device_1h", 0)
        if accounts_per_device_1h >= 8:
            add_rule(
                "SHARED_DEVICE_ACCOUNTS_CRITICAL",
                "device_sharing",
                "HIGH",
                50.0,
                ">= 8 accounts / device / 1h",
                accounts_per_device_1h,
                f"{accounts_per_device_1h} distinct customer accounts observed on this device in 1 hour.",
            )
        elif accounts_per_device_1h >= 4:
            add_rule(
                "SHARED_DEVICE_ACCOUNTS_ELEVATED",
                "device_sharing",
                "MEDIUM",
                25.0,
                ">= 4 accounts / device / 1h",
                accounts_per_device_1h,
                f"{accounts_per_device_1h} distinct customer accounts observed on this device in 1 hour.",
            )

        if cards_per_device_1h >= 3:
            add_rule(
                "CARDS_PER_DEVICE_HIGH",
                "card_sharing",
                "HIGH",
                30.0,
                ">= 3 cards / device / 1h",
                cards_per_device_1h,
                f"{cards_per_device_1h} distinct card fingerprints used on this device in 1 hour.",
            )

        # Rule 3: Shared IP Abuse
        accounts_per_ip_1h = features.get("accounts_per_ip_1h", 0)
        if accounts_per_ip_1h >= 12:
            add_rule(
                "SHARED_IP_ACCOUNTS_CRITICAL",
                "ip_sharing",
                "HIGH",
                50.0,
                ">= 12 accounts / IP / 1h",
                accounts_per_ip_1h,
                f"{accounts_per_ip_1h} distinct customer accounts originated from this IP in 1 hour.",
            )
        elif accounts_per_ip_1h >= 6:
            add_rule(
                "SHARED_IP_ACCOUNTS_ELEVATED",
                "ip_sharing",
                "MEDIUM",
                25.0,
                ">= 6 accounts / IP / 1h",
                accounts_per_ip_1h,
                f"{accounts_per_ip_1h} distinct customer accounts originated from this IP in 1 hour.",
            )

        # Rule 4: Behavioral Anomalies (unusual transaction size)
        amount_inr = features.get("amount_inr", 0.0)
        cust_avg_amount_diff = features.get("cust_avg_amount_diff", 0.0)
        if amount_inr >= 10000.0:
            add_rule(
                "HIGH_TICKET_AMOUNT",
                "amount",
                "LOW",
                15.0,
                ">= INR 10,000",
                round(float(amount_inr), 2),
                f"High-value transaction amount of INR {amount_inr:,.2f}.",
            )
        if cust_avg_amount_diff >= 5000.0:
            add_rule(
                "AMOUNT_BASELINE_DEVIATION",
                "amount",
                "MEDIUM",
                20.0,
                "deviation >= INR 5,000",
                round(float(cust_avg_amount_diff), 2),
                f"Amount exceeds customer historical average by INR {cust_avg_amount_diff:,.2f}.",
            )

        # Rule 5: Geographic Deviation (city change in short intervals)
        city_change_1h = features.get("city_change_1h", 0)
        if city_change_1h == 1:
            add_rule(
                "GEO_RAPID_CITY_CHANGE",
                "geography",
                "MEDIUM",
                20.0,
                "city change within 1h",
                city_change_1h,
                "Customer city changed within 1 hour of the previous transaction.",
            )

        bounded_score = min(max(score, 0.0), 100.0)
        return {
            "score": bounded_score,
            "raw_score": score,
            "triggered_rules": triggered_rules,
        }

    def evaluate(self, features: Dict[str, Any]) -> float:
        """
        Evaluate heuristic rules on the streaming feature vector.
        Returns a rules-based risk score bounded between 0 and 100.
        """
        return self.evaluate_detailed(features)["score"]


def infer_risk_pattern(
    features: Dict[str, Any],
    graph_feats: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Classify a live transaction into an actionable fraud/risk typology from its features and graph context.
    """
    graph_feats = graph_feats or {}
    linked_accounts = graph_feats.get("linked_accounts_count", 0)
    shared_infra = graph_feats.get("shared_infra_count", 0)

    cust_tx_1m = features.get("cust_tx_1m", 0)
    cust_tx_5m = features.get("cust_tx_5m", 0)
    accounts_per_device = features.get("accounts_per_device_1h", 0)
    accounts_per_ip = features.get("accounts_per_ip_1h", 0)
    cards_per_device = features.get("cards_per_device_1h", 0)
    city_change = features.get("city_change_1h", 0)
    avg_diff = features.get("cust_avg_amount_diff", 0.0)

    if shared_infra >= 2 and linked_accounts >= 3:
        return "coordinated_abuse_ring"
    if cards_per_device >= 3:
        return "fingerprint_reuse"
    if accounts_per_device >= 4 or (shared_infra >= 1 and accounts_per_device >= 2):
        return "shared_device"
    if accounts_per_ip >= 6:
        return "shared_ip"
    if cust_tx_1m >= 5 or cust_tx_5m >= 10:
        return "velocity_spike"
    if city_change == 1:
        return "geo_anomaly"
    if avg_diff >= 5000.0 or features.get("amount_inr", 0.0) >= 50000.0:
        return "amount_anomaly"
    if linked_accounts >= 1 and shared_infra >= 1:
        return "shared_device"
    return "normal"

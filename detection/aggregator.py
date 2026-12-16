from typing import Dict, Any, Tuple

class RiskAggregator:
    def __init__(
        self, 
        w_rules: float = 0.20, 
        w_iforest: float = 0.20, 
        w_lgb: float = 0.30, 
        w_graph: float = 0.30
    ):
        self.w_rules = w_rules
        self.w_iforest = w_iforest
        self.w_lgb = w_lgb
        self.w_graph = w_graph
        
        # Verify weight normalization
        total_weight = w_rules + w_iforest + w_lgb + w_graph
        assert abs(total_weight - 1.0) < 1e-5, f"Weights must sum to 1.0. Sum={total_weight}"

    def aggregate(
        self, 
        rules_score: float, 
        iforest_score: float, 
        lgb_score: float, 
        graph_score: float
    ) -> Tuple[float, Dict[str, float]]:
        """
        Merge individual risk signals into a unified aggregate risk score (0-100).
        """
        # Weighted sum ensemble
        aggregate_score = (
            self.w_rules * rules_score +
            self.w_iforest * iforest_score +
            self.w_lgb * lgb_score +
            self.w_graph * graph_score
        )
        
        # Clip to guarantee [0.0, 100.0] range
        aggregate_score = float(min(max(aggregate_score, 0.0), 100.0))
        
        breakdown = {
            "rules_score": rules_score,
            "iforest_score": iforest_score,
            "lightgbm_score": lgb_score,
            "graph_score": graph_score,
            "weighted_rules": rules_score * self.w_rules,
            "weighted_iforest": iforest_score * self.w_iforest,
            "weighted_lightgbm": lgb_score * self.w_lgb,
            "weighted_graph": graph_score * self.w_graph
        }
        
        return aggregate_score, breakdown

    def get_canonical_action(self, score: float) -> str:
        """
        Map aggregate score into canonical action vocabulary.
        - ALLOW (Risk < 40)
        - MONITOR (40-74)
        - STEP_UP_AUTH (75-89)
        - TEMPORARY_HOLD (Risk >= 90)
        """
        if score < 40.0:
            return "ALLOW"
        elif score < 75.0:
            return "MONITOR"
        elif score < 90.0:
            return "STEP_UP_AUTH"
        else:
            return "TEMPORARY_HOLD"

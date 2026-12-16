from typing import Optional

class PolicyEngine:
    def evaluate(self, aggregate_score: float, agent_recommendation: Optional[str] = None) -> str:
        """
        Enforce deterministic safety guardrails over risk scores and agent decisions.
        Returns the finalized canonical action: ALLOW, MONITOR, STEP_UP_AUTH, or TEMPORARY_HOLD.
        """
        # Hard limits
        if aggregate_score >= 90.0:
            return "TEMPORARY_HOLD"
        elif aggregate_score < 40.0:
            return "ALLOW"
            
        # Range defaults if agent recommendation is missing or invalid
        range_default = "MONITOR"
        if aggregate_score >= 75.0:
            range_default = "STEP_UP_AUTH"
            
        if agent_recommendation is None:
            return range_default
            
        # Validate agent recommendations to only fit canonical actions
        valid_actions = {"ALLOW", "MONITOR", "STEP_UP_AUTH", "TEMPORARY_HOLD"}
        if agent_recommendation not in valid_actions:
            return range_default
            
        # The agent can escalate (escalating from MONITOR to STEP_UP or HOLD, or STEP_UP to HOLD)
        # but cannot override hard limits.
        # For instance, if score is 45 (normally MONITOR) and agent says HOLD, we step up/hold.
        return agent_recommendation

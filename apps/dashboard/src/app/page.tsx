"use client";

import React, { useState, useEffect } from "react";
import {
  Shield, Search, RefreshCw, Send,
  Activity, AlertCircle, TrendingUp, Info, Network,
  Sliders, Play, X, Download, ThumbsUp, ThumbsDown
} from "lucide-react";
import EntityGraphCanvas, { GraphNode, GraphEdge } from "../components/EntityGraphCanvas";

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

interface TriggeredRule {
  rule_id: string;
  category: string;
  severity: string;
  points: number;
  threshold: string;
  observed_value: string | number | boolean;
  description: string;
}

interface ShapDriver {
  feature: string;
  value: string | number | boolean | null;
  shap_value: number;
  impact: string;
}

interface Transaction {
  transaction_id: string;
  timestamp: string;
  customer_id: string;
  merchant_id: string;
  amount_inr: number;
  is_fraud: number;
  pattern: string;
  latency_ms?: number;
  triggered_rules?: TriggeredRule[];
  top_shap_drivers?: ShapDriver[];
  analyst_feedback?: {
    verdict: string;
    analyst_note: string;
    updated_at: string;
  } | null;
  device: {
    device_id: string;
    ip_hash: string;
    geo_city: string;
    user_agent_hash: string;
  };
  payment_method: {
    type: string;
    fingerprint_hash: string;
    card_network: string;
  };
  scores: {
    rules: number;
    iforest: number;
    lightgbm: number;
    graph_score: number;
    aggregate: number;
  };
  decision: string;
}

interface Metrics {
  total_evaluations: number;
  mean_risk_score: number;
  max_risk_score: number;
  decision_distribution: {
    ALLOW: number;
    MONITOR: number;
    STEP_UP_AUTH: number;
    TEMPORARY_HOLD: number;
  };
  pattern_distribution?: Record<string, number>;
  score_histogram?: Record<string, number>;
  top_risky_cities?: { city: string; count: number; high_risk: number; mean_score: number }[];
  top_risky_merchants?: { merchant_id: string; count: number; high_risk: number; mean_score: number }[];
  model_agreement_rate_pct?: number;
  feedback_summary?: {
    reviewed_count: number;
    confirmed_fraud: number;
    marked_legitimate: number;
  };
  operating_metrics: {
    false_positives: number;
    false_positives_expense_inr: number;
    false_negatives_loss_inr: number;
    total_operating_cost_inr: number;
  };
}

interface DetectLiveResult {
  transaction_id: string;
  risk_score: number;
  risk_tier: string;
  decision: string;
  detected_pattern: string;
  breakdown: Record<string, number>;
  triggered_rules: TriggeredRule[];
  top_shap_drivers: ShapDriver[];
  graph_context: {
    linked_accounts_count: number;
    shared_infra_count: number;
    graph_risk_score: number;
  };
  streaming_signals: Record<string, string | number | boolean>;
  latency_ms: number;
}

interface PolicySimulationResult {
  total_evaluations: number;
  mean_risk_score: number;
  decision_distribution: Record<string, number>;
  operating_metrics: {
    false_positives: number;
    false_positives_expense_inr: number;
    false_negatives_loss_inr: number;
    total_operating_cost_inr: number;
    cost_delta_vs_baseline_inr: number;
  };
}

interface InvestigationResult {
  transaction_id: string;
  current_features: Record<string, unknown>;
  risk_score: number;
  graph_context: {
    transaction_id: string;
    customer_id: string;
    device_id: string;
    ip_hash: string;
    card_fingerprint: string;
    linked_accounts_count: number;
    linked_accounts: string[];
    infrastructure_sharing_details: {
      [key: string]: string[];
    };
  };
  shap_attributions: [string, number][];
  counterfactual_memo: {
    current_probability: number;
    new_probability?: number;
    is_already_safe?: boolean;
    is_target_met?: boolean;
    recommended_changes?: {
      feature: string;
      current_value: string | number;
      counterfactual_value: string | number;
      shap_strength: number;
    }[];
  };
  investigation_history: {
    customer_id: string;
    num_past_transactions: number;
    baseline_stats?: {
      avg_amount_inr: number;
      max_amount_inr: number;
      typical_cities: string[];
      prior_fraud_count: number;
      prior_escalations_count: number;
    };
    history: {
      transaction_id: string;
      timestamp: string;
      amount_inr: number;
      merchant_id: string;
      aggregate_risk_score: number;
      decision: string;
      is_fraud: number;
    }[];
  }[];
  baseline_comparison?: {
    past_transactions_count: number;
    historical_avg_amount_inr: number;
    historical_max_amount_inr: number;
    current_amount_inr: number;
    amount_multiplier: number | null;
    typical_cities: string[];
    current_city: string | null;
    is_new_city: boolean;
    prior_fraud_count: number;
    prior_escalations_count: number;
  };
  model_agreement?: {
    status: string;
    confidence_pct: number;
    spread: number;
    std_dev: number;
    dominant_signal: string;
    component_scores: Record<string, number>;
  };
  recommended_playbook?: string[];
  final_memo: {
    analyst_memo: string;
    signals_evaluated: string[];
    recommendation: string;
    justification: string;
    detected_pattern?: string;
    confidence_pct?: number;
    triggered_rules?: TriggeredRule[];
    playbook?: string[];
  };
  policy_decision: string;
}

interface BenchmarkData {
  [modelName: string]: {
    threshold: number;
    precision: number;
    recall: number;
    f1: number;
    pr_auc: number;
    roc_auc: number;
    latency_med: number;
    latency_p95: number;
    throughput: number;
  };
}

interface CostSensitivityData {
  unit_fp_cost_inr: number;
  total_potential_loss_inr: number;
  optimal_threshold: number;
  minimum_operating_cost_inr: number;
  savings_inr: number;
  threshold_curves: {
    threshold: number;
    true_positives: number;
    false_positives: number;
    true_negatives: number;
    false_negatives: number;
    false_negative_loss_inr: number;
    false_positive_expense_inr: number;
    total_cost_inr: number;
  }[];
}

export default function Home() {
  const [activeTab, setActiveTab] = useState<"overview" | "transactions" | "investigations" | "models" | "evaluation">("overview");
  const [transactions, setTransactions] = useState<Transaction[]>([]);
  const [metrics, setMetrics] = useState<Metrics | null>(null);
  const [globalGraph, setGlobalGraph] = useState<{ nodes: GraphNode[]; edges: GraphEdge[] }>({ nodes: [], edges: [] });
  const [txnGraph, setTxnGraph] = useState<{ nodes: GraphNode[]; edges: GraphEdge[] }>({ nodes: [], edges: [] });
  const [searchTerm, setSearchTerm] = useState("");
  const [decisionFilter, setDecisionFilter] = useState<string>("ALL");
  const [selectedTxnId, setSelectedTxnId] = useState<string | null>(null);
  const [selectedTxnDetail, setSelectedTxnDetail] = useState<Transaction | null>(null);

  const [isInvestigating, setIsInvestigating] = useState(false);
  const [investigationData, setInvestigationData] = useState<InvestigationResult | null>(null);
  const [feedbackSubmitting, setFeedbackSubmitting] = useState(false);

  const [benchmark, setBenchmark] = useState<BenchmarkData | null>(null);
  const [costSensitivity, setCostSensitivity] = useState<CostSensitivityData | null>(null);

  // Policy What-If Simulator state
  const [simWeights, setSimWeights] = useState({ w_rules: 0.20, w_iforest: 0.20, w_lgb: 0.30, w_graph: 0.30 });
  const [simThresholds, setSimThresholds] = useState({ monitor: 40, step_up: 75, hold: 90, fp_cost: 150 });
  const [simResult, setSimResult] = useState<PolicySimulationResult | null>(null);
  const [simError, setSimError] = useState<string | null>(null);
  const [isSimulating, setIsSimulating] = useState(false);

  const [sandboxCustId, setSandboxCustId] = useState("C_909");
  const [sandboxAmount, setSandboxAmount] = useState("85000");
  const [sandboxCity, setSandboxCity] = useState("Mumbai");
  const [sandboxPattern, setSandboxPattern] = useState("velocity_spike");
  const [isSubmittingSandbox, setIsSubmittingSandbox] = useState(false);
  const [sandboxAlert, setSandboxAlert] = useState<{ type: "success" | "error"; msg: string } | null>(null);
  const [liveDetectResult, setLiveDetectResult] = useState<DetectLiveResult | null>(null);
  const [isDevToolsOpen, setIsDevToolsOpen] = useState(false);

  const applyPresetProfile = (profile: string) => {
    setSandboxPattern(profile);
    if (profile === "velocity_spike") {
      setSandboxCustId("C_vel_909");
      setSandboxAmount("125000");
      setSandboxCity("New Delhi");
    } else if (profile === "shared_device") {
      setSandboxCustId("C_ab_42");
      setSandboxAmount("4500");
      setSandboxCity("Bangalore");
    } else if (profile === "normal") {
      setSandboxCustId("C_normal_90");
      setSandboxAmount("1500");
      setSandboxCity("Pune");
    }
  };

  const loadData = async () => {
    try {
      const [txRes, metricsRes, graphRes] = await Promise.all([
        fetch(`${API_BASE}/api/v1/transactions?limit=100`),
        fetch(`${API_BASE}/api/v1/metrics`),
        fetch(`${API_BASE}/api/v1/graph?max_nodes=48`)
      ]);
      if (txRes.ok) {
        setTransactions(await txRes.json());
      }
      if (metricsRes.ok) {
        setMetrics(await metricsRes.json());
      }
      if (graphRes.ok) {
        setGlobalGraph(await graphRes.json());
      }
    } catch (e) {
      console.error("Error loading system metrics", e);
    }
  };

  useEffect(() => {
    let active = true;
    const init = async () => {
      try {
        const [txRes, metricsRes, graphRes, benchRes, costRes] = await Promise.all([
          fetch(`${API_BASE}/api/v1/transactions?limit=100`),
          fetch(`${API_BASE}/api/v1/metrics`),
          fetch(`${API_BASE}/api/v1/graph?max_nodes=48`),
          fetch("/reports/baseline_benchmark.json"),
          fetch("/reports/cost_sensitivity.json")
        ]);
        if (!active) return;
        if (txRes.ok) setTransactions(await txRes.json());
        if (metricsRes.ok) setMetrics(await metricsRes.json());
        if (graphRes.ok) setGlobalGraph(await graphRes.json());
        if (benchRes.ok) setBenchmark(await benchRes.json());
        if (costRes.ok) setCostSensitivity(await costRes.json());
      } catch (e) {
        console.error("Error loading dashboard data", e);
      }
    };
    void init();
    const interval = setInterval(() => {
      void loadData();
    }, 5000);
    return () => {
      active = false;
      clearInterval(interval);
    };
  }, []);

  const selectTransaction = async (txId: string) => {
    setSelectedTxnId(txId);
    setInvestigationData(null);
    setSelectedTxnDetail(null);
    setTxnGraph({ nodes: [], edges: [] });
    setActiveTab("investigations");

    try {
      const [detailRes, graphRes] = await Promise.all([
        fetch(`${API_BASE}/api/v1/transactions/${txId}`),
        fetch(`${API_BASE}/api/v1/graph?transaction_id=${encodeURIComponent(txId)}&max_nodes=40`)
      ]);
      if (detailRes.ok) {
        setSelectedTxnDetail(await detailRes.json());
      }
      if (graphRes.ok) {
        setTxnGraph(await graphRes.json());
      }
    } catch (e) {
      console.error("Error loading transaction details", e);
    }
  };

  const runAgentInvestigation = async (txId: string) => {
    setIsInvestigating(true);
    try {
      const res = await fetch(`${API_BASE}/api/v1/investigate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ transaction_id: txId })
      });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      setInvestigationData(data);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      alert(`Investigation failed: ${msg}`);
    } finally {
      setIsInvestigating(false);
    }
  };

  const submitAnalystFeedback = async (txId: string, verdict: "CONFIRMED_FRAUD" | "LEGITIMATE") => {
    setFeedbackSubmitting(true);
    try {
      const res = await fetch(`${API_BASE}/api/v1/transactions/${txId}/feedback`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ verdict, analyst_note: `Marked ${verdict} from console` })
      });
      if (!res.ok) throw new Error(await res.text());
      const data = await res.json();
      if (data.metrics) setMetrics(data.metrics);
      setSelectedTxnDetail(prev => prev ? { ...prev, is_fraud: data.is_fraud, analyst_feedback: data.analyst_feedback } : prev);
      loadData();
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      alert(`Feedback update failed: ${msg}`);
    } finally {
      setFeedbackSubmitting(false);
    }
  };

  const runPolicySimulation = async (e: React.FormEvent) => {
    e.preventDefault();
    setIsSimulating(true);
    setSimError(null);
    try {
      const res = await fetch(`${API_BASE}/api/v1/simulate-policy`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          w_rules: simWeights.w_rules,
          w_iforest: simWeights.w_iforest,
          w_lgb: simWeights.w_lgb,
          w_graph: simWeights.w_graph,
          monitor_threshold: simThresholds.monitor,
          step_up_threshold: simThresholds.step_up,
          hold_threshold: simThresholds.hold,
          fp_cost_inr: simThresholds.fp_cost
        })
      });
      if (!res.ok) {
        const errBody = await res.json().catch(() => ({ detail: "Simulation failed" }));
        throw new Error(errBody.detail || "Simulation failed");
      }
      setSimResult(await res.json());
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : "Simulation failed";
      setSimError(msg);
    } finally {
      setIsSimulating(false);
    }
  };

  const submitSandboxTransaction = async (e: React.FormEvent) => {
    e.preventDefault();
    setIsSubmittingSandbox(true);
    setSandboxAlert(null);

    const deviceId = sandboxPattern === "shared_device" ? "dev_shared_x9" : `dev_${Math.floor(Math.random() * 100000)}`;
    const ipHash = sandboxPattern === "shared_device" ? "ip_shared_y9" : `ip_${Math.floor(Math.random() * 100000)}`;
    const cardHash = sandboxPattern === "shared_device" ? "card_shared_z9" : `fp_card_${Math.floor(Math.random() * 100000)}`;

    const payload = {
      timestamp: new Date().toISOString(),
      merchant_id: "M_merch_" + Math.floor(Math.random() * 100),
      customer_id: sandboxCustId,
      amount_inr: parseFloat(sandboxAmount),
      payment_method: { type: "card", fingerprint_hash: cardHash, card_network: "visa" },
      device: { device_id: deviceId, ip_hash: ipHash, geo_city: sandboxCity, user_agent_hash: "ua_chrome_win_x64" }
    };

    try {
      const res = await fetch(`${API_BASE}/api/v1/detect`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      if (!res.ok) throw new Error();
      const data: DetectLiveResult = await res.json();
      setLiveDetectResult(data);
      setSandboxAlert({
        type: "success",
        msg: `Tx ${data.transaction_id} · Score ${data.risk_score.toFixed(1)}% (${data.risk_tier}) · ${data.decision} · ${data.latency_ms}ms`
      });
      loadData();
    } catch {
      setSandboxAlert({ type: "error", msg: "Failed to inject transaction event." });
    } finally {
      setIsSubmittingSandbox(false);
    }
  };

  const exportTransactionsCsv = () => {
    const headers = ["transaction_id", "timestamp", "customer_id", "merchant_id", "amount_inr", "risk_score", "decision", "pattern", "city"];
    const rows = filteredTxns.map(t => [
      t.transaction_id,
      t.timestamp,
      t.customer_id,
      t.merchant_id,
      t.amount_inr,
      t.scores.aggregate.toFixed(2),
      t.decision,
      t.pattern,
      t.device?.geo_city || ""
    ]);
    const csv = [headers.join(","), ...rows.map(r => r.map(v => `"${String(v).replace(/"/g, '""')}"`).join(","))].join("\n");
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `sentinai_transactions_${new Date().toISOString().slice(0, 10)}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const exportInvestigationJson = () => {
    if (!selectedTxnId) return;
    const payload = {
      transaction: selectedTxnDetail || selectedTxnOfflineData,
      investigation: investigationData,
      exported_at: new Date().toISOString(),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `sentinai_case_${selectedTxnId}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const filteredTxns = transactions.filter(t => {
    const matchesSearch =
      t.transaction_id.toLowerCase().includes(searchTerm.toLowerCase()) ||
      t.customer_id.toLowerCase().includes(searchTerm.toLowerCase()) ||
      t.decision.toLowerCase().includes(searchTerm.toLowerCase()) ||
      (t.pattern || "").toLowerCase().includes(searchTerm.toLowerCase());
    const matchesDecision = decisionFilter === "ALL" || t.decision === decisionFilter;
    return matchesSearch && matchesDecision;
  });

  const getDecisionBadge = (decision: string) => {
    switch (decision) {
      case "ALLOW": return "bg-emerald-50 text-emerald-700 border border-emerald-200";
      case "MONITOR": return "bg-amber-50 text-amber-700 border border-amber-200";
      case "STEP_UP_AUTH": return "bg-orange-50 text-orange-700 border border-orange-200";
      case "TEMPORARY_HOLD": return "bg-rose-50 text-rose-700 border border-rose-200";
      default: return "bg-slate-100 text-slate-700 border border-slate-200";
    }
  };

  const selectedTxnOfflineData = selectedTxnDetail || transactions.find(t => t.transaction_id === selectedTxnId);

  // SVG Sparkline based on last 20 transaction risk scores
  const renderSparkline = () => {
    const scores = transactions.slice(0, 20).reverse().map(t => t.scores.aggregate);
    if (scores.length < 2) return <div className="text-slate-400 text-xs py-4">Generating activity...</div>;
    const width = 360;
    const height = 60;
    const padding = 5;
    const step = width / (scores.length - 1);
    const maxVal = 100;
    const points = scores.map((val, idx) => {
      const x = idx * step;
      const y = height - padding - (val / maxVal) * (height - padding * 2);
      return `${x},${y}`;
    }).join(" ");

    return (
      <svg className="w-full h-16 text-blue-600 bg-slate-50 border border-slate-200/60 rounded" viewBox={`0 0 ${width} ${height}`}>
        <polyline fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" points={points} />
      </svg>
    );
  };

  // Compile Dynamic Risk Distribution histogram
  const renderRiskDistribution = () => {
    const buckets = { "0-20": 0, "20-40": 0, "40-60": 0, "60-75": 0, "75-90": 0, "90+": 0 };
    transactions.forEach(t => {
      const score = t.scores.aggregate;
      if (score < 20) buckets["0-20"]++;
      else if (score < 40) buckets["20-40"]++;
      else if (score < 60) buckets["40-60"]++;
      else if (score < 75) buckets["60-75"]++;
      else if (score < 90) buckets["75-90"]++;
      else buckets["90+"]++;
    });

    const maxCount = Math.max(...Object.values(buckets), 1);

    return (
      <div className="space-y-2 text-xs">
        {Object.entries(buckets).map(([k, val]) => (
          <div key={k} className="flex items-center space-x-2">
            <span className="w-10 text-slate-400 font-mono">{k}</span>
            <div className="flex-1 bg-slate-100 rounded h-3 overflow-hidden">
              <div className="bg-slate-400 h-full rounded" style={{ width: `${(val / maxCount) * 100}%` }}></div>
            </div>
            <span className="w-6 text-right font-semibold text-slate-600">{val}</span>
          </div>
        ))}
      </div>
    );
  };

  return (
    <div className="min-h-screen bg-[#F7F8FA] text-slate-800 flex flex-col font-sans selection:bg-blue-100 selection:text-blue-900">
      
      {/* Header operations bar */}
      <header className="border-b border-slate-200 bg-white sticky top-0 z-40 px-6 py-4 flex items-center justify-between shadow-xs">
        <div className="flex items-center space-x-3.5">
          <div className="bg-blue-50 p-1.5 rounded border border-blue-200">
            <Shield className="w-5 h-5 text-blue-600" />
          </div>
          <div>
            <div className="flex items-baseline space-x-2">
              <span className="text-base font-bold text-slate-900">SentinAI</span>
              <span className="text-xs text-slate-500 font-medium">Risk Operations</span>
            </div>
          </div>
        </div>

        {/* Tab Selection */}
        <nav className="flex space-x-1.5 bg-slate-100 p-1 rounded-lg">
          {(["overview", "transactions", "investigations", "models", "evaluation"] as const).map((tab) => (
            <button
              key={tab}
              onClick={() => setActiveTab(tab)}
              className={`px-3 py-1.5 rounded text-xs font-semibold uppercase tracking-wider transition-all select-none cursor-pointer ${activeTab === tab ? "bg-white text-slate-900 border border-slate-200/40 shadow-xs" : "text-slate-550 hover:bg-slate-205/50 hover:text-slate-800"}`}
            >
              {tab}
            </button>
          ))}
        </nav>

        <div className="flex items-center space-x-4">
          <span className="flex items-center space-x-1.5 bg-slate-50 border border-slate-200 rounded-full px-3 py-1 text-[11px] font-semibold text-slate-650">
            <span className="w-1.5 h-1.5 rounded-full bg-emerald-500"></span>
            <span>System Operational</span>
          </span>
          <button 
            onClick={loadData} 
            className="p-1.5 border border-slate-200 bg-white hover:bg-slate-50 text-slate-500 rounded transition-colors cursor-pointer"
            title="Force refresh"
          >
            <RefreshCw className="w-3.5 h-3.5" />
          </button>
          <button
            onClick={() => setIsDevToolsOpen(true)}
            className="px-3 py-1.5 bg-slate-800 hover:bg-slate-700 text-white rounded text-xs font-medium flex items-center space-x-1.5 transition-colors cursor-pointer"
          >
            <Sliders className="w-3.5 h-3.5" />
            <span>Developer Tools</span>
          </button>
        </div>
      </header>

      {/* Main viewport */}
      <main className="max-w-6xl w-full mx-auto px-6 py-6 flex-1 flex flex-col justify-start">
        
        {/* TAB 1: OVERVIEW */}
        {activeTab === "overview" && (
          <div className="space-y-6">
            
            {/* KPI statistics grid */}
            {metrics ? (
              <div className="grid grid-cols-1 md:grid-cols-4 gap-4">
                {[
                  { title: "Evaluated transactions", val: metrics.total_evaluations, change: "Active sandbox feed" },
                  { title: "Average risk score", val: `${metrics.mean_risk_score.toFixed(1)}%`, change: "Stable pipeline bounds" },
                  { title: "Step-up decisions", val: metrics.decision_distribution.STEP_UP_AUTH, change: "Selective validation" },
                  { title: "Temporary holds", val: metrics.decision_distribution.TEMPORARY_HOLD, change: "Policy enforced" }
                ].map((item, idx) => (
                  <div key={idx} className="bg-white border border-slate-200/80 p-4 rounded-lg shadow-2xs">
                    <span className="text-[10px] text-slate-400 font-semibold uppercase">{item.title}</span>
                    <div className="text-xl font-bold text-slate-900 mt-1">{item.val}</div>
                    <span className="text-[10px] text-emerald-600 block mt-1">● {item.change}</span>
                  </div>
                ))}
              </div>
            ) : (
              <div className="text-xs text-slate-400 py-6 text-center">Loading system metric logs...</div>
            )}

            {/* Split layout: Sparkline vs Risk Distribution */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
              <div className="bg-white border border-slate-200 p-5 rounded-lg md:col-span-2 space-y-4">
                <span className="text-xs font-bold text-slate-500 uppercase flex items-center space-x-1">
                  <Activity className="w-3.5 h-3.5 text-blue-500" />
                  <span>Transaction risk timeline activity</span>
                </span>
                {renderSparkline()}
                {metrics && (
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-2 border-t border-slate-100 text-xs">
                    <div>
                      <span className="text-[10px] text-slate-400 uppercase font-semibold block">Model Consensus</span>
                      <span className="font-bold text-slate-800">{metrics.model_agreement_rate_pct ?? 0}%</span>
                    </div>
                    <div>
                      <span className="text-[10px] text-slate-400 uppercase font-semibold block">Operating Cost</span>
                      <span className="font-bold text-slate-800">₹{metrics.operating_metrics.total_operating_cost_inr.toLocaleString()}</span>
                    </div>
                    <div>
                      <span className="text-[10px] text-slate-400 uppercase font-semibold block">False Positives</span>
                      <span className="font-bold text-amber-700">{metrics.operating_metrics.false_positives}</span>
                    </div>
                    <div>
                      <span className="text-[10px] text-slate-400 uppercase font-semibold block">Analyst Reviewed</span>
                      <span className="font-bold text-blue-700">{metrics.feedback_summary?.reviewed_count ?? 0}</span>
                    </div>
                  </div>
                )}
              </div>

              <div className="bg-white border border-slate-200 p-5 rounded-lg space-y-4">
                <span className="text-xs font-bold text-slate-500 uppercase flex items-center space-x-1">
                  <TrendingUp className="w-3.5 h-3.5 text-blue-500" />
                  <span>Risk distribution spectrum</span>
                </span>
                {renderRiskDistribution()}
              </div>
            </div>

            {/* Global Entity Graph + Pattern & Hotspot Insights */}
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
              <div className="bg-white border border-slate-200 p-5 rounded-lg lg:col-span-2 space-y-3">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold text-slate-500 uppercase flex items-center space-x-1.5">
                    <Network className="w-3.5 h-3.5 text-blue-500" />
                    <span>Active Entity Infrastructure Graph (Top Hubs)</span>
                  </span>
                  <span className="text-[10px] text-slate-400">Hover nodes to inspect links</span>
                </div>
                <EntityGraphCanvas nodes={globalGraph.nodes} edges={globalGraph.edges} height={250} />
              </div>

              <div className="bg-white border border-slate-200 p-5 rounded-lg space-y-4">
                <div>
                  <span className="text-xs font-bold text-slate-500 uppercase block mb-2.5">Top Risk Hotspots (Cities)</span>
                  <div className="space-y-2 text-xs">
                    {(metrics?.top_risky_cities || []).slice(0, 4).map((c) => (
                      <div key={c.city} className="flex items-center justify-between py-1 border-b border-slate-100 last:border-none">
                        <span className="font-medium text-slate-700">{c.city}</span>
                        <span className="font-mono text-[11px] text-slate-500">
                          {c.high_risk} high · avg {c.mean_score}%
                        </span>
                      </div>
                    ))}
                  </div>
                </div>

                {metrics?.pattern_distribution && (
                  <div className="pt-2 border-t border-slate-100">
                    <span className="text-xs font-bold text-slate-500 uppercase block mb-2">Detected Typologies</span>
                    <div className="flex flex-wrap gap-1.5">
                      {Object.entries(metrics.pattern_distribution).map(([pat, cnt]) => (
                        <span key={pat} className="px-2 py-0.5 bg-slate-100 text-slate-700 rounded text-[10px] font-mono">
                          {pat}: <strong>{cnt}</strong>
                        </span>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            </div>

            {/* Recent Events table */}
            <div className="bg-white border border-slate-205 rounded-lg overflow-hidden shadow-2xs">
              <div className="px-5 py-4 border-b border-slate-200 bg-slate-50 flex items-center justify-between">
                <span className="text-xs font-bold text-slate-900 uppercase">Recent risk events</span>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs divide-y divide-slate-100">
                  <thead className="bg-slate-50/50 text-slate-400 font-semibold uppercase">
                    <tr>
                      <th className="px-5 py-3">Transaction ID</th>
                      <th className="px-5 py-3">Customer ID</th>
                      <th className="px-5 py-3 text-right">Amount</th>
                      <th className="px-5 py-3 text-center">Risk Score</th>
                      <th className="px-5 py-3 text-center">Action</th>
                      <th className="px-5 py-3">Pattern</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 bg-white">
                    {transactions.slice(0, 10).map((t) => (
                      <tr 
                        key={t.transaction_id}
                        onClick={() => selectTransaction(t.transaction_id)}
                        className="hover:bg-slate-50/60 cursor-pointer transition-colors"
                      >
                        <td className="px-5 py-3 font-mono font-bold text-blue-600">{t.transaction_id}</td>
                        <td className="px-5 py-3 font-mono text-slate-600">{t.customer_id}</td>
                        <td className="px-5 py-3 text-right font-semibold">₹{t.amount_inr.toLocaleString()}</td>
                        <td className="px-5 py-3 text-center">
                          <div className="inline-flex items-center space-x-1.5 font-bold font-mono">
                            <div className={`w-1.5 h-1.5 rounded-full ${t.scores.aggregate >= 75 ? 'bg-red-500' : t.scores.aggregate >= 40 ? 'bg-amber-500' : 'bg-emerald-500'}`}></div>
                            <span>{t.scores.aggregate.toFixed(0)}%</span>
                          </div>
                        </td>
                        <td className="px-5 py-3 text-center">
                          <span className={`px-2 py-0.5 rounded text-[10px] font-bold ${getDecisionBadge(t.decision)}`}>
                            {t.decision}
                          </span>
                        </td>
                        <td className="px-5 py-3 text-slate-550 capitalize font-medium">{t.pattern.replace("_", " ")}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

          </div>
        )}

        {/* TAB 2: TRANSACTIONS EXPLORER */}
        {activeTab === "transactions" && (
          <div className="space-y-4">
            <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-sm font-bold text-slate-900 mr-2">Transaction explorer database</span>
                {(["ALL", "ALLOW", "MONITOR", "STEP_UP_AUTH", "TEMPORARY_HOLD"] as const).map((dec) => (
                  <button
                    key={dec}
                    onClick={() => setDecisionFilter(dec)}
                    className={`px-2.5 py-1 rounded text-[10px] font-bold border transition-colors cursor-pointer ${
                      decisionFilter === dec
                        ? "bg-slate-900 text-white border-slate-900"
                        : "bg-white text-slate-600 border-slate-200 hover:bg-slate-50"
                    }`}
                  >
                    {dec}
                  </button>
                ))}
              </div>
              <div className="flex items-center gap-2">
                <div className="relative w-full md:w-64">
                  <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-2.5" />
                  <input
                    type="text"
                    value={searchTerm}
                    onChange={(e) => setSearchTerm(e.target.value)}
                    className="w-full bg-white border border-slate-200 rounded pl-8 pr-3 py-1.5 text-xs text-slate-800 placeholder-slate-400 focus:outline-none focus:border-blue-500"
                    placeholder="Query user, pattern, trans ID..."
                  />
                </div>
                <button
                  onClick={exportTransactionsCsv}
                  className="px-3 py-1.5 bg-white border border-slate-200 hover:bg-slate-50 text-slate-700 rounded text-xs font-semibold flex items-center space-x-1.5 cursor-pointer shrink-0"
                >
                  <Download className="w-3.5 h-3.5" />
                  <span>Export CSV</span>
                </button>
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg overflow-hidden shadow-2xs">
              <div className="overflow-x-auto max-h-[550px] overflow-y-auto">
                <table className="w-full text-left text-xs divide-y divide-slate-100">
                  <thead className="bg-slate-50 text-slate-500 font-semibold uppercase sticky top-0 border-b border-slate-200 z-10">
                    <tr>
                      <th className="px-5 py-3">Transaction</th>
                      <th className="px-5 py-3">Customer</th>
                      <th className="px-5 py-3 text-right">Amount</th>
                      <th className="px-5 py-3 text-center">Risk Score</th>
                      <th className="px-5 py-3 text-center">Outcome</th>
                      <th className="px-5 py-3">Pattern</th>
                      <th className="px-5 py-3">Timestamp</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 bg-white">
                    {filteredTxns.map((t) => (
                      <tr
                        key={t.transaction_id}
                        onClick={() => selectTransaction(t.transaction_id)}
                        className="hover:bg-slate-50/60 cursor-pointer transition-colors"
                      >
                        <td className="px-5 py-3 font-mono font-bold text-blue-600">{t.transaction_id}</td>
                        <td className="px-5 py-3 font-mono text-slate-600">{t.customer_id}</td>
                        <td className="px-5 py-3 text-right font-semibold">₹{t.amount_inr.toLocaleString()}</td>
                        <td className="px-5 py-3 text-center font-bold font-mono">{t.scores.aggregate.toFixed(0)}%</td>
                        <td className="px-5 py-3 text-center">
                          <span className={`px-2 py-0.5 rounded text-[10px] font-bold ${getDecisionBadge(t.decision)}`}>
                            {t.decision}
                          </span>
                        </td>
                        <td className="px-5 py-3 text-slate-600 capitalize">{(t.pattern || "normal").replace(/_/g, " ")}</td>
                        <td className="px-5 py-3 text-slate-500 font-mono">{t.timestamp.replace("T", " ").substring(0, 19)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}

        {/* TAB 3: INVESTIGATION VIEW */}
        {activeTab === "investigations" && (
          <div className="space-y-6">
            {selectedTxnId ? (
              <div className="space-y-6">
                
                {/* Header Information alert */}
                <div className="bg-white border border-slate-200 p-5 rounded-lg flex flex-col md:flex-row md:items-center justify-between gap-4 shadow-sm">
                  <div className="space-y-1">
                    <div className="flex items-center space-x-2">
                      <span className="font-mono text-sm font-bold text-slate-900">{selectedTxnId}</span>
                      <span className="w-1.5 h-1.5 rounded-full bg-slate-350"></span>
                      <span className="text-xs text-slate-500 font-semibold font-mono">User: {selectedTxnOfflineData?.customer_id}</span>
                    </div>
                    <div className="text-2xl font-black text-slate-900">₹{selectedTxnOfflineData?.amount_inr.toLocaleString()}</div>
                  </div>

                  <div className="flex flex-wrap items-center gap-4">
                    <div className="text-right">
                      <span className="block text-[10px] text-slate-400 font-semibold uppercase">Composite Risk</span>
                      <span className="text-2xl font-black font-mono text-slate-900">{selectedTxnOfflineData?.scores.aggregate.toFixed(0)} <span className="text-xs text-slate-400">/ 100</span></span>
                    </div>
                    <div>
                      <span className="block text-[10px] text-slate-400 font-semibold uppercase text-center mb-1">Decision</span>
                      <span className={`px-3 py-1 rounded text-xs font-bold ${getDecisionBadge(selectedTxnOfflineData?.decision || "")}`}>
                        {selectedTxnOfflineData?.decision}
                      </span>
                    </div>
                    <div className="flex items-center space-x-2">
                      <button
                        onClick={() => submitAnalystFeedback(selectedTxnId, "CONFIRMED_FRAUD")}
                        disabled={feedbackSubmitting}
                        className={`px-2.5 py-1.5 rounded text-[11px] font-bold border flex items-center space-x-1 cursor-pointer transition-colors ${
                          selectedTxnOfflineData?.analyst_feedback?.verdict === "CONFIRMED_FRAUD"
                            ? "bg-rose-600 text-white border-rose-600"
                            : "bg-white text-rose-700 border-rose-200 hover:bg-rose-50"
                        }`}
                      >
                        <ThumbsDown className="w-3 h-3" />
                        <span>Confirm Fraud</span>
                      </button>
                      <button
                        onClick={() => submitAnalystFeedback(selectedTxnId, "LEGITIMATE")}
                        disabled={feedbackSubmitting}
                        className={`px-2.5 py-1.5 rounded text-[11px] font-bold border flex items-center space-x-1 cursor-pointer transition-colors ${
                          selectedTxnOfflineData?.analyst_feedback?.verdict === "LEGITIMATE"
                            ? "bg-emerald-600 text-white border-emerald-600"
                            : "bg-white text-emerald-700 border-emerald-200 hover:bg-emerald-50"
                        }`}
                      >
                        <ThumbsUp className="w-3 h-3" />
                        <span>Mark Legit</span>
                      </button>
                      <button
                        onClick={exportInvestigationJson}
                        className="px-2.5 py-1.5 bg-white border border-slate-200 hover:bg-slate-50 text-slate-700 rounded text-[11px] font-semibold flex items-center space-x-1 cursor-pointer"
                        title="Export Case JSON"
                      >
                        <Download className="w-3 h-3" />
                        <span>Export</span>
                      </button>
                      {!investigationData && !isInvestigating ? (
                        <button
                          onClick={() => runAgentInvestigation(selectedTxnId)}
                          className="px-4 py-2 bg-blue-600 hover:bg-blue-500 text-white rounded text-xs font-bold flex items-center space-x-1.5 transition-colors cursor-pointer"
                        >
                          <Play className="w-3.5 h-3.5 fill-current" />
                          <span>Run Agent Investigation</span>
                        </button>
                      ) : (
                        <span className="text-xs text-slate-500 flex items-center font-medium bg-slate-100 border border-slate-200 px-3 py-1.5 rounded">
                          {isInvestigating ? "Running Agent..." : "Investigation Complete"}
                        </span>
                      )}
                    </div>
                  </div>
                </div>

                {/* Main Split Panels */}
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                  
                  {/* Left panel: Metadata, Rules, Baseline & SHAP explainer */}
                  <div className="space-y-6">
                    
                    {/* Metadata specs */}
                    <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
                      <span className="block text-[11px] font-bold text-slate-400 uppercase">Transaction metadata</span>
                      {selectedTxnOfflineData ? (
                        <table className="w-full text-xs">
                          <tbody className="divide-y divide-slate-100">
                            {[
                              { label: "Customer Profile", val: selectedTxnOfflineData.customer_id },
                              { label: "Merchant Reference", val: selectedTxnOfflineData.merchant_id },
                              { label: "Detected Typology", val: (investigationData?.final_memo?.detected_pattern || selectedTxnOfflineData.pattern || "normal").replace(/_/g, " ") },
                              { label: "Card Provider", val: `${selectedTxnOfflineData.payment_method.card_network.toUpperCase()} (${selectedTxnOfflineData.payment_method.type})` },
                              { label: "Infrastructure ID (Device)", val: selectedTxnOfflineData.device.device_id },
                              { label: "Dynamic IP Address", val: selectedTxnOfflineData.device.ip_hash },
                              { label: "Network Geo City", val: selectedTxnOfflineData.device.geo_city },
                              { label: "Timestamp", val: selectedTxnOfflineData.timestamp.replace("T", " ").substring(0, 19) }
                            ].map((row, rIdx) => (
                              <tr key={rIdx} className="hover:bg-slate-50/20">
                                <td className="py-2.5 text-slate-500 font-medium">{row.label}</td>
                                <td className="py-2.5 text-right font-mono font-semibold text-slate-800">{row.val}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      ) : (
                        <div className="text-xs text-slate-400 py-4 text-center">Metadata files unavailable.</div>
                      )}
                    </div>

                    {/* Component Model Consensus */}
                    {selectedTxnOfflineData && (
                      <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-3">
                        <div className="flex items-center justify-between">
                          <span className="text-[11px] font-bold text-slate-400 uppercase">Component Signals & Consensus</span>
                          {investigationData?.model_agreement && (
                            <span className="px-2 py-0.5 rounded text-[10px] font-bold bg-slate-100 text-slate-700">
                              {investigationData.model_agreement.status.replace(/_/g, " ")} ({investigationData.model_agreement.confidence_pct}%)
                            </span>
                          )}
                        </div>
                        <div className="space-y-2 text-xs">
                          {[
                            { name: "Heuristic Rules (20%)", score: selectedTxnOfflineData.scores.rules },
                            { name: "Isolation Forest (20%)", score: selectedTxnOfflineData.scores.iforest },
                            { name: "LightGBM (30%)", score: selectedTxnOfflineData.scores.lightgbm },
                            { name: "Entity Graph (30%)", score: selectedTxnOfflineData.scores.graph_score },
                          ].map((comp) => (
                            <div key={comp.name} className="space-y-1">
                              <div className="flex justify-between font-mono text-[11px]">
                                <span className="text-slate-600">{comp.name}</span>
                                <span className="font-bold text-slate-800">{comp.score.toFixed(1)}%</span>
                              </div>
                              <div className="bg-slate-100 h-2 rounded overflow-hidden">
                                <div
                                  className={`h-full rounded ${comp.score >= 75 ? "bg-rose-500" : comp.score >= 40 ? "bg-amber-500" : "bg-emerald-500"}`}
                                  style={{ width: `${Math.min(comp.score, 100)}%` }}
                                />
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}

                    {/* Triggered Policy Rules */}
                    <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-3">
                      <span className="block text-[11px] font-bold text-slate-400 uppercase">Triggered Heuristic Rules</span>
                      {(investigationData?.final_memo?.triggered_rules || selectedTxnOfflineData?.triggered_rules || []).length > 0 ? (
                        <div className="space-y-2 text-xs">
                          {(investigationData?.final_memo?.triggered_rules || selectedTxnOfflineData?.triggered_rules || []).map((rule) => (
                            <div key={rule.rule_id} className="p-2.5 bg-slate-50 border border-slate-200 rounded space-y-1">
                              <div className="flex items-center justify-between">
                                <span className="font-mono font-bold text-slate-800 text-[11px]">{rule.rule_id}</span>
                                <span className={`px-1.5 py-0.5 rounded text-[10px] font-bold ${
                                  rule.severity === "HIGH" ? "bg-rose-100 text-rose-700" : rule.severity === "MEDIUM" ? "bg-amber-100 text-amber-700" : "bg-slate-200 text-slate-700"
                                }`}>
                                  +{rule.points} pts · {rule.severity}
                                </span>
                              </div>
                              <p className="text-[11px] text-slate-600">{rule.description}</p>
                            </div>
                          ))}
                        </div>
                      ) : (
                        <div className="text-xs text-slate-400 py-2">No heuristic rule thresholds breached for this transaction.</div>
                      )}
                    </div>

                    {/* Customer Baseline Comparison */}
                    {investigationData?.baseline_comparison && (
                      <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-3">
                        <span className="block text-[11px] font-bold text-slate-400 uppercase">Customer Behavioral Baseline</span>
                        <div className="grid grid-cols-2 gap-3 text-xs">
                          <div className="bg-slate-50 p-2.5 rounded border border-slate-200">
                            <span className="text-[10px] text-slate-400 uppercase block">Historical Avg Ticket</span>
                            <span className="font-bold text-slate-800">₹{investigationData.baseline_comparison.historical_avg_amount_inr.toLocaleString()}</span>
                          </div>
                          <div className="bg-slate-50 p-2.5 rounded border border-slate-200">
                            <span className="text-[10px] text-slate-400 uppercase block">Ticket Multiplier</span>
                            <span className="font-bold text-slate-800">
                              {investigationData.baseline_comparison.amount_multiplier ? `${investigationData.baseline_comparison.amount_multiplier}x` : "First txn"}
                            </span>
                          </div>
                          <div className="bg-slate-50 p-2.5 rounded border border-slate-200">
                            <span className="text-[10px] text-slate-400 uppercase block">Prior Transactions</span>
                            <span className="font-bold text-slate-800">
                              {investigationData.baseline_comparison.past_transactions_count} ({investigationData.baseline_comparison.prior_fraud_count} fraud)
                            </span>
                          </div>
                          <div className="bg-slate-50 p-2.5 rounded border border-slate-200">
                            <span className="text-[10px] text-slate-400 uppercase block">Geo Novelty</span>
                            <span className={`font-bold ${investigationData.baseline_comparison.is_new_city ? "text-amber-700" : "text-emerald-700"}`}>
                              {investigationData.baseline_comparison.is_new_city ? "New City Alert" : "Known City"}
                            </span>
                          </div>
                        </div>
                      </div>
                    )}

                    {/* SHAP explanation */}
                    <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
                      <div className="flex items-center justify-between">
                        <span className="block text-[11px] font-bold text-slate-400 uppercase">Model Explanation (LightGBM)</span>
                        <span className="text-[10px] text-slate-400 italic">SHAP attribution strength</span>
                      </div>
                      
                      {investigationData ? (
                        <div className="space-y-3.5">
                          {investigationData.shap_attributions.slice(0, 8).map(([feature, val]) => (
                            <div key={feature} className="text-xs space-y-1">
                              <div className="flex justify-between font-mono text-[11px]">
                                <span className="text-slate-500">{feature}</span>
                                <span className={val > 0 ? "text-red-600 font-bold" : "text-emerald-600 font-bold"}>
                                  {val > 0 ? "+" : ""}{val.toFixed(4)}
                                </span>
                              </div>
                              <div className="bg-slate-100 h-2 rounded overflow-hidden flex">
                                {val > 0 ? (
                                  <div className="h-full bg-red-500 rounded-r" style={{ width: `${Math.min(val * 100, 100)}%` }}></div>
                                ) : (
                                  <div className="h-full bg-emerald-500 rounded-r" style={{ width: `${Math.min(Math.abs(val) * 100, 100)}%` }}></div>
                                )}
                              </div>
                            </div>
                          ))}
                        </div>
                      ) : (
                        <div className="text-xs text-slate-400 py-4 text-center">Run the agent investigation to extract active SHAP attribution values.</div>
                      )}
                    </div>

                  </div>

                  {/* Right panel: Graph visualization, AI assessment & Audit */}
                  <div className="space-y-6">
                    
                    {/* Entity Graph active sharing tree + Live Network Canvas */}
                    <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
                      <span className="block text-[11px] font-bold text-slate-400 uppercase">Connected Infrastructure (Entity Links)</span>
                      
                      {selectedTxnOfflineData ? (
                        <div className="space-y-4 text-xs">
                          <EntityGraphCanvas
                            nodes={txnGraph.nodes}
                            edges={txnGraph.edges}
                            highlightId={selectedTxnOfflineData.customer_id}
                            height={220}
                          />

                          <div className="grid grid-cols-2 gap-2.5">
                            <div className="bg-slate-50 p-2.5 border border-slate-200 rounded text-center">
                              <div className="text-[10px] text-slate-500 font-semibold uppercase">Linked Accounts</div>
                              <div className="text-base font-black text-slate-800 mt-0.5">
                                {investigationData?.graph_context
                                  ? investigationData.graph_context.linked_accounts_count
                                  : Math.max(0, txnGraph.nodes.filter(n => n.group === "customer" && n.id !== selectedTxnOfflineData.customer_id).length)}
                              </div>
                            </div>
                            <div className="bg-slate-50 p-2.5 border border-slate-200 rounded text-center">
                              <div className="text-[10px] text-slate-500 font-semibold uppercase">Entity Anomaly Score</div>
                              <div className="text-base font-black text-slate-800 mt-0.5">{selectedTxnOfflineData.scores.graph_score.toFixed(0)} <span className="text-xs text-slate-400">/100</span></div>
                            </div>
                          </div>
                        </div>
                      ) : (
                        <div className="text-xs text-slate-400 text-center py-4">No active entity graph relationships.</div>
                      )}
                    </div>

                    {/* AI Assessment Report */}
                    <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
                      <span className="block text-[11px] font-bold text-slate-400 uppercase">AI Investigation Assessment</span>
                      
                      {isInvestigating ? (
                        <div className="flex flex-col items-center py-8 space-y-3">
                          <div className="w-6 h-6 border-2 border-blue-500 border-t-white rounded-full animate-spin"></div>
                          <span className="text-xs text-slate-500">Compiling timeline evidence logs...</span>
                        </div>
                      ) : investigationData ? (
                        <div className="space-y-4 text-xs">
                          <div className="flex items-center space-x-4 bg-slate-50 p-2.5 border border-slate-200 rounded">
                            <div>
                              <span className="text-[10px] text-slate-400 block font-semibold uppercase">Evidence sources</span>
                              <span className="font-bold text-slate-800">
                                {(investigationData.final_memo.signals_evaluated || []).length} sources scanned
                              </span>
                            </div>
                            <div className="text-right ml-auto">
                              <span className="text-[10px] text-slate-400 block font-semibold uppercase">Confidence</span>
                              <span className="font-black text-slate-800">
                                {investigationData.model_agreement?.confidence_pct ?? investigationData.final_memo.confidence_pct ?? 90}%
                              </span>
                            </div>
                          </div>

                          <div className="space-y-1.5">
                            <span className="text-slate-500 font-bold block">Finding Report</span>
                            <div className="bg-slate-900 text-slate-200 font-mono text-[11px] p-3 border border-slate-950 rounded whitespace-pre-wrap leading-5 max-h-44 overflow-y-auto">
                              {investigationData.final_memo.analyst_memo}
                            </div>
                          </div>

                          {(investigationData.recommended_playbook || investigationData.final_memo.playbook || []).length > 0 && (
                            <div className="p-3 bg-emerald-50/60 border border-emerald-200 rounded space-y-1.5">
                              <span className="text-[10px] font-bold text-emerald-800 uppercase block">Recommended Analyst Playbook</span>
                              <ul className="space-y-1 text-[11px] text-slate-700 list-disc pl-4">
                                {(investigationData.recommended_playbook || investigationData.final_memo.playbook || []).map((step, i) => (
                                  <li key={i}>{step}</li>
                                ))}
                              </ul>
                            </div>
                          )}

                          {/* Counterfactual alerts */}
                          {investigationData.counterfactual_memo.recommended_changes && (
                            <div className="p-3 bg-blue-50/50 border border-blue-200 rounded text-xs space-y-2">
                              <span className="text-[10px] font-bold text-blue-800 uppercase flex items-center space-x-1">
                                <Info className="w-3.5 h-3.5" />
                                <span>Counterfactual safety logic</span>
                              </span>
                              <div className="space-y-1.5 font-mono text-[11px]">
                                {investigationData.counterfactual_memo.recommended_changes.slice(0, 3).map((ch) => (
                                  <div key={ch.feature} className="flex justify-between">
                                    <span className="text-slate-500 truncate w-36">{ch.feature}</span>
                                    <span className="text-slate-800 font-semibold">{ch.current_value} → <span className="text-emerald-700 font-bold">{ch.counterfactual_value}</span></span>
                                  </div>
                                ))}
                              </div>
                            </div>
                          )}
                        </div>
                      ) : (
                        <div className="text-xs text-slate-400 py-4 text-center">Run the agent investigation to trigger LLM risk analysis.</div>
                      )}
                    </div>

                    {/* Timeline audit log */}
                    <div className="bg-white border border-slate-200 rounded-lg p-5 space-y-4">
                      <span className="block text-[11px] font-bold text-slate-400 uppercase">Chronological verification audit trail</span>
                      {selectedTxnOfflineData ? (
                        <div className="space-y-3 pl-4 border-l border-slate-200 text-xs">
                          {[
                            { time: "0.0ms", event: "Transaction event payload received" },
                            { time: "0.2ms", event: `Leakage-free streaming extractor built attributes (Amount: ₹${selectedTxnOfflineData.amount_inr.toLocaleString()})` },
                            { time: "0.4ms", event: `NetworkX bipartite graph evaluated (${txnGraph.nodes.length} local neighborhood nodes)` },
                            { time: "1.3ms", event: `Models execution: Rules (${selectedTxnOfflineData.scores.rules.toFixed(0)}), IForest (${selectedTxnOfflineData.scores.iforest.toFixed(0)}), LGB (${selectedTxnOfflineData.scores.lightgbm.toFixed(0)})` },
                            { time: `${selectedTxnOfflineData.latency_ms ?? 4.5}ms`, event: `Composite Risk computed (${selectedTxnOfflineData.scores.aggregate.toFixed(1)}%) → ${selectedTxnOfflineData.decision}` }
                          ].map((step, sIdx) => (
                            <div key={sIdx} className="flex items-start justify-between">
                              <span className="text-slate-600 text-[11px] font-medium">{step.event}</span>
                              <span className="text-[10px] text-slate-400 font-mono pl-3">{step.time}</span>
                            </div>
                          ))}
                        </div>
                      ) : (
                        <div className="text-xs text-slate-400 py-4 text-center">Audit logs unavailable.</div>
                      )}
                    </div>

                  </div>

                </div>

              </div>
            ) : (
              <div className="py-20 text-center border-2 border-dashed border-slate-200 bg-white rounded-lg flex flex-col items-center justify-center space-y-2">
                <Shield className="w-8 h-8 text-slate-350" />
                <span className="text-sm font-semibold text-slate-500">No Transaction Selected</span>
                <p className="text-xs text-slate-400 max-w-xs leading-relaxed">
                  Select a transaction event tab from Recent Alerts or Transaction Explorer to run comprehensive triaging.
                </p>
              </div>
            )}
          </div>
        )}

        {/* TAB 4: MODELS OVERVIEW */}
        {activeTab === "models" && (
          <div className="space-y-6">
            <div className="bg-white border border-slate-200 p-5 rounded-lg space-y-4">
              <span className="block text-sm font-bold text-slate-900 pb-2 border-b border-slate-100">Ensemble Architecture Calibration</span>
              
              <div className="p-4 bg-slate-50 border border-slate-200 rounded flex flex-col md:flex-row items-center justify-between gap-6">
                {[
                  { name: "Static Rules", w: "20%" },
                  { name: "Isolation Forest", w: "20%" },
                  { name: "LightGBM Supervised", w: "30%" },
                  { name: "NetworkX Entity Graph", w: "30%" }
                ].map((item, idx) => (
                  <div key={idx} className="bg-white p-3 border border-slate-200 rounded text-center w-full md:w-36">
                    <span className="text-[10px] text-slate-400 block font-semibold uppercase">{item.name}</span>
                    <span className="text-xl font-black text-slate-800 block mt-1">{item.w}</span>
                  </div>
                ))}
              </div>

              <div className="text-xs text-slate-550 leading-relaxed max-w-2xl">
                The aggregate scoring aggregator dynamically evaluates rules-based overrides, unsupervised outliers, network graph links risk, and tree explainer gradient booster scores. Standard weighted combination executes in &lt; 10ms.
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
              <table className="w-full text-left text-xs divide-y divide-slate-100">
                <thead className="bg-slate-50 text-slate-500 uppercase">
                  <tr>
                    <th className="px-5 py-3">Component Type</th>
                    <th className="px-5 py-3">Purpose</th>
                    <th className="px-5 py-3 text-right">Standard Weight</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 bg-white">
                  <tr>
                    <td className="px-5 py-3 font-semibold text-slate-800">RuleEngine</td>
                    <td className="px-5 py-3 text-slate-500">Heuristics assessing velocity, device counts, and geographical location.</td>
                    <td className="px-5 py-3 text-right font-bold">20.0%</td>
                  </tr>
                  <tr>
                    <td className="px-5 py-3 font-semibold text-slate-800">AnomalyEngine (Isolation Forest)</td>
                    <td className="px-5 py-3 text-slate-500">Unsupervised isolation anomalies flagged relative to baseline cluster metrics.</td>
                    <td className="px-5 py-3 text-right font-bold">20.0%</td>
                  </tr>
                  <tr>
                    <td className="px-5 py-3 font-semibold text-slate-800">LightGBM Model</td>
                    <td className="px-5 py-3 text-slate-500">Supervised classification based on training label weights.</td>
                    <td className="px-5 py-3 text-right font-bold">30.0%</td>
                  </tr>
                  <tr>
                    <td className="px-5 py-3 font-semibold text-slate-800">EntityGraphEngine (NetworkX)</td>
                    <td className="px-5 py-3 text-slate-500">Node bipartite links tracing card sharing and network IP concentration.</td>
                    <td className="px-5 py-3 text-right font-bold">30.0%</td>
                  </tr>
                </tbody>
              </table>
            </div>

            {/* Policy & Ensemble What-If Simulator */}
            <div className="bg-white border border-slate-200 p-5 rounded-lg space-y-4">
              <div className="flex items-center justify-between border-b border-slate-100 pb-3">
                <div>
                  <span className="block text-sm font-bold text-slate-900">Policy & Weight What-If Simulator</span>
                  <span className="text-xs text-slate-500">Test alternative ensemble weights (must sum to 1.0) and action thresholds across loaded transactions.</span>
                </div>
              </div>

              <form onSubmit={runPolicySimulation} className="space-y-4 text-xs">
                <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                  {[
                    { key: "w_rules", label: "Rules Weight" },
                    { key: "w_iforest", label: "IForest Weight" },
                    { key: "w_lgb", label: "LightGBM Weight" },
                    { key: "w_graph", label: "Graph Weight" },
                  ].map((item) => (
                    <div key={item.key} className="space-y-1">
                      <label className="block text-[10px] font-bold text-slate-500 uppercase">{item.label}</label>
                      <input
                        type="number"
                        step="0.05"
                        min="0"
                        max="1"
                        value={simWeights[item.key as keyof typeof simWeights]}
                        onChange={(e) => setSimWeights({ ...simWeights, [item.key]: parseFloat(e.target.value) || 0 })}
                        className="w-full border border-slate-200 rounded px-2.5 py-1.5 font-mono"
                      />
                    </div>
                  ))}
                </div>

                <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                  <div className="space-y-1">
                    <label className="block text-[10px] font-bold text-slate-500 uppercase">Monitor Threshold</label>
                    <input
                      type="number"
                      value={simThresholds.monitor}
                      onChange={(e) => setSimThresholds({ ...simThresholds, monitor: parseFloat(e.target.value) || 0 })}
                      className="w-full border border-slate-200 rounded px-2.5 py-1.5 font-mono"
                    />
                  </div>
                  <div className="space-y-1">
                    <label className="block text-[10px] font-bold text-slate-500 uppercase">Step-Up Threshold</label>
                    <input
                      type="number"
                      value={simThresholds.step_up}
                      onChange={(e) => setSimThresholds({ ...simThresholds, step_up: parseFloat(e.target.value) || 0 })}
                      className="w-full border border-slate-200 rounded px-2.5 py-1.5 font-mono"
                    />
                  </div>
                  <div className="space-y-1">
                    <label className="block text-[10px] font-bold text-slate-500 uppercase">Hold Threshold</label>
                    <input
                      type="number"
                      value={simThresholds.hold}
                      onChange={(e) => setSimThresholds({ ...simThresholds, hold: parseFloat(e.target.value) || 0 })}
                      className="w-full border border-slate-200 rounded px-2.5 py-1.5 font-mono"
                    />
                  </div>
                  <div className="flex items-end">
                    <button
                      type="submit"
                      disabled={isSimulating}
                      className="w-full bg-slate-900 hover:bg-slate-800 text-white font-bold py-2 rounded text-xs cursor-pointer disabled:opacity-50"
                    >
                      {isSimulating ? "Simulating..." : "Run What-If Simulation"}
                    </button>
                  </div>
                </div>
              </form>

              {simError && (
                <div className="p-2.5 bg-rose-50 border border-rose-200 text-rose-700 rounded text-xs">{simError}</div>
              )}

              {simResult && (
                <div className="grid grid-cols-2 md:grid-cols-4 gap-3 pt-2 border-t border-slate-100 text-xs">
                  <div className="bg-slate-50 p-3 rounded border border-slate-200">
                    <span className="text-[10px] text-slate-400 uppercase block">Projected Mean Score</span>
                    <span className="text-base font-bold text-slate-900">{simResult.mean_risk_score}%</span>
                  </div>
                  <div className="bg-slate-50 p-3 rounded border border-slate-200">
                    <span className="text-[10px] text-slate-400 uppercase block">Holds / Step-Ups</span>
                    <span className="text-base font-bold text-slate-900">
                      {simResult.decision_distribution.TEMPORARY_HOLD} / {simResult.decision_distribution.STEP_UP_AUTH}
                    </span>
                  </div>
                  <div className="bg-slate-50 p-3 rounded border border-slate-200">
                    <span className="text-[10px] text-slate-400 uppercase block">Projected Operating Cost</span>
                    <span className="text-base font-bold text-slate-900">₹{simResult.operating_metrics.total_operating_cost_inr.toLocaleString()}</span>
                  </div>
                  <div className="bg-slate-50 p-3 rounded border border-slate-200">
                    <span className="text-[10px] text-slate-400 uppercase block">Delta vs Baseline</span>
                    <span className={`text-base font-bold ${simResult.operating_metrics.cost_delta_vs_baseline_inr <= 0 ? "text-emerald-700" : "text-rose-700"}`}>
                      {simResult.operating_metrics.cost_delta_vs_baseline_inr > 0 ? "+" : ""}₹{simResult.operating_metrics.cost_delta_vs_baseline_inr.toLocaleString()}
                    </span>
                  </div>
                </div>
              )}
            </div>
          </div>
        )}

        {/* TAB 5: EVALUATION */}
        {activeTab === "evaluation" && (
          <div className="space-y-6">
            <div className="bg-white border border-slate-200 p-5 rounded-lg space-y-2">
              <span className="block text-sm font-bold text-slate-900">Validation Benchmark Results</span>
              <p className="text-xs text-slate-500">
                Performance evaluations based on validation dataset (X: 20,000 samples, 1,990 frauds, 18,010 normals) before holdout splits.
              </p>
              <div className="p-3 bg-blue-50 border border-blue-200 text-blue-800 text-[11px] rounded flex items-center space-x-2">
                <Info className="w-4 h-4 shrink-0" />
                <span><strong>Validation Mode Alert:</strong> These benchmarks represent current validation bounds. Holdout metrics will be frozen once Phase 15.0 executes.</span>
              </div>
            </div>

            {/* Performance table */}
            {benchmark ? (
              <div className="bg-white border border-slate-200 rounded-lg overflow-hidden shadow-2xs">
                <table className="w-full text-left text-xs divide-y divide-slate-100">
                  <thead className="bg-slate-50 text-slate-450 uppercase">
                    <tr>
                      <th className="px-5 py-3">Model</th>
                      <th className="px-5 py-3 text-right">Precision</th>
                      <th className="px-5 py-3 text-right">Recall</th>
                      <th className="px-5 py-3 text-right">F1-Score</th>
                      <th className="px-5 py-3 text-right">PR-AUC</th>
                      <th className="px-5 py-3 text-right">ROC-AUC</th>
                      <th className="px-5 py-3 text-right">Med Latency (ms)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 bg-white">
                    {Object.entries(benchmark).map(([model_name, scores]) => (
                      <tr key={model_name} className="hover:bg-slate-50/20">
                        <td className="px-5 py-3 font-semibold text-slate-800">{model_name}</td>
                        <td className="px-5 py-3 text-right font-mono text-slate-600">{scores.precision.toFixed(4)}</td>
                        <td className="px-5 py-3 text-right font-mono text-slate-600">{scores.recall.toFixed(4)}</td>
                        <td className="px-5 py-3 text-right font-mono text-slate-600">{scores.f1.toFixed(4)}</td>
                        <td className="px-5 py-3 text-right font-mono text-slate-600">{scores.pr_auc.toFixed(4)}</td>
                        <td className="px-5 py-3 text-right font-mono text-slate-600">{scores.roc_auc.toFixed(4)}</td>
                        <td className="px-5 py-3 text-right font-mono text-slate-600">{(scores.latency_med).toFixed(4)} ms</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="bg-white border p-6 text-center text-xs text-slate-450 rounded-lg">Performance details report not generated yet.</div>
            )}

            {/* Cost Sensitivity Curve */}
            {costSensitivity ? (
              <div className="bg-white border border-slate-205 p-5 rounded-lg space-y-4">
                <div>
                  <span className="block text-xs font-bold text-slate-900 uppercase">Friction review cost evaluation</span>
                  <div className="grid grid-cols-2 lg:grid-cols-4 gap-4 mt-3">
                    <div className="self-center">
                      <span className="text-[10px] text-slate-400 block font-semibold uppercase">Friction rate (INR/FP)</span>
                      <span className="text-sm font-bold text-slate-800">₹{costSensitivity.unit_fp_cost_inr.toLocaleString()}</span>
                    </div>
                    <div className="self-center">
                      <span className="text-[10px] text-slate-400 block font-semibold uppercase">Optimal risk threshold</span>
                      <span className="text-sm font-bold text-slate-800">{costSensitivity.optimal_threshold}%</span>
                    </div>
                    <div className="self-center">
                      <span className="text-[10px] text-slate-400 block font-semibold uppercase">Min total cost</span>
                      <span className="text-sm font-bold text-slate-800">₹{costSensitivity.minimum_operating_cost_inr.toLocaleString()}</span>
                    </div>
                    <div className="self-center">
                      <span className="text-[10px] text-slate-400 block font-semibold uppercase">Total Savings</span>
                      <span className="text-sm font-bold text-slate-800 text-emerald-600">₹{costSensitivity.savings_inr.toLocaleString()}</span>
                    </div>
                  </div>
                </div>

                <div className="border-t border-slate-100 pt-4">
                  <span className="block text-[11px] font-bold text-slate-405 uppercase mb-3">Threshold sensitivity curve table</span>
                  <div className="overflow-x-auto max-h-60 overflow-y-auto">
                    <table className="w-full text-left text-xs divide-y divide-slate-100">
                      <thead className="bg-slate-50 text-slate-450 uppercase sticky top-0 bg-white">
                        <tr>
                          <th className="px-4 py-2">Threshold</th>
                          <th className="px-4 py-2 text-right">FP Expense</th>
                          <th className="px-4 py-2 text-right">FN Loss</th>
                          <th className="px-4 py-2 text-right">Total Cost</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 bg-white">
                        {costSensitivity.threshold_curves.slice(0, 15).map((curve) => (
                          <tr key={curve.threshold} className={curve.threshold === costSensitivity.optimal_threshold ? "bg-blue-50/40" : "hover:bg-slate-50/20"}>
                            <td className="px-4 py-2 font-mono font-bold text-slate-800">{curve.threshold}%</td>
                            <td className="px-4 py-2 text-right font-mono text-slate-650">₹{curve.false_positive_expense_inr.toLocaleString()}</td>
                            <td className="px-4 py-2 text-right font-mono text-slate-650">₹{curve.false_negative_loss_inr.toLocaleString()}</td>
                            <td className="px-4 py-2 text-right font-mono font-bold text-slate-800">₹{curve.total_cost_inr.toLocaleString()}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            ) : (
              <div className="bg-white border p-6 text-center text-xs text-slate-450 rounded-lg">Cost reports loading...</div>
            )}
          </div>
        )}

      </main>

      {/* FOOTER */}
      <footer className="w-full max-w-6xl mx-auto px-6 py-6 border-t border-slate-205 flex items-center justify-between text-xs text-slate-400">
        <span>SentinAI &copy; 2026 Admin Portal</span>
        <span>Validation Split active</span>
      </footer>

      {/* DEVELOPER TOOLS SLIDE-OUT PANEL */}
      {isDevToolsOpen && (
        <div className="fixed inset-0 z-50 bg-black/35 backdrop-blur-xs flex justify-end">
          <div className="w-full max-w-md bg-white h-full shadow-xl flex flex-col p-6 animate-slide-in">
            <div className="flex items-center justify-between pb-4 border-b border-slate-100">
              <div className="flex items-center space-x-2">
                <Sliders className="w-4 h-4 text-blue-600" />
                <span className="text-sm font-bold text-slate-900">Developer Tools / Sandbox</span>
              </div>
              <button 
                onClick={() => setIsDevToolsOpen(false)}
                className="p-1 hover:bg-slate-100 rounded text-slate-400 hover:text-slate-600 cursor-pointer"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            <div className="flex-1 overflow-y-auto py-4 space-y-5 text-xs">
              <div className="p-3 bg-blue-50 border border-blue-200 text-blue-800 rounded">
                <span className="block font-semibold">Offline Development Sandbox</span>
                <p className="mt-1 leading- relaxed">
                  Manually build and inject simulated events to trace rules overrides, anomaly threshold limits, and policy actions.
                </p>
              </div>

              {/* Profiles */}
              <div className="space-y-2">
                <span className="block text-slate-500 font-bold uppercase">Pre-configured simulator profiles</span>
                <div className="flex flex-wrap gap-2">
                  {[
                    { label: "Normal transaction", profile: "normal" },
                    { label: "Velocity Spike", profile: "velocity_spike" },
                    { label: "Shared Device Abuse", profile: "shared_device" }
                  ].map((pOpt) => (
                    <button
                      key={pOpt.profile}
                      type="button"
                      onClick={() => applyPresetProfile(pOpt.profile)}
                      className={`px-3 py-1.5 border rounded text-[11px] font-semibold transition-all cursor-pointer ${sandboxPattern === pOpt.profile ? "btn bg-blue-50 border-blue-450 text-blue-700" : "bg-white border-slate-200 hover:bg-slate-50 text-slate-500"}`}
                    >
                      {pOpt.label}
                    </button>
                  ))}
                </div>
              </div>

              {/* Form */}
              <form onSubmit={submitSandboxTransaction} className="space-y-4">
                <div className="space-y-1">
                  <label className="block font-bold text-slate-500 uppercase">Customer ID Reference</label>
                  <input 
                    type="text" 
                    value={sandboxCustId}
                    onChange={(e) => setSandboxCustId(e.target.value)}
                    className="w-full bg-white border border-slate-200 rounded px-3 py-2 text-xs focus:outline-none focus:border-blue-500" 
                    required
                  />
                </div>

                <div className="grid grid-cols-2 gap-4">
                  <div className="space-y-1">
                    <label className="block font-bold text-slate-500 uppercase">Amount (INR)</label>
                    <input 
                      type="number" 
                      value={sandboxAmount}
                      onChange={(e) => setSandboxAmount(e.target.value)}
                      className="w-full bg-white border border-slate-200 rounded px-3 py-2 text-xs focus:outline-none focus:border-blue-500" 
                      required
                    />
                  </div>
                  <div className="space-y-1">
                    <label className="block font-bold text-slate-500 uppercase">Location City</label>
                    <input 
                      type="text" 
                      value={sandboxCity}
                      onChange={(e) => setSandboxCity(e.target.value)}
                      className="w-full bg-white border border-slate-200 rounded px-3 py-2 text-xs focus:outline-none focus:border-blue-500" 
                      required
                    />
                  </div>
                </div>

                <button 
                  type="submit" 
                  disabled={isSubmittingSandbox}
                  className="w-full bg-blue-600 hover:bg-blue-500 text-white font-bold py-2 rounded text-xs transition-colors flex items-center justify-center space-x-1 border border-blue-400/20 cursor-pointer disabled:opacity-50"
                >
                  <Send className="w-3.5 h-3.5" />
                  <span>{isSubmittingSandbox ? "Injecting..." : "Inject event sandbox"}</span>
                </button>
              </form>

              {sandboxAlert && (
                <div className={`p-3 border rounded leading-relaxed text-xs flex items-start space-x-2 ${sandboxAlert.type === "success" ? "bg-emerald-50 border-emerald-200 text-emerald-800" : "bg-red-50 border-red-200 text-red-800"}`}>
                  <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                  <span>{sandboxAlert.msg}</span>
                </div>
              )}

              {liveDetectResult && (
                <div className="p-3.5 bg-slate-50 border border-slate-200 rounded space-y-3 text-xs">
                  <div className="flex items-center justify-between">
                    <span className="font-bold text-slate-800 uppercase text-[10px]">Live Detection Inspector</span>
                    <span className="font-mono text-[10px] text-slate-500">{liveDetectResult.latency_ms} ms</span>
                  </div>

                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className={`px-2 py-0.5 rounded text-[10px] font-bold ${getDecisionBadge(liveDetectResult.decision)}`}>
                      {liveDetectResult.decision}
                    </span>
                    <span className="px-2 py-0.5 rounded text-[10px] font-mono bg-slate-200 text-slate-800">
                      {liveDetectResult.detected_pattern}
                    </span>
                    <span className="px-2 py-0.5 rounded text-[10px] font-mono bg-blue-100 text-blue-800">
                      {liveDetectResult.risk_tier}
                    </span>
                  </div>

                  {liveDetectResult.triggered_rules.length > 0 && (
                    <div className="space-y-1">
                      <span className="text-[10px] font-bold text-slate-500 uppercase block">Triggered Rules</span>
                      <div className="flex flex-wrap gap-1">
                        {liveDetectResult.triggered_rules.map((r) => (
                          <span key={r.rule_id} className="px-1.5 py-0.5 bg-rose-100 text-rose-800 rounded font-mono text-[10px]">
                            {r.rule_id} (+{r.points})
                          </span>
                        ))}
                      </div>
                    </div>
                  )}

                  {liveDetectResult.top_shap_drivers.length > 0 && (
                    <div className="space-y-1">
                      <span className="text-[10px] font-bold text-slate-500 uppercase block">Top SHAP Drivers</span>
                      {liveDetectResult.top_shap_drivers.slice(0, 4).map((d) => (
                        <div key={d.feature} className="flex justify-between font-mono text-[10px]">
                          <span className="text-slate-600">{d.feature}={String(d.value)}</span>
                          <span className={d.shap_value > 0 ? "text-rose-600 font-bold" : "text-emerald-600 font-bold"}>
                            {d.shap_value > 0 ? "+" : ""}{d.shap_value.toFixed(3)}
                          </span>
                        </div>
                      ))}
                    </div>
                  )}

                  <button
                    type="button"
                    onClick={() => {
                      setIsDevToolsOpen(false);
                      selectTransaction(liveDetectResult.transaction_id);
                    }}
                    className="w-full py-1.5 bg-white border border-slate-300 hover:bg-slate-100 rounded text-[11px] font-bold text-slate-800 cursor-pointer"
                  >
                    Inspect {liveDetectResult.transaction_id} in Investigations →
                  </button>
                </div>
              )}
            </div>
          </div>
        </div>
      )}

    </div>
  );
}

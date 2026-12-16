import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from sklearn.metrics import (
    precision_recall_fscore_support,
    average_precision_score,
    roc_auc_score,
    confusion_matrix
)

def compute_metrics(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> Dict[str, float]:
    """
    Compute base model metrics for a given subset.
    Tied score comparisons are explicitly evaluated as >= threshold.
    """
    y_pred = (y_score >= threshold).astype(int)
    
    # Calculate precision, recall, f1
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='binary', zero_division=0
    )
    
    # Confusion matrix to derive FPR and FNR
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    
    # Probabilistic metrics
    # Note: caller must guarantee at least BOTH classes exist to prevent ValueError or undefined outputs.
    pr_auc = float(average_precision_score(y_true, y_score / 100.0))
    roc_auc = float(roc_auc_score(y_true, y_score / 100.0))

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fpr": fpr,
        "fnr": fnr,
        "pr_auc": pr_auc,
        "roc_auc": roc_auc
    }

def generate_block_bootstrap_indices(
    n_samples: int, 
    block_size: int, 
    random_state: np.random.RandomState
) -> np.ndarray:
    """
    Generates contiguous block bootstrap indices fixing effective replicate size.
    Samples blocks with replacement until >= n_samples, then truncates exactly to n_samples.
    If block_size == 1, it behaves identically to independent row bootstrap.
    
    Precondition: The source array mapped by these indices MUST be strictly chronological
    for contiguous block resampling to have temporal validity.
    """
    if not isinstance(block_size, int) or block_size < 1 or block_size > n_samples:
        raise ValueError(f"block_size must be a valid integer between 1 and n_samples ({n_samples}), got {block_size}")

    
    n_blocks_needed = int(np.ceil(n_samples / block_size))
    
    # Valid start indices for blocks
    max_start_idx = n_samples - block_size
    if max_start_idx < 0:
        max_start_idx = 0
        
    start_indices = random_state.randint(0, max_start_idx + 1, size=n_blocks_needed)
    
    # Build complete index list
    sampled_indices = []
    for start_idx in start_indices:
        sampled_indices.extend(range(start_idx, start_idx + block_size))
        
    # Truncate to exact original length
    return np.array(sampled_indices[:n_samples])

class PairedBootstrapEvaluator:
    """
    Evaluates metrics and confidence intervals for multiple model variants simultaneously, 
    preserving paired indices across variants to maintain strict comparability.
    """
    def __init__(
        self,
        n_bootstraps: int = 1000,
        block_size: int = 1,
        seed: int = 42,
        ci_level: float = 0.95
    ):
        if not isinstance(n_bootstraps, int) or n_bootstraps <= 0:
            raise ValueError(f"n_bootstraps must be a positive integer, got {n_bootstraps}")
        if not isinstance(ci_level, float) or not (0.0 < ci_level < 1.0):
            raise ValueError(f"ci_level must be strictly between 0 and 1, got {ci_level}")
            
        self.n_bootstraps = n_bootstraps
        self.block_size = block_size
        self.seed = seed
        self.ci_level = ci_level
        self.lower_pct = (1.0 - ci_level) / 2.0 * 100
        self.upper_pct = (1.0 + ci_level) / 2.0 * 100
        
    def evaluate(
        self, 
        y_true: np.ndarray, 
        model_scores: Dict[str, np.ndarray], 
        model_thresholds: Dict[str, float]
    ) -> Dict[str, Any]:
        """
        Run the paired bootstrap evaluation across all configured models.
        """
        # Strict input verification
        if not isinstance(y_true, np.ndarray) or y_true.ndim != 1:
            raise ValueError("y_true must be a 1D numpy array.")
            
        n_samples = len(y_true)
        if n_samples == 0:
            raise ValueError("y_true cannot be empty.")
            
        unique_labels = set(np.unique(y_true).tolist())
        if not unique_labels.issubset({0, 1, 0.0, 1.0}):
            raise ValueError(f"y_true must contain only binary labels (0 or 1), got {unique_labels}")
            
        if not model_scores:
            raise ValueError("model_scores cannot be empty.")
            
        variants = list(model_scores.keys())
        for var in variants:
            if var not in model_thresholds:
                raise ValueError(f"Missing explicit threshold mapping for variant '{var}'.")
                
            thresh = model_thresholds[var]
            if isinstance(thresh, bool) or not isinstance(thresh, (int, float)):
                raise ValueError(f"Threshold for variant '{var}' must be a numeric value, not {type(thresh).__name__}.")
            if not np.isfinite(thresh):
                raise ValueError(f"Threshold for variant '{var}' must be finite.")
                
            scores = model_scores[var]
            if not isinstance(scores, np.ndarray) or scores.ndim != 1:
                raise ValueError(f"Scores for variant '{var}' must be a 1D numpy array.")
            if not np.issubdtype(scores.dtype, np.number) or isinstance(scores.dtype.type, np.bool_):
                raise ValueError(f"Scores for variant '{var}' must be numeric.")
            if len(scores) != n_samples:
                raise ValueError(f"Score length mismatch for variant '{var}'. Expected {n_samples}, got {len(scores)}")
            if not np.all(np.isfinite(scores)):
                raise ValueError(f"Scores for variant '{var}' contain non-finite values (NaN/Inf).")
            
        rng = np.random.RandomState(self.seed)
        
        # Structure to track all metric outcomes per model per replicate
        tracked_metrics = {
            var: {m: [] for m in ["precision", "recall", "f1", "fpr", "fnr", "pr_auc", "roc_auc"]}
            for var in variants
        }
        
        # Track paired differences (ModelA - ModelB) for comparative statistical power
        # Format: (var_a, var_b): {metric: [diff_val...]}
        tracked_diffs = {}
        for i in range(len(variants)):
            for j in range(i + 1, len(variants)):
                pair_key = f"{variants[i]}_minus_{variants[j]}"
                tracked_diffs[pair_key] = {m: [] for m in ["pr_auc", "roc_auc", "f1", "fpr"]}
        
        usable_replicates = 0
        skipped_replicates = 0
        
        for _ in range(self.n_bootstraps):
            indices = generate_block_bootstrap_indices(n_samples, self.block_size, rng)
            y_true_samp = y_true[indices]
            
            # Skip if replicate doesn't contain both classes (prevents AUC failure / 0 div)
            if len(np.unique(y_true_samp)) < 2:
                skipped_replicates += 1
                continue
                
            usable_replicates += 1
            
            # Temporary store for this replicate to compute paired diffs safely
            rep_temp = {}
            
            for var in variants:
                scores_samp = model_scores[var][indices]
                thresh = model_thresholds[var]
                
                rep_metrics = compute_metrics(y_true_samp, scores_samp, thresh)
                rep_temp[var] = rep_metrics
                
                for k, v in rep_metrics.items():
                    tracked_metrics[var][k].append(v)
            
            # Record paired diffs
            for i in range(len(variants)):
                for j in range(i + 1, len(variants)):
                    pair_key = f"{variants[i]}_minus_{variants[j]}"
                    for m in ["pr_auc", "roc_auc", "f1", "fpr"]:
                        v_a = rep_temp[variants[i]][m]
                        v_b = rep_temp[variants[j]][m]
                        tracked_diffs[pair_key][m].append(v_a - v_b)
                        
        if usable_replicates == 0:
            raise RuntimeError("No usable replicates formed (all samples lacked diverse classes).")

        usable_fraction = (usable_replicates / self.n_bootstraps) if self.n_bootstraps > 0 else 0.0

        # Compile Report
        report = {
            "metadata": {
                "n_samples_orig": n_samples,
                "requested_replicates": self.n_bootstraps,
                "usable_replicates": usable_replicates,
                "usable_fraction": float(usable_fraction),
                "skipped_replicates": skipped_replicates,
                "skip_reason": "Replicates lacked both positive and negative labels for AUC calculation." if skipped_replicates > 0 else None,
                "unreliable_ci_warning": bool(usable_fraction < 0.5 or usable_replicates < 10),
                "block_size": self.block_size,
                "seed": self.seed,
                "ci_level": self.ci_level,
                "resampling_method": "independent_row" if self.block_size == 1 else "fixed_size_contiguous_block"
            },
            "models": {},
            "paired_differences": {}
        }
        
        # Format model CIs
        for var in variants:
            report["models"][var] = {}
            for metric, vals in tracked_metrics[var].items():
                v_arr = np.array(vals)
                report["models"][var][metric] = {
                    "mean": float(np.mean(v_arr)),
                    "ci_lower": float(np.percentile(v_arr, self.lower_pct)),
                    "ci_upper": float(np.percentile(v_arr, self.upper_pct))
                }
                
        # Format paired diff CIs
        for pair_key, diff_dict in tracked_diffs.items():
            report["paired_differences"][pair_key] = {}
            for metric, vals in diff_dict.items():
                v_arr = np.array(vals)
                report["paired_differences"][pair_key][metric] = {
                    "mean_diff": float(np.mean(v_arr)),
                    "ci_lower": float(np.percentile(v_arr, self.lower_pct)),
                    "ci_upper": float(np.percentile(v_arr, self.upper_pct)),
                    # Statistically significant if CI doesn't cross zero
                    "significant": bool((np.percentile(v_arr, self.lower_pct) > 0) or (np.percentile(v_arr, self.upper_pct) < 0))
                }
                
        return report


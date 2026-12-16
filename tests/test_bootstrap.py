import pytest
import numpy as np

from evaluation.bootstrap import (
    compute_metrics,
    generate_block_bootstrap_indices,
    PairedBootstrapEvaluator
)

def test_generate_block_bootstrap_size_preservation():
    """Verify resampling always produces exact sample size and respects bounding logic."""
    rng = np.random.RandomState(42)
    n_samples = 1500
    
    # 1. Independent bootstrap (size 1)
    ind_1 = generate_block_bootstrap_indices(n_samples, 1, rng)
    assert len(ind_1) == n_samples
    assert ind_1.min() >= 0
    assert ind_1.max() < n_samples
    
    # 2. Block bootstrap
    ind_block = generate_block_bootstrap_indices(n_samples, 100, rng)
    assert len(ind_block) == n_samples
    assert ind_block.max() < n_samples
    
    # The first 100 elements should be contiguous because they come from the first block
    # (unless exactly truncated there, but n=1500, block=100 so it splits evenly)
    assert ind_block[1] == ind_block[0] + 1
    
    # 3. Non-divisible block bootstrap truncation
    ind_non_divisible = generate_block_bootstrap_indices(n_samples, 110, rng)
    assert len(ind_non_divisible) == n_samples

def test_invalid_block_configuration():
    rng = np.random.RandomState(42)
    with pytest.raises(ValueError, match="block_size must be a valid integer between"):
        generate_block_bootstrap_indices(10, 11, rng)
    with pytest.raises(ValueError, match="block_size must be a valid integer between"):
        generate_block_bootstrap_indices(10, -1, rng)

def test_missing_or_invalid_inputs():
    """Verify strict evaluator initialization and execution protections."""
    with pytest.raises(ValueError, match="n_bootstraps must be a positive integer"):
        PairedBootstrapEvaluator(n_bootstraps=0)
    with pytest.raises(ValueError, match="ci_level must be strictly between 0 and 1"):
        PairedBootstrapEvaluator(ci_level=1.5)

    evaluator = PairedBootstrapEvaluator()
    with pytest.raises(ValueError, match="y_true must be a 1D numpy array"):
        evaluator.evaluate("bad_y", {"A": np.array([1])}, {"A": 50.0})
        
    with pytest.raises(ValueError, match="y_true cannot be empty"):
        evaluator.evaluate(np.array([]), {"A": np.array([])}, {"A": 50.0})
        
    with pytest.raises(ValueError, match="y_true must contain only binary labels"):
        evaluator.evaluate(np.array([1, 2, 3]), {"A": np.array([50, 50, 50])}, {"A": 50.0})
        
    with pytest.raises(ValueError, match="model_scores cannot be empty"):
        evaluator.evaluate(np.array([0, 1]), {}, {})
        
    with pytest.raises(ValueError, match="Missing explicit threshold mapping"):
        evaluator.evaluate(np.array([0, 1]), {"A": np.array([10, 20])}, {})
        
    with pytest.raises(ValueError, match="must be a numeric value"):
        evaluator.evaluate(np.array([0, 1]), {"A": np.array([10, 20])}, {"A": True})
        
    with pytest.raises(ValueError, match="must be a numeric value"):
        evaluator.evaluate(np.array([0, 1]), {"A": np.array([10, 20])}, {"A": "50.0"})

    with pytest.raises(ValueError, match="must be a 1D numpy array"):
        evaluator.evaluate(np.array([0, 1]), {"A": [[10, 20]]}, {"A": 50.0})

    with pytest.raises(ValueError, match="must be numeric"):
        evaluator.evaluate(np.array([0, 1]), {"A": np.array([True, False])}, {"A": 50.0})

    with pytest.raises(ValueError, match="Score length mismatch"):
        evaluator.evaluate(np.array([0, 1]), {"A": np.array([10])}, {"A": 50.0})

    with pytest.raises(ValueError, match="non-finite values"):
        evaluator.evaluate(np.array([0, 1]), {"A": np.array([np.nan, 20])}, {"A": 50.0})

def test_paired_bootstrap_identical_pairing_and_metrics():
    """Verify variants receive identical row samples and correct baseline metric behaviors."""
    y_true = np.array([0, 1, 0, 1, 0, 0, 1, 0, 1, 0])
    
    # Model A perfectly predicts
    score_A = np.array([10, 90, 15, 85, 20, 25, 95, 30, 80, 5])
    # Model B perfectly wrong
    score_B = np.array([90, 10, 85, 15, 95, 80, 5, 100, 20, 99])
    
    evaluator = PairedBootstrapEvaluator(n_bootstraps=50, block_size=2, seed=123)
    
    # Ensure ties are strictly classified based on >=
    # Model A: 50.0 threshold is strictly passed by True arrays. 
    report = evaluator.evaluate(
        y_true,
        model_scores={"Model_A": score_A, "Model_B": score_B},
        model_thresholds={"Model_A": 50.0, "Model_B": 50.0}
    )
    
    meta = report["metadata"]
    assert meta["n_samples_orig"] == 10
    assert meta["requested_replicates"] == 50
    assert meta["usable_replicates"] <= 50 # Some might lack both classes occasionally in small pools
    
    # Check Model A is flawless
    mA = report["models"]["Model_A"]
    assert mA["roc_auc"]["mean"] == 1.0
    assert mA["f1"]["mean"] == 1.0
    
    # Check paired diff mapping perfectly reflects model distances
    diff = report["paired_differences"]["Model_A_minus_Model_B"]
    assert diff["roc_auc"]["mean_diff"] == 1.0
    assert diff["roc_auc"]["significant"] == True

def test_threshold_ties_resolution():
    """Verify tied threshold correctly classified."""
    # Strict score == threshold
    y_true = np.array([0, 1, 1, 0])
    score = np.array([10, 50, 50, 20])
    # Threshold exactly 50.0. The '50' scores should be positive (1), perfectly evaluating F1.
    result = compute_metrics(y_true, score, 50.0)
    assert result["f1"] == 1.0

def test_missing_class_graceful_skipping():
    """Verify that when a random replicate selects only all-zeros or all-ones, it skips safely."""
    # Highly skewed
    y_true = np.array([0]*99 + [1])
    score = np.array([10]*99 + [90])
    
    evaluator = PairedBootstrapEvaluator(n_bootstraps=50, block_size=1, seed=42)
    report = evaluator.evaluate(y_true, {"Model": score}, {"Model": 50.0})
    
    assert report["metadata"]["skipped_replicates"] > 0
    assert report["metadata"]["usable_replicates"] > 0 
    assert report["metadata"]["usable_replicates"] + report["metadata"]["skipped_replicates"] == 50

def test_determinism():
    """Verify execution with identical seeds returns identical CIs."""
    y_true = np.array([0, 1, 0, 1, 0] * 20)
    score = np.random.RandomState(1).rand(100) * 100
    
    evaluator_1 = PairedBootstrapEvaluator(n_bootstraps=20, seed=999)
    report_1 = evaluator_1.evaluate(y_true, {"Model": score}, {"Model": 50.0})
    
    evaluator_2 = PairedBootstrapEvaluator(n_bootstraps=20, seed=999)
    report_2 = evaluator_2.evaluate(y_true, {"Model": score}, {"Model": 50.0})
    
    assert report_1["models"]["Model"]["roc_auc"]["mean"] == report_2["models"]["Model"]["roc_auc"]["mean"]

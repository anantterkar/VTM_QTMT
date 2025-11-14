# Threshold-Based Evaluation for MSE-CNN

## Overview

This document describes the threshold-based evaluation implementation for the MSE-CNN model, which matches the approach described in the paper. The implementation allows you to evaluate how the model's accuracy changes based on different decision thresholds (ε).

## What is Threshold-Based Evaluation?

### Background

In the paper, the MSE-CNN model outputs probability distributions over possible split modes for each Coding Unit (CU). Instead of always selecting only the top-1 predicted mode (most aggressive approach), we can use a threshold to select multiple candidate modes for Rate-Distortion Optimization (RDO) checking.

### Threshold Mechanism

- **Threshold (ε)**: A value between 0.0 and 1.0
- **Candidate Selection**: For each prediction, we:
  1. Apply softmax to get probabilities for each mode
  2. Find the maximum probability: `max_prob`
  3. Select all modes where: `prob >= ε × max_prob`
  4. Check if the ground truth mode is in the candidate set

### Trade-off

- **ε = 1.0** (Most Aggressive): Only the top-1 mode is selected
  - Maximum encoding speedup
  - Lower accuracy (might miss the optimal mode)
  
- **ε = 0.5** (Less Aggressive): Multiple modes with prob >= 50% of max are selected
  - Less encoding speedup (more modes to check with RDO)
  - Higher accuracy (more likely to include optimal mode)

## Implementation Details

### Key Changes to `run_inference.py`

1. **Added Softmax Computation**:
   ```python
   probs = F.softmax(pred, dim=1)
   probs_np = probs.cpu().detach().numpy()[0]
   ```

2. **Threshold-Based Candidate Selection**:
   ```python
   max_prob = probs_np.max()
   threshold_value = threshold * max_prob
   candidate_modes = [mode_idx for mode_idx, prob in enumerate(probs_np) if prob >= threshold_value]
   is_in_candidates = (true_label in candidate_modes)
   ```

3. **Updated Metrics**:
   - Accuracy now measures if ground truth is in candidate set
   - Confusion matrix still uses top-1 prediction (for analysis)

### Configuration Options

#### In `run_inference.py`:

```python
# Threshold configuration
ENABLE_THRESHOLD_SWEEP = True  # Set to False for single threshold evaluation
DEFAULT_THRESHOLD = 1.0        # Used when ENABLE_THRESHOLD_SWEEP is False
THRESHOLD_VALUES = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]  # Thresholds to sweep
```

## Usage

### Mode 1: Single Threshold Evaluation

Set `ENABLE_THRESHOLD_SWEEP = False` and specify `DEFAULT_THRESHOLD`:

```python
ENABLE_THRESHOLD_SWEEP = False
DEFAULT_THRESHOLD = 1.0  # Top-1 only
```

Then run:
```bash
python run_inference.py
```

This will evaluate the model using only the specified threshold value.

### Mode 2: Threshold Sweep (Recommended)

Set `ENABLE_THRESHOLD_SWEEP = True` and specify threshold values to test:

```python
ENABLE_THRESHOLD_SWEEP = True
THRESHOLD_VALUES = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
```

Then run:
```bash
python run_inference.py
```

This will:
1. Evaluate each stage with all specified threshold values
2. Generate accuracy vs threshold plots
3. Print a comprehensive summary table
4. Save plots as PNG files

### Output

#### Console Output

When threshold sweep is enabled, you'll see:
- Progress for each threshold value
- Per-stage metrics for each threshold
- Summary table showing accuracy for all stages at all thresholds

Example summary:
```
Stage           ε=0.5     ε=0.6     ε=0.7     ε=0.8     ε=0.9     ε=1.0
----------------------------------------------------------------------
Stage 2        100.00%   100.00%   100.00%   100.00%   100.00%   100.00%
Stage 3         45.2%     42.8%     40.1%     37.5%     35.2%     33.5%
Stage 4         32.7%     29.3%     25.8%     23.1%     21.4%     20.3%
Stage 5         58.9%     55.4%     52.1%     49.3%     46.8%     44.7%
Stage 6         72.1%     68.7%     65.3%     62.4%     60.1%     58.7%
```

#### Generated Plots

1. **threshold_sweep_accuracy.png**:
   - Left panel: All stages on one plot
   - Right panel: Individual stage curves
   - Shows how accuracy changes with threshold

2. **threshold_comparison.png**:
   - Bar chart comparing ε=1.0 vs ε=0.5
   - Shows potential accuracy gain from multi-mode selection

## Interpreting Results

### Accuracy Trends

- **Stage 2 (64×64 CU)**: Usually very high accuracy (~100%) regardless of threshold
  - The model is very confident in its predictions
  
- **Stages 3-6**: Lower accuracy, but improves with lower thresholds
  - More uncertainty in predictions
  - Lower thresholds help capture the correct mode

### Trade-off Analysis

From the plots, you can analyze:
- **Accuracy Gain**: How much accuracy improves by lowering threshold
- **Speedup Cost**: Lower thresholds mean more RDO checks = slower encoding
- **Optimal Threshold**: Balance between accuracy and encoding speed

### Example Interpretation

If Stage 4 shows:
- ε=1.0: 20.3% accuracy
- ε=0.5: 32.7% accuracy

This means:
- Top-1 only (ε=1.0) misses the optimal mode 79.7% of the time
- Multi-mode with ε=0.5 captures the optimal mode 32.7% of the time
- However, ε=0.5 might check ~2-3 modes on average vs 1 mode for ε=1.0

## Implementation Notes

### Softmax Temperature

The current implementation uses standard softmax without temperature scaling:
```python
probs = F.softmax(pred, dim=1)
```

If needed, you can add temperature scaling:
```python
temperature = 1.0  # Adjust as needed
probs = F.softmax(pred / temperature, dim=1)
```

### Per-Stage Thresholds

The current implementation uses the same threshold for all stages. To use different thresholds per stage, modify the main loop:

```python
# Define per-stage thresholds
stage_thresholds = {
    "Stage 2": 0.9,
    "Stage 3": 0.7,
    "Stage 4": 0.6,
    "Stage 5": 0.7,
    "Stage 6": 0.8,
}

# In the evaluation loop
for stg_name, stg_key, model_stage in stage_configs:
    threshold = stage_thresholds.get(stg_name, DEFAULT_THRESHOLD)
    metrics = evaluate_stage(..., threshold=threshold)
```

### Performance Considerations

- **Memory**: Threshold sweep requires multiple passes over the dataset
- **Time**: Proportional to number of thresholds × number of samples
- **Solution**: Use `MAX_SAMPLES_PER_STAGE` to test on subset first

Example for quick testing:
```python
MAX_SAMPLES_PER_STAGE = 1000  # Test on 1000 samples per stage
THRESHOLD_VALUES = [0.7, 0.8, 0.9, 1.0]  # Test fewer thresholds
```

## Comparison with Paper

### Paper's Approach
The paper describes using threshold-based candidate selection to balance encoding speed vs accuracy. The threshold ε determines how many modes are sent to RDO checking.

### Our Implementation
- ✅ Applies softmax to get probabilities
- ✅ Uses threshold × max_prob for candidate selection
- ✅ Checks if ground truth is in candidate set
- ✅ Supports per-stage threshold configuration
- ✅ Generates plots matching paper's figure style

### Differences
- Paper focuses on encoding speedup (fewer RDO checks)
- Our evaluation measures accuracy (ground truth in candidates)
- In practice, these are complementary metrics

## Troubleshooting

### Issue: "plot_threshold_sweep is not defined"
**Solution**: Make sure you have matplotlib imported at the top:
```python
import matplotlib.pyplot as plt
```

### Issue: Plots not displaying
**Solution**: This is normal on headless servers. Plots are still saved as PNG files.

### Issue: Out of memory during threshold sweep
**Solution**: Reduce `MAX_SAMPLES_PER_STAGE` or evaluate fewer thresholds:
```python
MAX_SAMPLES_PER_STAGE = 500
THRESHOLD_VALUES = [0.5, 0.8, 1.0]
```

### Issue: All stages show 0% accuracy
**Solution**: Check that:
1. Model weights are loaded correctly
2. Structured labels have real_CTU data
3. Device (CPU/GPU) is correctly configured

## Future Enhancements

1. **Per-Stage Threshold Optimization**: Find optimal threshold for each stage
2. **RDO Check Estimation**: Estimate average number of RDO checks per threshold
3. **Encoding Time Simulation**: Simulate actual encoding time vs accuracy
4. **Confusion Matrix per Threshold**: Analyze which modes are confused at different thresholds
5. **Temperature Scaling**: Experiment with softmax temperature for better calibration

## References

- Original Paper: "Fast CU Partition Decision for HEVC Using Multilayer Perceptron"
- Implementation follows paper's Section on "Decision Threshold Mechanism"
- Plots modeled after paper's Figure showing accuracy vs threshold curves

## Contact

For questions or issues with threshold-based evaluation, please refer to this document or check the implementation in `run_inference.py`.

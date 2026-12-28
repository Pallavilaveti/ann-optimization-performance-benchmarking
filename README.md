# ANN Optimization and Performance Benchmarking

A reproducible experimental study of fully connected neural networks on Fashion-MNIST. The aim is to compare optimization and compression under measured conditions, not to claim state-of-the-art image classification.

## Quick start (Python 3.12, CPU)

From this directory in VS Code or a terminal:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_benchmark.py --profile screen --threads 2
python make_report.py
```

For the more expensive protocol, run `python run_benchmark.py --profile full --threads 2`, then regenerate reports. **Copy the existing experiments/models/reports directories elsewhere before rerunning; outputs are overwritten.** Open `notebooks/ANN_Optimization.ipynb` in VS Code/Jupyter. The notebook reads the recorded experiment artifacts and does not silently retrain or overwrite them. Run its cells with the same virtual environment. Run training separately with the commands above.

## Data and controls

- Official Zalando Fashion-MNIST: 60,000 train and 10,000 official test examples, 28×28 grayscale, 10 classes. Gzip IDX filenames and official MD5 checksums are verified by `src/data.py`; original files are included with upstream license.
- Fixed stratified split: 54,000 development-training and 6,000 validation, split seed 2026. No validation/test examples enter training. Inputs scaled to [0,1], no fitted transformation.
- Executed **screen** profile uses a fixed stratified 6,000-example subset of training for exploration, two matched seeds (42,123), three maximum epochs. Final baseline and chosen model train on all 54,000 examples, five maximum epochs, seeds 42,123,2026. The full profile instead screens on all 54,000 for up to 50 epochs and three seeds, then refits for 50 epochs.
- Stagewise search: change one factor at a time, carry forward the configuration with highest mean validation macro-F1. Ties by alphabetical variant name. Every candidate restores the checkpoint with minimum validation cross-entropy. Early stopping is a separate ablation, patience 2. Same split, seed and cap for all alternatives within each stage; no test metrics used to select.
- Optimizer comparison is a **fixed shared LR** (0.01) comparison, not each optimizer's independently tuned maximum. All later ablations operate on the previous winner. This is a greedy path, not a factorial design; interactions are not exhaustively studied.
- Batch-size changes also change update counts; this tests equal epochs, not equal updates. Timing measures complete training and validation, not pure kernel time.
- Four Optuna trials each for Grid, Random and TPE (Bayesian density-estimation sampler), same discrete 2×2 space and matched seeds. Repeated configurations reuse identical seeded results. Equal evaluation requests, not equal physical compute; four trials are too few for a robust search-method ranking. The pre-search configuration remains eligible.
- Final configs are serialized before official test evaluation. All predefined compression variants are reported, without selecting the most flattering test result.
- Pruning is global magnitude-based unstructured zeroing of Linear weights, 20/40/60%, with no fine-tuning. Dense tensors remain dense, so sparsity is not a guarantee of smaller file size or faster inference. INT8 is CPU dynamic quantization of Linear modules; activations are dynamically quantized, not an end-to-end all-INT8 network.
- Latency: CPU, same 128-image batch, 10 warmups and 50 timed calls per model, median and 95th percentile. Values are machine-specific. Model file sizes are measured serialized state-dict bytes, not theoretical parameter memory. Quantized parameters are packed; the reported parameter count is the parent architecture's count.

## Experiments
1. Baseline SGD ANN; 2. SGD/Momentum/RMSprop/Adam; 3. ReLU/Sigmoid/Tanh/Leaky ReLU; 4. He/Xavier/normal initialization; 5. hidden-layer width/depth; 6. batch size; 7. learning rate; 8. StepLR/cosine/no scheduler; 9. L1/L2/dropout/no regularization; 10. batch normalization; 11. early stopping; 12. grid/random/TPE; 13. magnitude pruning; 14. dynamic INT8; 15. final multi-seed comparison.

## Files

- `src/`: verified IDX parser, split, ANN factory and optimizer factory.
- `run_benchmark.py`: training, controlled sweeps, Optuna and compression, final evaluations.
- `experiments/`: raw per-seed metrics, learning curves, trial logs, split indices, manifest and frozen parameters.
- `models/`: model state dictionaries named by variant and seed; use `predict.py` for a verified inference example.
- `reports/`: generated final report, figures, validated resume bullets, interview preparation and source/license notes.
- `tests/`: dataset, shape, split and optimizer checks.
- `notebooks/`: executed analysis of actual experiment artifacts.

## Caveats
The short screen run is a limited-budget demonstration; a 3-epoch pilot cannot demonstrate long-run convergence or robust Bayesian-search superiority. Seed variation captures initialization/order variation on a fixed split, not uncertainty across data folds. No external copied project code. See `reports/SOURCES.md` for the references and license scope. Code is provided without a chosen open-source license until the owner selects one; the Fashion-MNIST data preserves its own MIT notice.

### Verification
The delivered analysis notebook cells were executed in a shared in-process IPython shell because this restricted environment blocks separate Jupyter kernel sockets. Outputs are embedded and notebook format validated. The underlying training was run separately. To regenerate the notebook use `python create_notebook.py`. To verify all saved state dictionaries against logged test scores use `python verify_artifacts.py`. The delivered verification log records successful reload and accuracy/macro-F1 agreement for all 18 checkpoints.

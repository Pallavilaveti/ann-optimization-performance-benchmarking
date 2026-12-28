# Measured results — screen profile

Executed screening: 6,000 images, 3 maximum epochs, seeds [42, 123]. Final benchmark: 54,000 training, 6,000 validation and 10,000 official test examples, 5 maximum epochs and seeds [42, 123, 2026].

## Validation selection

| experiment | winner | validation_macro_f1 |
| --- | --- | --- |
| 02_optimizer | adam | 0.7935 |
| 03_activation | leaky_relu | 0.8043 |
| 04_initialization | xavier | 0.8083 |
| 05_architecture | 256-128 | 0.8083 |
| 06_batch_size | 64 | 0.8083 |
| 07_learning_rate | 0.01 | 0.8083 |
| 08_scheduler | step | 0.8251 |
| 09_regularization | l2 | 0.8258 |
| 10_batch_norm | on | 0.8480 |
| 11_early_stopping | off | 0.8480 |
| 12_search | bayesian_tpe | 0.8480 |

## Final held-out benchmark

Sample standard deviations are over three seeds, not confidence intervals. Size denotes serialized state-dict bytes; latency denotes the mean of each seed's median latency in milliseconds for 128 images.

| variant | accuracy_mean | accuracy_sd | macro_f1_mean | macro_f1_sd | size_bytes | latency_ms | sparsity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 0.8293 | 0.0029 | 0.8281 | 0.0036 | 943266.0000 | 0.3695 | 0.0000 |
| optimized | 0.8796 | 0.0012 | 0.8792 | 0.0019 | 952110.0000 | 0.4614 | 0.0000 |
| pruned_20 | 0.8796 | 0.0012 | 0.8792 | 0.0019 | 952110.0000 | 0.4595 | 0.2000 |
| pruned_40 | 0.8796 | 0.0011 | 0.8792 | 0.0019 | 952110.0000 | 0.4526 | 0.4000 |
| pruned_60 | 0.8797 | 0.0012 | 0.8793 | 0.0019 | 952110.0000 | 0.4685 | 0.6000 |
| int8 | 0.8798 | 0.0007 | 0.8796 | 0.0010 | 249750.0000 | 0.4905 | 0.0000 |

Baseline mean test accuracy 82.93%, optimized 87.96%. Macro-F1 change +5.11 percentage points. INT8 size reduction versus optimized FP32 73.77%; INT8 macro-F1 87.96%. Latency is hardware-specific.

Early stopping: [{'variant': 'off', 'seed': 42, 'epochs_run': 3, 'best_epoch': 3}, {'variant': 'off', 'seed': 123, 'epochs_run': 3, 'best_epoch': 3}, {'variant': 'on', 'seed': 42, 'epochs_run': 3, 'best_epoch': 3}, {'variant': 'on', 'seed': 123, 'epochs_run': 3, 'best_epoch': 3}]. If both variants ran the same number of epochs, no early-stop savings were demonstrated.

## Interpretation and limitations

All 15 categories were exercised in this run, not the 50-epoch full protocol. Compare alternatives only within their stage; the greedy search does not isolate interactions. The screen subset may not rank models the same as the full training data. Four Optuna trials per sampler are insufficient to claim superiority. Test metrics are descriptive of a predeclared set of variants; none were chosen on test performance. Unstructured pruning uses dense state dicts and no fine-tuning. Size savings and timing changes are reported even when unfavorable. Hardware and seed differences may alter exact results.

See figures, raw experiment CSVs, frozen configs and manifest.

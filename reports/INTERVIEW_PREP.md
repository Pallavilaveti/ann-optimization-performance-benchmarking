# Interview preparation

1. **Why an ANN rather than CNN?** The study isolates fully connected network optimization. CNNs encode spatial locality and may outperform this ANN, but are outside the project scope.
2. **Forward pass / backward pass?** Flatten 28×28 into 784 normalized features; linear layers and activations produce ten logits. Cross-entropy computes loss from logits and labels; autograd computes gradients and the optimizer updates weights.
3. **SGD vs momentum vs RMSprop vs Adam?** SGD follows the current gradient; momentum accumulates an exponentially weighted update; RMSprop scales by an average squared gradient; Adam combines first and second moment estimates. The comparison fixes LR, so it does not establish each optimizer's best attainable score.
4. **Why no softmax layer?** PyTorch CrossEntropyLoss combines log-softmax and negative log likelihood numerically stably. Argmax logits is sufficient for predictions.
5. **Why macro-F1?** It averages class F1 equally. Fashion-MNIST is balanced, but class difficulty differs; accuracy alone hides weaker classes.
6. **How did you prevent leakage?** Split only official training data; fixed validation indices, test separately; no test-based tuning. Freeze final configurations before test evaluation.
7. **Why repeat seeds?** Training order, initialization and other stochastic operations alter outcomes. Report mean and sample SD; this is not cross-validation because splits are fixed.
8. **He vs Xavier?** He initialization targets variance preservation for rectifier networks; Xavier uses fan-in and fan-out. Matching variance is a heuristic, not a guarantee.
9. **Batch normalization and dropout?** BN normalizes hidden activations using batch statistics during training and learned running statistics at inference; dropout randomly masks activations during training and is disabled at inference.
10. **L1 vs L2?** L1 adds absolute weights to loss; L2 penalizes squared magnitudes via optimizer weight decay. Their effect depends on scale and optimizer.
11. **Schedulers and early stopping?** StepLR decreases at fixed intervals; cosine changes smoothly. Early stopping monitors validation loss and restores best checkpoint. Check whether patience actually fired.
12. **Grid vs random vs TPE?** Grid enumerates combinations; random samples independent configurations; TPE models promising versus less promising parameter regions. Four trials each provide an illustrative fair request budget, not a strong ranking.
13. **Why prune?** Global magnitude pruning zeros low-magnitude linear weights. Dense storage and kernels still process zeros; size and latency may not improve without specialized sparse formats.
14. **Why dynamic INT8?** Store Linear weights in packed lower precision; quantize activations at inference. Accuracy and CPU latency tradeoffs are measured, not assumed. No calibration set needed for this approach.
15. **What would you improve?** Full training budget, independently tune each optimizer, larger search space and trial counts, multiple splits, and sparse kernels. Explain the actual measured results rather than promise gains.
16. **What is a fair timing comparison?** Same machine, threads, batch, warmups and repeated calls; compare medians. Report state-dict size rather than theoretical memory.
17. **Why no test optimization?** Repeated selection on test results overfits the benchmark. Use validation only, and disclose every predeclared held-out result.
18. **What is the strongest weakness here?** Greedy one-factor sweeps and short-run screening cannot capture all interactions or long-run convergence. The full profile is provided but more expensive.

Practice: run predict.py for baseline, optimized, prune and INT8; open the confusion matrix, identify confused classes; explain how each figure connects to the experiment logs.

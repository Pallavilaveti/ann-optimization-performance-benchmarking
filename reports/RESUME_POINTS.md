# Resume draft — verified evidence only

**ANN Optimization | Deep Learning & Neural Network Benchmarking**

- Implemented a PyTorch MLP on genuine Fashion-MNIST (70,000 images), with stratified 54,000/6,000 development-train/validation split and an untouched 10,000-image official test set for final evaluation.
- Ran controlled optimizer, activation, initialization, architecture, regularization and LR experiments; compared Grid, Random and TPE search with four trials each; final three-seed test macro-F1 changed from 82.81% to 87.92% (+5.11 percentage points).
- Benchmarked 20%, 40% and 60% unstructured pruning and dynamic INT8 quantization; INT8 reduced serialized model size by 73.77% vs. optimized FP32, with 87.96% mean test macro-F1.

Only use these bullets after you can explain and reproduce the pipeline. The executed screening budget was 6,000 images, 3 epochs, 2 seeds; final full-training runs used 5 epochs and three seeds. No claim of state-of-the-art or long-run convergence.

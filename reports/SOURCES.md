# Sources, attribution and license review

| Repository | Purpose | License / source |
|---|---|---|
| [Zalando Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) | Original images and labels, benchmark definition | [MIT](https://github.com/zalandoresearch/fashion-mnist/blob/master/LICENSE); full notice in data/LICENSE |
| [PyTorch](https://github.com/pytorch/pytorch) | Training, autograd, optimizers, pruning and dynamic quantization | [BSD-3-Clause project license](https://github.com/pytorch/pytorch/blob/main/LICENSE); dependencies may differ |
| [Optuna](https://github.com/optuna/optuna) | GridSampler, RandomSampler, TPESampler | [MIT](https://github.com/optuna/optuna/blob/master/LICENSE) |
| [scikit-learn](https://github.com/scikit-learn/scikit-learn) | Stratified split and classification metrics | BSD-3-Clause, project license file |
| [NumPy](https://github.com/numpy/numpy), [pandas](https://github.com/pandas-dev/pandas), [Matplotlib](https://github.com/matplotlib/matplotlib) | Data arrays, logs, plots | See respective upstream license files |

The Zalando and Optuna repositories, upstream license and PyTorch project license declaration were researched. Other utility packages are dependencies, not copied source. No third-party model weights or reference-repository training code incorporated. No external benchmark numbers are directly comparable to this run unless preprocessing, split and budget match.

Dataset citation: Han Xiao, Kashif Rasul and Roland Vollgraf (2017), *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning*, arXiv:1708.07747, https://arxiv.org/abs/1708.07747.

Optuna citation: Akiba et al. (2019), *Optuna: A Next-generation Hyperparameter Optimization Framework*, KDD.

Official source files downloaded from the Zalando GitHub repository and checked against its published gzip MD5 values. Preserve the license notice when redistributing. The project source is original, and no license on behalf of the student is assumed; select a source-code license before inviting reuse.

API references used: [PyTorch dynamic quantization](https://docs.pytorch.org/docs/main/generated/torch.ao.quantization.quantize_dynamic.html), [PyTorch pruning removal](https://docs.pytorch.org/docs/main/generated/torch.nn.utils.prune.remove.html), [Optuna samplers](https://optuna.readthedocs.io/en/stable/reference/samplers/index.html). Installed PyTorch 2.6.0 CPU and Optuna 4.5.0; later versions may change APIs.

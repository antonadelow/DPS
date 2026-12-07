# Deep Probabilistic Supervision for Image Classification

Official code for the NeurIPS 2026 paper [*Deep Probabilistic Supervision for Image Classification*](https://arxiv.org/abs/2512.24162) by Anton Adelöw, Matteo Gamba and Atsuto Maki.

## Abstract

Supervised training of deep neural networks for classification typically relies on hard targets, which promote overconfidence and can limit calibration, generalization, and robustness. Self-distillation methods aim to mitigate this by leveraging inter-class and sample-specific information present in the model's own predictions, but often remain dependent on hard targets without explicitly modeling predictive uncertainty. With this in mind, we propose Deep Probabilistic Supervision (DPS), a principled learning framework that constructs sample-specific target distributions via approximate Bayesian inference on the model's own predictions and remains independent of hard targets after initialization. We show that DPS generally yields higher test accuracy (e.g., +1.7 percentage points for DenseNet-201 on TinyImageNet) and significantly lower Expected Calibration Error (ECE) (−72% for ResNet-50 on CIFAR-100) than existing self-distillation methods. When combined with a contrastive loss, DPS achieves state-of-the-art robustness under label noise.

## Citation

```bibtex
@article{adelow2025deep,
  title   = {Deep Probabilistic Supervision for Image Classification},
  author  = {Adel{\"o}w, Anton and Gamba, Matteo and Maki, Atsuto},
  journal = {arXiv preprint arXiv:2512.24162},
  year    = {2025}
}
```

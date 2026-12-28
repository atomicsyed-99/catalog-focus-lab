# Catalog Focus Lab
**Computer vision from first principles: can a cheap convolution-based quality gate detect blurry product labels?**

A catalog review service needs to send images with unreadable label details for human review. Start with one simple, measurable criterion: sharpness of a synthetic label. This lab implements image filters with pure Python and compares a raw Laplacian energy baseline against a contrast-normalized, smoothed alternative. No neural network, GPU, paid service, or product photograph is needed.

![Four unseen synthetic images with filter scores](results/focus-examples.svg)

## Reproduce
Python 3.12, no third-party dependencies:
```bash
python -m unittest discover -s tests -v
python focus.py benchmark
python focus.py inspect results/clean-blurred.pgm
```
The benchmark emits clean-sharp, clean-blurred, stress-sharp and stress-blurred example images. The command accepts ASCII Netpbm P2 grayscale files with dimensions of at least 5×5. It prints both scores and accept/review decisions. This is an educational QA signal, not a full catalog quality gate.

## Pipeline
```text
pixel grid -> convolution / cross-correlation -> scalar sharpness scores
                       |                    |
              raw Laplacian energy     Gaussian + gradient normalization
                       |                    |
              validation-only cutoff  validation-only cutoff
                       v                    v
                test / stress: accept or review + error counts
```

The Laplacian measures the local change of slope. Squaring and averaging its response captures fine detail. However, contrast changes the magnitude; noise can also look like high-frequency detail. The second method smooths first, then divides Laplacian energy by Sobel gradient energy. Under pure multiplication by a positive contrast factor (away from the numerical floor), the factor cancels.

## Measured results
Each split contains independently generated base patterns, each represented once sharp and once blurred. Both decision thresholds maximize validation accuracy on **80** images. They are frozen before evaluating the **120** clean test and **120** low-contrast/noisy stress images.

| Method | Clean accuracy | Stress accuracy | Stress blurred images incorrectly accepted |
|---|---:|---:|---:|
| Raw Laplacian | 100% | 86.7% | 14/60 |
| Smoothed normalized | 100% | 85.0% | 18/60 |

The normalized method avoided rejecting any sharp stress image, but accepted four more blurred images. **It did not improve overall stress accuracy or blur recall.** If the objective is catching unreadable images, that trade-off is unfavorable. Always-accept baseline is 50% accuracy and catches no blur on these balanced datasets. These are toy simulation results, not marketplace accuracy.

Raw output: [metrics](results/metrics.json). See [concept notes](docs/concepts.md), [exercise](docs/exercise.md), and [LinkedIn draft](docs/linkedin.md). Nine unit tests cover hand-computed filters, shapes, constant images, invariance, blur, calibration, PGM and independent seeds.

## Course coverage ledger
Original project inspired by [AI Engineering from Scratch](https://aiengineeringfromscratch.com/catalog), no course solution copied.

| Lesson | Slice demonstrated |
|---|---|
| [04.01 Image fundamentals](https://aiengineeringfromscratch.com/learn/computer-vision/image-fundamentals) | Implemented: grayscale grids, weighted RGB conversion, PGM encoding and range checks. HSV/YCbCr and image resampling remain pending. |
| [04.02 Convolutions from scratch](https://aiengineeringfromscratch.com/learn/computer-vision/convolutions-from-scratch) | Implemented: cross-correlation, kernels, stride, valid/edge-replicated padding, smoothing, derivative maps. Multichannel learned kernels/backprop remain pending. |
| [04.03 CNNs](https://aiengineeringfromscratch.com/learn/computer-vision/cnns-lenet-to-resnet) | Explained: fixed filtering as a bridge to learned filters; training CNN architectures remains pending. |
| [04.04 Image classification](https://aiengineeringfromscratch.com/learn/computer-vision/image-classification) | Implemented: one-dimensional threshold classification, validation and held-out metrics. Full learned image classification remains pending. |

## Limitations and disclosure
Synthetic bars are not real text, focus is not the same as OCR accuracy, and noise and compression can masquerade as detail. The calibration only applies to the tested synthetic distributions. Do not use the score as the sole production acceptance rule. This is an AI-assisted educational implementation prepared for the public learning portfolio, not evidence of independent completion or mastery.

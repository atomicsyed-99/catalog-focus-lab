# From a pixel to a decision

## 1. Sampling and channels
A camera reduces continuous light to a rectangular array of samples. A grayscale array has one value per pixel; an RGB pixel is a triple. A simple weighted luma approximation is 0.2126 R + 0.7152 G + 0.0722 B. This does not linearize sRGB or preserve every color distinction; in product QA, two different colors may map to the same gray. Here simulated values are already normalized to [0,1]. PGM serialization quantizes to 256 levels.

## 2. Local filters
For an odd kernel K and pixel grid X, the response at a center (r,c) is
```text
Y[r,c] = sum over i,j of K[i,j] * X[r+i-p,c+j-q]
p = kernel_height // 2; q = kernel_width // 2
```
This is cross-correlation, as commonly implemented in CNN layers. Mathematical convolution reverses the kernel; symmetric Gaussian and Laplace kernels are unchanged by reversal. Directional Sobel filters change sign, but squared energy is unchanged.

Example: a neighborhood with a central bright pixel of intensity 1 surrounded by zeros gives Laplacian response -4. A constant patch gives 0 because the Laplacian weights sum to zero. Gaussian smoothing has weights totaling 1, so uniform input is unchanged.

For valid padding, output height is floor((H-kH)/s)+1, width analogously. With edge-replicated same padding and odd kernels the shape is ceil(H/s)×ceil(W/s). Edge replication avoids creating a dark border, but can change edge statistics. In this lab all derivative energies use valid padding to avoid artificial border responses.

## 3. Focus score
Raw energy = average(Laplacian(X)^2). Unlike a semantic detector, it only captures high spatial frequency. Multiplying pixel differences by c multiplies energy by c². A darker but sharply focused label might receive a lower score than a brighter blurred image.

Normalized score = energy(Laplacian(Gaussian(X))) / max(energy(SobelX(Gaussian(X))) + energy(SobelY(Gaussian(X))), epsilon).

Both derivatives scale linearly when the whole image is rescaled; their squared energies scale together. The ratio is therefore scale-invariant except near epsilon and under clipping or quantization. Gaussian smoothing removes some high-frequency noise but also weakens true detail. Sensor noise is not a multiplicative contrast change; invariance alone cannot solve it. In fact normalized stress accuracy is lower than the baseline in this experiment.

## 4. Classification without training a large model
We obtain two scalar scores, then choose thresholds using validation data only. The label is sharp=1, blur=0. Predict sharp when the score meets the threshold; otherwise route the image to review. Freeze that threshold before testing. The clean and stress sets use distinct seeds and underlying patterns.
- Accuracy: fraction of decisions matching synthetic labels.
- Blur recall: correctly rejected blur / all blurred images.
- False acceptance: blurred image passes the gate. This error is costly when a merchant publishes an unreadable label.
- False rejection: sharp image sent for review. This costs staff time.

An always-accept policy has 50% accuracy on this balanced toy set; real base rates may differ. If false accepts cost more, choose thresholds using explicit costs on a development split, then evaluate once on a new independent holdout.

## 5. From engineered filters to CNNs
A CNN learns kernel weights jointly with downstream layers using a differentiable loss, rather than choosing a Laplace/Sobel kernel ahead of time. Stacking learned filters creates larger receptive fields; nonlinearities permit more complex feature combinations. Neither this lab nor a CNN automatically measures product fidelity. Learn the early filtering operations here, then build a small learned classifier with a separate heldout image source. Training a CNN, residual connections, augmentations, transfer learning and localization are not implemented.

## 6. Debugging the gate
Inspect both the blurred image and the score, not just accuracy. A noise spike produces a strong Laplace response. An almost uniform patch should receive a low score, but that may mean absent texture rather than blur. The source of truth is an annotated sharpness or legibility label. Measure error by brightness, texture, noise, scale, and camera source before adoption. Use only source data you're authorized to use.

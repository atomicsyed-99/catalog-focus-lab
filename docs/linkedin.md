A sharper-looking score isn't necessarily a better quality gate.

My latest AI Engineering Lab explores how convolution can detect blur in synthetic catalog images, without a neural network. A raw Laplacian baseline and a contrast-normalized alternative scored 100% on clean synthetic tests, but on noisy, low-contrast samples they fell to 86.7% and 85.0%.

The normalized method rejected fewer sharp images, yet let more blurred images through. That's an important lesson: optimize the error that affects the real workflow, not just an elegant formula.

This AI-assisted revision lab includes original Python filters, a deterministic benchmark, nine tests and teaching notes. No real customer or employer data. Next: test a learned classifier against an independently collected dataset.

#ComputerVision #AIEngineering #MachineLearning

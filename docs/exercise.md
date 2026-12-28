# Revision lab (25 minutes)
1. Compute the Laplacian response of a 3×3 patch with center 0.8 and every other pixel 0.2 by hand: what does it mean?
2. Run the tests and inspect clean-blurred.pgm and stress-sharp.pgm. Explain why scaling a grid by 0.5 reduces the raw energy by 4 but leaves the normalized ratio unchanged.
3. Add a third filter (e.g. larger Gaussian before computing the ratio) without changing the existing scores. Introduce a *new development seed* and choose its threshold. Create a new independent stress seed for your new experiment. Never tune on seed 337 and call it held-out.
4. Compare false accepts and review workload. Make the new method meet a defined trade-off or document that it failed. Explain how a learned convolutional classifier differs from the current fixed filters.

**Answer key:** center response = 4×0.2 − 4×0.8 = −2.4. Energy squares the response; doubling contrast differences quadruples energy. An unchanged ratio under scaling does not imply robustness to additive noise. The original normalized model rejects fewer blurred stress samples than raw; a stronger result requires a separate experiment, not retuning the original test.

**Pass:** correctly explain the four results and submit a deterministic new-seed comparison with at least one new unit test.

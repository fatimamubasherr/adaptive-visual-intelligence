# Adaptive Visual Intelligence

**Learning what to ask · Visual anomaly detection under distribution shift**

I grew up around a garment factory where the yarn, cut and colour could all change between collections. I wanted to study what happens to an inspection system when the fabric changes faster than the team can label it.

> If an inspector could review just five images from a new production line, which five should the system choose?

## Experiment 01 · Five inspections

[Interactive study](docs/index.html) · [Python experiment](pilot.py) · [Per-run data](results.csv) · [Tests](test_pilot.py)

This first pilot uses **synthetic images and simulated labels**. It isolates one decision, how to recalibrate a simple threshold. It does not measure GarmentVision, real production defects or a trained neural network.

### What changed when the weave changed?

Mean test error over 30 paired seeds per setting. Lower is better.

| Simulated shift | Frozen threshold | Five random labels | Five nearest the cutoff |
| --- | ---: | ---: | ---: |
| None | 24.98% | 30.48% | 24.90% |
| Moderate | 40.17% | 33.75% | 39.10% |
| Strong | 49.53% | 40.45% | 47.45% |

Under strong shift, random selection had lower error in **25 of 30 runs**. That headline hides the cost. Random selection missed 38.37% of flaws and falsely flagged 42.53% of clean images. Near-cutoff selection missed 2.40% of flaws but falsely flagged 92.50% of clean images.

In a factory, those errors have different consequences. A false alarm takes inspection time. A missed defect can reach a customer. Before picking a policy, I’d ask the inspection team how much review capacity they have and which defects they cannot afford to miss.

### Method

1. Generate 32 × 32 grayscale textures with sinusoidal warp and weft, random phase, contrast and noise. Half receive a dark 2 × 5 pixel patch. The shift parameter changes warp frequency, amplitude and noise together.
2. Score each image by its largest absolute pixel difference from the average of four neighbours. Calibrate on 120 labelled source images by minimizing training errors at candidate thresholds.
3. For each target setting, use an independent 100-image pool and 200-image test set. Freeze the cutoff, sample five pool records uniformly without replacement, or select the five closest to the frozen cutoff. Distance is a heuristic for uncertainty.
4. Refit using only the five requested labels. Consider adjacent score midpoints, exterior cutoffs and the original cutoff. Break error ties in favour of the nearest original cutoff.
5. Evaluate all three policies on the same held-out images. Each split is balanced. Seeds 0–29 drive the source, with offsets 1000 for pool, 2000 for test and 4000 for random selection. The same seeds are reused across shifts. CSV indices are zero-based.

### Reproduce locally

Use Python 3.12 in a fresh virtual environment. Run from the repository root.

```sh
python -m pip install numpy==2.3.5
python -m unittest -v
python pilot.py
python preview.py
```

Open `docs/index.html` in a browser. The page uses precomputed results and displays actual synthetic swatches from seed 0. The existing [PyTorch device check](src/check_device.py) uses [separate dependencies](requirements.txt) and is optional.

### Limits and next experiment

The balanced prevalence, fixed patch shape and deliberately simple detector limit generalization. A threshold cannot recover information that the score discards. The shifts combine several changes, so the experiment cannot assign the effect to a single cause.

Next I’d compare a mixed five-image policy against both baselines, then validate on real fabric rolls split by production batch. The current evidence supports no claims about performance on those rolls.

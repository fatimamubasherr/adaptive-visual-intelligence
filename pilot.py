"""Five inspections. Run with Python 3.12 and NumPy 2.3.5."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
Y, X = np.indices((32, 32))
BUDGET = 5
SEEDS = range(30)


def swatches(seed, size, shift):
    """Balanced simulated swatches. Each flaw is a short dark interruption."""
    rng = np.random.default_rng(seed)
    labels = rng.permutation(np.arange(size) % 2)
    images = []
    for label in labels:
        offset = rng.uniform(0, 2 * np.pi)
        warp = np.sin((1.15 + shift * .32) * X + offset)
        weft = np.cos(1.7 * Y + offset)
        scale = rng.uniform(.75, 1.25)
        image = 125 + scale * ((14 + shift * 13) * warp + 11 * weft)
        image += rng.normal(0, 5 + shift, X.shape)
        x, y = rng.integers(3, 24, size=2)
        image[y:y+2, x:x+5] -= label * rng.uniform(20, 65)
        images.append(np.clip(image, 0, 255).astype(np.uint8))
    return np.stack(images), labels


def scores(images):
    """Largest interior deviation from the mean of four adjacent pixels."""
    v = images.astype(float)
    avg = (v[:, :-2, 1:-1] + v[:, 2:, 1:-1] +
           v[:, 1:-1, :-2] + v[:, 1:-1, 2:]) / 4
    return np.abs(v[:, 1:-1, 1:-1] - avg).max(axis=(1, 2))


def calibrate(x, y, prior=None):
    # Candidate cuts sit between observed values or just outside the range.
    values = np.unique(x)
    cuts = np.r_[values[0] - .125, (values[1:] + values[:-1]) / 2, values[-1] + .125]
    if prior is not None:
        cuts = np.unique(np.append(cuts, prior))
    errors = ((x[:, None] >= cuts) != y[:, None]).sum(axis=0)
    best = cuts[errors == errors.min()]
    if prior is None:
        return best[len(best)//2]
    return best[np.argmin(abs(best - prior))]


def choose(method, x, prior, seed):
    if method == 'random':
        return np.random.default_rng(4000 + seed).choice(len(x), BUDGET, replace=False)
    if method == 'margin':
        return np.argsort(abs(x - prior), kind='stable')[:BUDGET]
    raise ValueError(method)


def trial(seed, shift):
    src, sy = swatches(seed, 120, 0)
    pool, py = swatches(1000 + seed, 100, shift)
    test, ty = swatches(2000 + seed, 200, shift)
    prior = calibrate(scores(src), sy)
    px, tx = scores(pool), scores(test)
    for method in ['frozen', 'random', 'margin']:
        ids = [] if method == 'frozen' else choose(method, px, prior, seed)
        cut = prior if not len(ids) else calibrate(px[ids], py[ids], prior)
        pred = tx >= cut
        yield dict(seed=seed, shift=shift, method=method, threshold=float(cut),
                   missed=int(((ty == 1) & ~pred).sum()),
                   false_alarms=int(((ty == 0) & pred).sum()),
                   selected=' '.join(map(str, ids)))


def main():
    rows = [r for shift in (0, .5, 1) for seed in SEEDS for r in trial(seed, shift)]
    with (ROOT / 'results.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for shift in (0, .5, 1):
        errors = {}
        for method in ('frozen', 'random', 'margin'):
            subset = [r for r in rows if r['shift'] == shift and r['method'] == method]
            m, a = [np.array([r[k] for r in subset]) for k in ('missed','false_alarms')]
            errors[method] = (m+a)/2
            print(shift, method, 'miss / false alarm / error %',
                  np.round([m.mean(), a.mean(), errors[method].mean()], 2))
        delta = errors['margin'] - errors['random']
        print('margin wins/ties/losses', (delta < 0).sum(), (delta == 0).sum(), (delta > 0).sum())


if __name__ == '__main__':
    main()

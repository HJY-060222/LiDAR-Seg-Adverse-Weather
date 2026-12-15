"""Fit [weather, center][weather, neighbor][center, neighbor] separately per stratum."""

import numpy as np
import relations as rel

PSEUDO = 0.125
TOL = 2e-9


def _probability(parameters, classes):
    # The last weather is the reference; the last neighbor offset is zero.
    eta = parameters[:, :classes, None] + np.pad(
        parameters[:, None, classes:], ((0, 0), (0, 0), (0, 1))
    )
    eta = np.pad(eta, ((0, 1), (0, 0), (0, 0)))
    eta -= eta.max(axis=0, keepdims=True)
    prob = np.exp(eta)
    return prob / prob.sum(axis=0, keepdims=True)


def _hessian(prob, fitted):
    # The multinomial covariance contracted with row and column indicators.
    w, k, _ = prob.shape
    size = 2 * k - 1
    cov = fitted[:, None] * (np.eye(w)[:, :, None, None] - prob[None, :])
    blocks = np.zeros((w, w, size, size))
    diag = np.arange(k)
    blocks[:, :, diag, diag] = cov.sum(-1)
    diag = np.arange(k, size)
    blocks[:, :, diag, diag] = cov.sum(-2)[:, :, :-1]
    blocks[:, :, :k, k:] = cov[:, :, :, :-1]
    blocks[:, :, k:, :k] = cov[:, :, :, :-1].swapaxes(-1, -2)
    return blocks.transpose(0, 2, 1, 3).reshape(w * size, w * size)


def joint_mean(y):
    """Positive [W,C,C] counts. Condition on C x C totals, fit weather by softmax.

    This is equivalent to fitting the Poisson log-linear null with an unrestricted
    center x neighbor term. A failed fit stops the audit rather than using V7.0.
    """
    y = np.asarray(y, dtype=np.float64)
    w, k, n = y.shape
    if k != n or w < 2 or k < 2 or not np.isfinite(y).all() or np.any(y <= 0):
        raise ValueError("Expected a strictly positive weather by class by class table")
    totals = y.sum(axis=0, keepdims=True)
    target_rows = y.sum(-1)
    target_cols = y.sum(-2)
    params = np.zeros((w - 1, 2 * k - 1))
    # Do not demand smaller residuals than rounding of the full count sum.
    floor = 8 * np.finfo(np.float64).eps * y.sum()
    for _ in range(100):
        probs = _probability(params, k)
        mu = totals * probs
        rows = target_rows - mu.sum(-1)
        cols = target_cols - mu.sum(-2)
        error = max(np.max(abs(rows) / target_rows), np.max(abs(cols) / target_cols))
        if (abs(rows) <= TOL * target_rows + floor).all() and (
            abs(cols) <= TOL * target_cols + floor
        ).all():
            return mu
        gradient = np.concatenate((rows[:-1], cols[:-1, :-1]), axis=1)
        h = _hessian(probs[:-1], mu[:-1])
        step = np.linalg.solve(h, gradient.ravel()).reshape(params.shape)
        # Bound the maximum logit step. Backtracking uses the true likelihood.
        step /= max(1.0, np.abs(step).max() / 3)
        for _ in range(32):
            proposed = _probability(params + step, k)
            gain = np.sum(y * np.log(proposed / probs))
            if gain >= -1e-14 * y.sum():
                params += step
                break
            step *= 0.5
        else:
            raise ValueError("No likelihood-improving joint update")
    raise ValueError(f"Joint fit failed, maximum relative margin error {error}")


def fit(counts):
    if counts.ndim != 5 or counts.shape[0] != 4 or counts.shape[-2:] != (19, 19):
        raise ValueError("Expected four weather tables with 19 labels")
    if not np.isfinite(counts).all() or np.any(counts < 0):
        raise ValueError("Invalid relation counts")
    smoothed = counts + PSEUDO
    shared = rel.normalize(smoothed.sum(0, keepdims=True))
    marginal = np.empty_like(smoothed)
    for r in range(counts.shape[1]):
        for s in range(counts.shape[2]):
            marginal[:, r, s] = rel.normalize(joint_mean(smoothed[:, r, s]))
    conditional = rel.normalize(counts + rel.SHRINK * marginal)
    return np.broadcast_to(shared, counts.shape), marginal, conditional


def synthetic(altered):
    """Population frequencies, no sampled SemanticSTF data."""
    values = []
    for w, (a, b) in enumerate(((9, 1), (1, 9), (6, 1), (1, 6))):
        rows = np.ones(19)
        cols = np.ones(19)
        rows[14:16] = a, b
        cols[14:16] = b, a
        table = 100 * np.outer(rows, cols) * (1 + 3 * np.eye(19))
        if altered:
            table[14, 15] *= 4 if w % 2 == 0 else 0.25
        values.append(table)
    return np.broadcast_to(np.array(values)[:, None, None], (4, 3, 3, 19, 19))


def population_check():
    def evaluate(fitter, counts):
        model = fitter(counts)
        totals = np.array(
            [rel.losses(model, w, c).sum((0, 1, 2)) for w, c in enumerate(counts)]
        )
        return float(np.mean((totals[:, 2] - totals[:, 3]) / totals[:, 0]))

    report = {}
    for label, altered in (("fixed_odds", False), ("changed_odds", True)):
        counts = synthetic(altered)
        report[label] = {}
        for method, fitter in (("V7.0", rel.fit), ("V7.1", fit)):
            real = evaluate(fitter, counts)
            shuffled = evaluate(fitter, rel.null_counts(counts))
            report[label][method] = {
                "gain_nat": real,
                "permutation_nat": shuffled,
                "excess_nat": real - shuffled,
            }
    return report


if __name__ == "__main__":
    import json

    print(json.dumps(population_check(), indent=2))

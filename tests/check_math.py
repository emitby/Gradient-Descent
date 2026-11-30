"""Numerical checks for the gradient-descent math used in ``index.html``.

The web page is plain JavaScript, and Node.js isn't installed on this machine,
so this script re-implements the same formulas line for line in Python and checks:

1. **Gradient correctness:** the analytic gradient (∂L/∂m, ∂L/∂b) matches a
   central finite-difference estimate for many random line pairs.
2. **Convergence:** at the default step size (0.01) and the slider's minimum
   (0.001), every random start reaches the convergence tolerance. Reports how
   many steps (animation frames) that takes.
3. **Divergence threshold:** the theoretical stability limit η < 2 / λ_max
   (λ_max = 2·mean(x²), the largest Hessian eigenvalue) matches what the
   simulation does just below and just above it.

Run from the project folder with the project venv::

    .venv/Scripts/python tests/check_math.py

Exits with status 1 if any check fails.

Side effects: prints results to stdout. Reads and writes no files.
"""

import random
import sys

# ---- Constants mirrored exactly from index.html -----------------------------
X_MIN, X_MAX = -10.0, 10.0
SAMPLE_XS = [X_MIN + i * (X_MAX - X_MIN) / 40 for i in range(41)]
CONVERGENCE_TOL = 1e-3
DIVERGENCE_LOSS = 1e8


def loss_and_gradient(m, b, mt, bt):
    """Return the loss and its gradient for the line (m, b) against the target (mt, bt).

    Mirrors ``lossAndGradient`` in index.html. With residual
    r_i = (m - mt)·x_i + (b - bt)::

        L     = (1/N) Σ r_i²
        dL/dm = (2/N) Σ r_i·x_i
        dL/db = (2/N) Σ r_i

    Args:
        m: Slope of the moving line.
        b: Intercept of the moving line.
        mt: Slope of the target line.
        bt: Intercept of the target line.

    Returns:
        Tuple ``(loss, grad_m, grad_b)``.
    """
    dm, db = m - mt, b - bt
    loss = grad_m = grad_b = 0.0
    for x in SAMPLE_XS:
        r = dm * x + db
        loss += r * r
        grad_m += 2 * r * x
        grad_b += 2 * r
    n = len(SAMPLE_XS)
    return loss / n, grad_m / n, grad_b / n


def random_pair(rng):
    """Draw a start line and a target line the same way ``randomPair`` does in index.html.

    Slopes come from U[-3, 3) and intercepts from U[-6, 6). It redraws until the
    pair is clearly different (slopes differ by ≥ 1 or intercepts by ≥ 3).

    Args:
        rng: A ``random.Random`` instance, so runs are reproducible.

    Returns:
        Tuple ``(m, b, mt, bt)``.
    """
    while True:
        m, b = rng.uniform(-3, 3), rng.uniform(-6, 6)
        mt, bt = rng.uniform(-3, 3), rng.uniform(-6, 6)
        if not (abs(m - mt) < 1 and abs(b - bt) < 3):
            return m, b, mt, bt


def run_descent(m, b, mt, bt, eta, max_steps=200_000):
    """Run gradient descent until it converges, diverges, or hits the step cap.

    Mirrors ``frame()`` in index.html: one step, then the convergence check,
    then the divergence check.

    Args:
        m, b: Starting slope and intercept.
        mt, bt: Target slope and intercept.
        eta: Step size η.
        max_steps: Safety cap so a stuck run can't loop forever.

    Returns:
        Tuple ``(status, steps)`` where status is "converged", "diverged" or "capped".
    """
    for step in range(1, max_steps + 1):
        _, gm, gb = loss_and_gradient(m, b, mt, bt)
        m, b = m - eta * gm, b - eta * gb
        loss, _, _ = loss_and_gradient(m, b, mt, bt)
        if abs(m - mt) < CONVERGENCE_TOL and abs(b - bt) < CONVERGENCE_TOL:
            return "converged", step
        # Python floats overflow to inf/nan rather than raising, like JS numbers.
        if loss != loss or loss > DIVERGENCE_LOSS:
            return "diverged", step
    return "capped", max_steps


def check_gradient(rng, trials=200, h=1e-6):
    """Compare the analytic gradient with central finite differences.

    Args:
        rng: Random source.
        trials: Number of random line pairs to test.
        h: Finite-difference step.

    Returns:
        The largest relative error seen (should be ~1e-8 or smaller).
    """
    worst = 0.0
    for _ in range(trials):
        m, b, mt, bt = random_pair(rng)
        _, gm, gb = loss_and_gradient(m, b, mt, bt)
        # Central difference: (L(θ+h) − L(θ−h)) / 2h has O(h²) error.
        fd_m = (loss_and_gradient(m + h, b, mt, bt)[0] - loss_and_gradient(m - h, b, mt, bt)[0]) / (2 * h)
        fd_b = (loss_and_gradient(m, b + h, mt, bt)[0] - loss_and_gradient(m, b - h, mt, bt)[0]) / (2 * h)
        for analytic, numeric in ((gm, fd_m), (gb, fd_b)):
            worst = max(worst, abs(analytic - numeric) / max(1.0, abs(numeric)))
    return worst


def main():
    """Run every check, print a report, and exit non-zero if any check fails."""
    rng = random.Random(42)
    failures = []

    # 1. Gradient correctness.
    worst = check_gradient(rng)
    print(f"[1] Gradient vs finite difference: worst relative error = {worst:.2e}")
    if worst > 1e-6:
        failures.append("gradient mismatch")

    # 2. Convergence at the default and the minimum step size.
    for eta in (0.01, 0.001, 0.02):
        results = [run_descent(*random_pair(rng), eta) for _ in range(500)]
        statuses = {s for s, _ in results}
        steps = sorted(n for _, n in results)
        median, worst_steps = steps[len(steps) // 2], steps[-1]
        print(f"[2] eta={eta:<6} statuses={statuses}  steps: median={median}, max={worst_steps}"
              f"  (~{median / 60:.1f}s median at 60 fps)")
        if statuses != {"converged"}:
            failures.append(f"eta={eta} did not always converge")

    # 3. Stability threshold: Hessian is diag(2·mean(x²), 2); stable iff η < 2/λ_max.
    lam_max = 2 * sum(x * x for x in SAMPLE_XS) / len(SAMPLE_XS)
    eta_crit = 2 / lam_max
    print(f"[3] lambda_max = {lam_max:.3f}  ->  critical step size = {eta_crit:.5f}")
    below = run_descent(*random_pair(rng), eta_crit * 0.95)[0]
    above = run_descent(*random_pair(rng), eta_crit * 1.05)[0]
    slider_max = run_descent(*random_pair(rng), 0.05)
    print(f"    0.95 x critical -> {below};  1.05 x critical -> {above};  "
          f"slider max 0.05 -> {slider_max[0]} after {slider_max[1]} steps")
    if below != "converged" or above != "diverged" or slider_max[0] != "diverged":
        failures.append("stability threshold not as predicted")

    print("\nALL CHECKS PASSED" if not failures else f"\nFAILED: {failures}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()

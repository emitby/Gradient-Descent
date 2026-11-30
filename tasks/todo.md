# Gradient Descent Line Animation — Plan

## Goal
A web page that animates a blue line `y = m·x + b` converging, by gradient descent,
onto a yellow target line `y = m*·x + b*`, drawn on a Cartesian plane with green gridlines.

## Design
- **Tech:** one self-contained `index.html` (HTML + canvas + plain JavaScript), with no
  build step and no dependencies. Open it by double-clicking.
- **Plane:** x and y run from -10 to 10, with green gridlines every 1 unit and brighter green axes.
- **Random lines:** slope m in [-3, 3], intercept b in [-6, 6]. Redraw the target if it
  starts too close to the blue line.
- **Loss (mean squared vertical distance between the lines):**
  `L(m, b) = (1/N) Σ ((m·xᵢ + b) − (m*·xᵢ + b*))²` over N evenly spaced xᵢ in [-10, 10].
  - `∂L/∂m = (2/N) Σ (Δm·xᵢ + Δb)·xᵢ`, `∂L/∂b = (2/N) Σ (Δm·xᵢ + Δb)`
  - Update: `m ← m − η·∂L/∂m`, `b ← b − η·∂L/∂b` (η is the step size)
- **Animation:** one gradient step per animation frame. Show the live equations, the
  iteration count and the loss.
- **Convergence:** when |Δm| and |Δb| are both < 1e-3, stop and show the banner
  **"Equations converged successfully!"** at the top.
- **Divergence guard:** if the loss blows up (step size too large), stop and say so.
- **Controls:** a step-size input (slider plus number box, about 0.001 to 0.05,
  default 0.01) and a **Start Over** button that picks two new random lines and restarts.

## Tasks
- [x] Build `index.html` (canvas, grid, lines, gradient-descent loop, controls, banner)
- [x] Verify the gradient math with a quick numeric check (analytic vs finite difference)
- [x] Verify convergence at default, small and large step sizes (math, via `tests/check_math.py`)
- [ ] Visual check in a browser (animation, colours, banner, Start Over): needs the user, since Node and browser automation aren't available here
- [x] Add a review section here

## Review
- Chosen: single `index.html` file, with distance between the lines as the loss (user approved, 2026-11-30).
- Node isn't installed, so the JS math was mirrored in `tests/check_math.py` and run with the project venv:
  - Analytic gradient vs central finite difference: worst relative error 9.65e-08 over 200 random pairs.
  - η = 0.02 → median 205 steps (~3.4 s); η = 0.01 (default) → median 413 (~6.9 s);
    η = 0.001 (slider min) → median 4130 (~69 s). All 500 random starts per η converged.
  - Hessian = diag(70, 2), so the critical step size is 2/70 ≈ 0.0286. The simulation converges at 0.95×
    and diverges at 1.05×; the slider max 0.05 diverges in 10 steps, which shows the red banner.
- Slope converges about 35× faster than intercept (curvature 70 vs 2), so the blue line first rotates
  parallel to the yellow one, then slides into place.

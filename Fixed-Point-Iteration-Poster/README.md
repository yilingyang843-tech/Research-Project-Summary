# Fixed-Point Iteration for Several Variables

## Project Overview

This project explores numerical methods for solving a coupled three-variable nonlinear system using fixed-point iteration.

The study compares three iterative schemes: Jacobi, Gauss–Seidel, and Under-Relaxed Jacobi. The main focus is to investigate their convergence behavior, computational efficiency, and sensitivity to different initial guesses.

## Methods

Three fixed-point iteration schemes are implemented and evaluated:

- **Jacobi Method:** Updates all variables simultaneously using values from the previous iteration.
- **Gauss–Seidel Method:** Updates variables sequentially, incorporating newly computed values immediately.
- **Under-Relaxed Jacobi Method:** Introduces a relaxation parameter to adjust the standard Jacobi update.

Local convergence is also investigated through iteration Jacobian matrices and spectral radius analysis.

## Numerical Experiments

Experiments are conducted using six different initial guesses under identical stopping criteria.

The numerical analysis includes:
- Three-dimensional iteration trajectories.
- Convergence curves for different initial guesses.
- Iteration count comparisons.
- Theoretical and experimental convergence analysis.

## Key Findings

- All three methods achieved a 100% convergence success rate across the six tested initial guesses.
- Gauss–Seidel achieved the fastest convergence, with an average of 15.83 iterations.
- Under-relaxed Jacobi reduced the average iteration count by 62.80% compared with standard Jacobi.
- Experimental results were consistent with the theoretical spectral radius analysis.

## Real-Life Application

A simplified two-bus power-flow model is introduced to illustrate the engineering application of fixed-point iteration in electrical power systems. The model also demonstrates how loading conditions affect voltage solutions.

## References

- Burden, Faires, and Burden (2016), *Numerical Analysis*, 10th Edition.
- Ortega and Rheinboldt (1970), *Iterative Solution of Nonlinear Equations in Several Variables*.
- Kelley (1995), *Iterative Methods for Linear and Nonlinear Equations*.
- Bolognani and Zampieri (2016), *On the Existence and Linear Approximation of the Power Flow Solution in Power Distribution Networks*.

---

**Course:** MATH 3940 – Numerical Analysis  
**Poster:** Yiling Yang

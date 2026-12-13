import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar

# ============================================================
# 1. GLOBAL SETTINGS
# ============================================================

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 12,

    "axes.titlesize": 17,
    "axes.titleweight": "bold",

    "axes.labelsize": 13,
    "axes.labelweight": "bold",

    "xtick.labelsize": 11,
    "ytick.labelsize": 11,

    "legend.fontsize": 10,

    "mathtext.fontset": "stix",
    "axes.unicode_minus": False
})

np.set_printoptions(precision=6, suppress=True)

# ============================================================
# 2. PROBLEM DEFINITION
# ============================================================

def G(x):
    """
    Fixed-point mapping:
        x = G(x)
    """
    x1, x2, x3 = x

    return np.array([
        0.9 * np.cos(x2 * x3) + 1 - 0.9 * np.cos(1),
        0.8 * np.exp(-x1 * x3) + 1 - 0.8 * np.exp(-1),
        0.7 * np.sin(x1 + x2) + 1 - 0.7 * np.sin(2)
    ])

def F(x):
    """
    Original nonlinear system:
        F(x) = x - G(x) = 0
    """
    return np.asarray(x) - G(x)

x_star = np.array([1.0, 1.0, 1.0])

TOL = 1e-8
MAX_ITER = 1000

METHODS = [
    "Jacobi",
    "Gauss-Seidel",
    "Under-Relaxed Jacobi"
]

# ============================================================
# 3. JACOBIAN MATRICES
# ============================================================

a = 0.9 * np.sin(1)
b = 0.8 * np.exp(-1)
c = 0.7 * np.cos(2)

# Jacobi Jacobian
J_J = np.array([
    [0, -a, -a],
    [-b, 0, -b],
    [c, c, 0]
])

# Gauss-Seidel Jacobian
J_GS = np.array([
    [0, -a, -a],
    [0, a*b, b*(a-1)],
    [0, c*(a*b-a), c*(a*b-a-b)]
])

def spectral_radius(J):
    eigvals = np.linalg.eigvals(J)
    return np.max(np.abs(eigvals))

# ============================================================
# 4. OPTIMAL OMEGA
# ============================================================

eig_J = np.linalg.eigvals(J_J)

if not np.allclose(eig_J.imag, 0, atol=1e-10):
    raise ValueError("The theoretical omega formula assumes real eigenvalues.")

lambda_min = np.min(eig_J.real)
lambda_max = np.max(eig_J.real)

omega_theoretical = 2 / (2 - lambda_min - lambda_max)

def relaxed_jacobian(omega):
    return (1 - omega) * np.eye(3) + omega * J_J

def relaxed_rho(omega):
    return spectral_radius(relaxed_jacobian(omega))

optimization = minimize_scalar(
    relaxed_rho,
    bounds=(1e-8, 1.0),
    method="bounded",
    options={"xatol": 1e-13}
)

omega_numerical = optimization.x
OMEGA = omega_theoretical

J_R = relaxed_jacobian(OMEGA)

# ============================================================
# 5. PRINT THEORETICAL RESULTS
# ============================================================

print("=" * 70)
print("THEORETICAL RESULTS")
print("=" * 70)

for name, J in [
    ("Jacobi", J_J),
    ("Gauss-Seidel", J_GS),
    ("Under-Relaxed Jacobi", J_R)
]:
    print(f"\n{name}")
    print("-" * 40)
    print("Jacobian Matrix:")
    print(J)
    print("Eigenvalues:")
    print(np.linalg.eigvals(J))
    print("Spectral Radius:")
    print(f"{spectral_radius(J):.8f}")

print("\n" + "=" * 70)
print("OPTIMAL OMEGA")
print("=" * 70)
print(f"Theoretical omega = {omega_theoretical:.10f}")
print(f"Numerical omega   = {omega_numerical:.10f}")
print(f"rho(J_R) at omega_opt = {relaxed_rho(OMEGA):.10f}")

# ============================================================
# 6. ITERATION FUNCTION
# ============================================================

def iterate(x0, method, tol=TOL, max_iter=MAX_ITER):
    x = np.array(x0, dtype=float)
    history = [x.copy()]

    for k in range(1, max_iter + 1):

        # Jacobi
        if method == "Jacobi":
            x_new = G(x)

        # Gauss-Seidel
        elif method == "Gauss-Seidel":
            x1_new = 0.9 * np.cos(x[1] * x[2]) + 1 - 0.9 * np.cos(1)
            x2_new = 0.8 * np.exp(-x1_new * x[2]) + 1 - 0.8 * np.exp(-1)
            x3_new = 0.7 * np.sin(x1_new + x2_new) + 1 - 0.7 * np.sin(2)

            x_new = np.array([x1_new, x2_new, x3_new])

        # Under-Relaxed Jacobi
        elif method == "Under-Relaxed Jacobi":
            x_new = (1 - OMEGA) * x + OMEGA * G(x)

        else:
            raise ValueError("Unknown method.")

        # Check divergence
        if (not np.all(np.isfinite(x_new))) or np.linalg.norm(x_new) > 1e8:
            return {
                "history": np.array(history),
                "iterations": k,
                "converged": False,
                "final": x,
                "reason": "Diverged"
            }

        history.append(x_new.copy())

        step_error = np.linalg.norm(x_new - x, ord=2)
        residual_error = np.linalg.norm(F(x_new), ord=2)

        x = x_new

        if step_error < tol and residual_error < tol:
            return {
                "history": np.array(history),
                "iterations": k,
                "converged": True,
                "final": x,
                "reason": "Converged"
            }

    return {
        "history": np.array(history),
        "iterations": max_iter,
        "converged": False,
        "final": x,
        "reason": "Maximum iterations reached"
    }

# ============================================================
# 7. CHOOSE MULTIPLE INITIAL GUESSES
# ============================================================

initial_guesses = [
    np.array([0.2, 0.2, 0.2]),
    np.array([0.5, 0.5, 0.5]),
    np.array([0.8, 1.2, 0.6]),
    np.array([1.2, 0.8, 1.4]),
    np.array([1.5, 1.5, 1.5]),
    np.array([1.8, 1.0, 0.4]),
]

initial_labels = [
    r"$x^{(0)}=(0.2,0.2,0.2)$",
    r"$x^{(0)}=(0.5,0.5,0.5)$",
    r"$x^{(0)}=(0.8,1.2,0.6)$",
    r"$x^{(0)}=(1.2,0.8,1.4)$",
    r"$x^{(0)}=(1.5,1.5,1.5)$",
    r"$x^{(0)}=(1.8,1.0,0.4)$"
]

# ============================================================
# 8. RUN ALL EXPERIMENTS
# ============================================================

all_results = {}

for method in METHODS:
    all_results[method] = []

    for i, x0 in enumerate(initial_guesses):
        result = iterate(x0, method)

        all_results[method].append({
            "initial_index": i + 1,
            "initial_guess": x0,
            "label": initial_labels[i],
            "result": result
        })

# ============================================================
# 9. 3D TRAJECTORY PLOTS
#    ONE FIGURE FOR EACH METHOD
# ============================================================

colors = plt.cm.tab10(np.linspace(0, 1, len(initial_guesses)))

for method in METHODS:

    fig = plt.figure(figsize=(8.5, 6.5))
    ax = fig.add_subplot(111, projection="3d")

    for j, item in enumerate(all_results[method]):

        history = item["result"]["history"]
        label = item["label"]

        ax.plot(
            history[:, 0],
            history[:, 1],
            history[:, 2],
            color=colors[j],
            marker="o",
            markersize=3,
            linewidth=1.8,
            markevery=max(1, len(history)//10),
            label=label
        )

        # mark initial point
        ax.scatter(
            history[0, 0],
            history[0, 1],
            history[0, 2],
            color=colors[j],
            marker="s",
            s=50
        )

    # fixed point
    ax.scatter(
        *x_star,
        color="black",
        marker="*",
        s=180,
        label=r"Fixed point $(1,1,1)$"
    )

    ax.set_title(
        f"{method}: 3D Iteration Trajectories",
        fontweight="bold",
        pad=14
    )

    ax.set_xlabel("$x$", fontweight="bold")
    ax.set_ylabel("$y$", fontweight="bold")
    ax.set_zlabel("$z$", fontweight="bold")

    ax.legend(loc="best", fontsize=8)
    ax.set_box_aspect((1, 1, 1))

    plt.tight_layout()
    plt.show()

# ============================================================
# 10. CONVERGENCE CURVES
#     ONE FIGURE FOR EACH METHOD
# ============================================================

for method in METHODS:

    fig, ax = plt.subplots(figsize=(8.5, 5.8))

    for j, item in enumerate(all_results[method]):

        history = item["result"]["history"]
        label = item["label"]

        errors = np.linalg.norm(history - x_star, axis=1)

        ax.semilogy(
            np.arange(len(errors)),
            errors,
            color=colors[j],
            marker="o",
            markersize=3,
            markevery=max(1, len(errors)//10),
            linewidth=1.8,
            label=label
        )

    ax.axhline(
        TOL,
        linestyle="--",
        linewidth=1.5,
        color="black",
        label=r"Tolerance $10^{-8}$"
    )

    ax.set_title(
        f"{method}: Convergence Curves",
        fontweight="bold",
        pad=14
    )

    ax.set_xlabel(r"Iteration $k$", fontweight="bold")
    ax.set_ylabel(
        r"Error Norm $\|\mathbf{x}^{(k)}-\mathbf{x}^*\|_2$",
        fontweight="bold"
    )

    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.show()

# ============================================================
# 11. TABLES FOR EACH METHOD
# ============================================================

tables_by_method = {}

for method in METHODS:

    rows = []

    for item in all_results[method]:

        x0 = item["initial_guess"]
        result = item["result"]

        final_x = result["final"]
        final_residual = np.linalg.norm(F(final_x))
        final_error = np.linalg.norm(final_x - x_star)

        rows.append({
            "Initial #": item["initial_index"],
            "Initial Guess": tuple(np.round(x0, 3)),
            "Converged": result["converged"],
            "Iterations": result["iterations"],
            "Final Residual": final_residual,
            "Final Error": final_error
        })

    df = pd.DataFrame(rows)
    tables_by_method[method] = df

    print("\n" + "=" * 90)
    print(f"{method.upper()} RESULTS TABLE")
    print("=" * 90)
    print(df.to_string(index=False))

# ============================================================
# 12. COMBINED SUMMARY TABLE
# ============================================================

combined_rows = []

for method in METHODS:
    for item in all_results[method]:

        x0 = item["initial_guess"]
        result = item["result"]

        combined_rows.append({
            "Method": method,
            "Initial #": item["initial_index"],
            "Initial Guess": tuple(np.round(x0, 3)),
            "Converged": result["converged"],
            "Iterations": result["iterations"],
            "Final Residual": np.linalg.norm(F(result["final"])),
            "Final Error": np.linalg.norm(result["final"] - x_star)
        })

combined_df = pd.DataFrame(combined_rows)

print("\n" + "=" * 100)
print("COMBINED RESULTS TABLE")
print("=" * 100)
print(combined_df.to_string(index=False))

# ============================================================
# 13. MEAN / MEDIAN TABLE FOR POSTER USE
# ============================================================

summary_rows = []

for method in METHODS:

    df = tables_by_method[method]

    summary_rows.append({
        "Method": method,
        "Mean Iterations": df["Iterations"].mean(),
        "Median Iterations": df["Iterations"].median(),
        "Min Iterations": df["Iterations"].min(),
        "Max Iterations": df["Iterations"].max(),
        "Success Rate (%)": 100 * df["Converged"].mean()
    })

summary_df = pd.DataFrame(summary_rows)

print("\n" + "=" * 90)
print("SUMMARY TABLE")
print("=" * 90)
print(summary_df.to_string(index=False))

# ============================================================
# 14. OPTIONAL BAR CHART FOR MEAN ITERATIONS
# ============================================================

fig, ax = plt.subplots(figsize=(8, 5.5))

ax.bar(
    summary_df["Method"],
    summary_df["Mean Iterations"]
)

ax.set_title(
    "Mean Iteration Counts Across Selected Initial Guesses",
    fontweight="bold",
    pad=14
)

ax.set_xlabel("Method", fontweight="bold")
ax.set_ylabel("Mean Iterations", fontweight="bold")

ax.grid(True, axis="y", alpha=0.3)

plt.tight_layout()
plt.show()

print("\n" + "=" * 70)
print("ALL EXPERIMENTS COMPLETED")
print("=" * 70)
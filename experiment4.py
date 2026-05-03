import numpy as np
import matplotlib.pyplot as plt
import time

# ======================================
# PARAMETERS
# ======================================
S0 = 100
K = 100
r = 0.05
T = 1.0

kappa = 2.0
theta_v = 0.04
sigma_v = 0.3
rho = -0.7
v0 = 0.04

epsilons = [0.20, 0.10, 0.05, 0.02]

np.random.seed(42)


# ======================================
# CORRELATED NORMALS
# ======================================
def correlated_normals(n):
    z1 = np.random.randn(n)
    z2 = np.random.randn(n)

    w1 = z1
    w2 = rho * z1 + np.sqrt(1 - rho**2) * z2

    return w1, w2


# ======================================
# SINGLE LEVEL HESTON
# ======================================
def simulate_level(n, M):
    dt = T / M

    S = np.full(n, S0)
    v = np.full(n, v0)

    X_sum = np.zeros(n)

    for _ in range(M):
        z1, z2 = correlated_normals(n)

        v = np.maximum(
            v + kappa * (theta_v - v) * dt
            + sigma_v * np.sqrt(np.maximum(v, 0)) * np.sqrt(dt) * z2,
            1e-10
        )

        S = S * np.exp(
            (r - 0.5 * v) * dt
            + np.sqrt(v * dt) * z1
        )

        X_sum += np.log(S)

    payoff = np.exp(-r * T) * np.maximum(S - K, 0)

    U = X_sum / M

    return payoff, U


# ======================================
# STANDARD MLMC
# ======================================
def standard_mlmc(eps):
    total_cost = 0

    levels = [16, 32, 64, 128]

    estimate = 0

    for M in levels:
        n = int(1 / (eps**2))

        payoff, _ = simulate_level(n, M)

        estimate += np.mean(payoff)

        total_cost += n * M

    estimate /= len(levels)

    return estimate, total_cost


# ======================================
# HYBRID MLMC
# ======================================
def hybrid_mlmc(eps):
    total_cost = 0

    levels = [16, 32, 64, 128]

    estimate = 0

    for M in levels:
        n = int(0.7 / (eps**2))

        payoff, U = simulate_level(n, M)

        phi = (U - np.mean(U)) / np.std(U)

        beta = np.mean(payoff * phi)

        corrected = payoff - beta * phi

        estimate += np.mean(corrected)

        total_cost += n * M

    estimate /= len(levels)

    return estimate, total_cost


# ======================================
# REFERENCE VALUE
# ======================================
ref_payoff, _ = simulate_level(200000, 512)
V_true = np.mean(ref_payoff)


# ======================================
# RUN EXPERIMENT
# ======================================
standard_costs = []
hybrid_costs = []

standard_errors = []
hybrid_errors = []

for eps in epsilons:

    # standard
    start = time.time()

    est_std, cost_std = standard_mlmc(eps)

    runtime_std = time.time() - start

    err_std = abs(est_std - V_true)

    # hybrid
    start = time.time()

    est_hyb, cost_hyb = hybrid_mlmc(eps)

    runtime_hyb = time.time() - start

    err_hyb = abs(est_hyb - V_true)

    standard_costs.append(cost_std)
    hybrid_costs.append(cost_hyb)

    standard_errors.append(err_std)
    hybrid_errors.append(err_hyb)

    print(f"\nEPS={eps}")
    print(f"Standard MLMC | Error={err_std:.6f} | Cost={cost_std}")
    print(f"Hybrid MLMC   | Error={err_hyb:.6f} | Cost={cost_hyb}")


# ======================================
# PLOT
# ======================================
plt.figure(figsize=(10, 6))

plt.loglog(
    standard_errors,
    standard_costs,
    marker="o",
    label="Standard MLMC"
)

plt.loglog(
    hybrid_errors,
    hybrid_costs,
    marker="o",
    label="Hybrid MLMC"
)

plt.xlabel("Absolute Error")
plt.ylabel("Computational Cost")
plt.title("Experiment 4: MLMC Complexity Scaling")

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig("mlmc_complexity.png")

print("\nPlot saved: mlmc_complexity.png")


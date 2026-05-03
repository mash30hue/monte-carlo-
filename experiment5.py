import numpy as np
import matplotlib.pyplot as plt

# ======================================
# CALIBRATED PARAMETERS
# ======================================
S0 = 680.0
K = 680.0
r = 0.05
T = 30 / 365

kappa = 0.10
theta_v = 0.58533147
sigma_v = 1.07228632
rho = 0.44043893
v0 = 0.30259462

N = 50000
M = 100
dt = T / M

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
# SIMULATION
# ======================================
def simulate_heston():
    S = np.full(N, S0)
    v = np.full(N, v0)

    X_sum = np.zeros(N)

    for _ in range(M):

        z1, z2 = correlated_normals(N)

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

    U = X_sum / M

    return S, U


# ======================================
# PAYOFF
# ======================================
S_T, U = simulate_heston()

Y = np.exp(-r * T) * np.maximum(S_T - K, 0)

# ======================================
# AIS
# ======================================
theta_star = 0.20

X_T = np.log(S_T)

weights = np.exp(-theta_star * X_T)

Y_theta = Y * weights


# ======================================
# SPECTRAL CONTROL VARIATE
# ======================================
phi = (U - np.mean(U)) / np.std(U)

beta = np.mean(Y_theta * phi)

Z = Y_theta - beta * phi


# ======================================
# VARIANCES
# ======================================
var_plain = np.var(Y)
var_ais = np.var(Y_theta)
var_scv = np.var(Z)

variances = [
    var_plain,
    var_ais,
    var_scv
]

labels = [
    "Plain MC",
    "AIS",
    "AIS + SCV"
]


# ======================================
# RESULTS
# ======================================
print("\n==============================")
print("Real Market Variance Reduction")
print("==============================")

for label, var in zip(labels, variances):
    print(f"{label}: {var:.6f}")

print("\nEfficiency ratios:")

for label, var in zip(labels, variances):
    print(f"{label}: {var_plain / var:.4f}x")


# ======================================
# PLOT
# ======================================
plt.figure(figsize=(10, 6))

plt.bar(labels, variances)

plt.ylabel("Variance")
plt.title("Experiment 5: Real Market Variance Reduction")

plt.grid(True)

plt.tight_layout()

plt.savefig("real_market_variance.png")

print("\nPlot saved: real_market_variance.png")


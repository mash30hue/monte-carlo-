import numpy as np
import matplotlib.pyplot as plt

S0 = 100
K = 100
r = 0.05
T = 1.0

kappa = 2.0
theta_v = 0.04
sigma_v = 0.3
rho = -0.7
v0 = 0.04

TOTAL_N = 50000
M = 252
dt = T / M

pilot_fractions = [0.02, 0.05, 0.1, 0.2, 0.3, 0.5]

np.random.seed(42)


def correlated_normals(n):
    z1 = np.random.randn(n)
    z2 = np.random.randn(n)

    w1 = z1
    w2 = rho * z1 + np.sqrt(1 - rho**2) * z2

    return w1, w2


def simulate_heston(n):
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

    U = X_sum / M

    return S, U


reference_ST, _ = simulate_heston(100000)
reference_Y = np.exp(-r * T) * np.maximum(reference_ST - K, 0)
V_true = np.mean(reference_Y)

mse_values = []

for lam in pilot_fractions:

    pilot_n = int(TOTAL_N * lam)
    main_n = TOTAL_N - pilot_n

    pilot_ST, pilot_U = simulate_heston(pilot_n)

    pilot_Y = np.exp(-r * T) * np.maximum(pilot_ST - K, 0)

    phi = (pilot_U - np.mean(pilot_U)) / np.std(pilot_U)

    beta_hat = np.mean(pilot_Y * phi)

    main_ST, main_U = simulate_heston(main_n)

    main_Y = np.exp(-r * T) * np.maximum(main_ST - K, 0)

    phi_main = (main_U - np.mean(main_U)) / np.std(main_U)

    corrected = main_Y - beta_hat * phi_main

    estimator = np.mean(corrected)

    mse = (estimator - V_true) ** 2

    mse_values.append(mse)

    print(f"lambda={lam:.2f} | MSE={mse:.8f}")


plt.figure(figsize=(10, 6))
plt.plot(pilot_fractions, mse_values, marker="o")
plt.xlabel("Pilot Fraction")
plt.ylabel("MSE")
plt.title("Pilot Allocation Study")
plt.grid(True)
plt.tight_layout()
plt.savefig("pilot_allocation_fixed.png")

print("\nPlot saved: pilot_allocation_fixed.png")


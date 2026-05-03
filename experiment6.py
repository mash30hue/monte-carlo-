import numpy as np
import matplotlib.pyplot as plt

assets = {
    "SPY": {
        "S0": 680,
        "kappa": 0.10,
        "theta_v": 0.5853,
        "sigma_v": 1.0723,
        "rho": 0.4404,
        "v0": 0.3026
    },
    "QQQ": {
        "S0": 580,
        "kappa": 0.20,
        "theta_v": 0.45,
        "sigma_v": 0.90,
        "rho": 0.20,
        "v0": 0.25
    },
    "AAPL": {
        "S0": 240,
        "kappa": 0.30,
        "theta_v": 0.30,
        "sigma_v": 0.80,
        "rho": -0.20,
        "v0": 0.20
    }
}

r = 0.05
T = 30 / 365
N = 30000
M = 100
dt = T / M

np.random.seed(42)


def simulate(asset):

    S0 = asset["S0"]
    kappa = asset["kappa"]
    theta_v = asset["theta_v"]
    sigma_v = asset["sigma_v"]
    rho = asset["rho"]
    v0 = asset["v0"]

    S = np.full(N, S0)
    v = np.full(N, v0)

    X_sum = np.zeros(N)

    for _ in range(M):

        z1 = np.random.randn(N)
        z2 = np.random.randn(N)

        w1 = z1
        w2 = rho * z1 + np.sqrt(1 - rho**2) * z2

        v = np.maximum(
            v + kappa * (theta_v - v) * dt
            + sigma_v * np.sqrt(np.maximum(v, 0)) * np.sqrt(dt) * w2,
            1e-10
        )

        S = S * np.exp(
            (r - 0.5 * v) * dt
            + np.sqrt(v * dt) * w1
        )

        X_sum += np.log(S)

    return S, X_sum / M


results = {}

for name, asset in assets.items():

    S_T, U = simulate(asset)

    K = asset["S0"]

    Y = np.exp(-r * T) * np.maximum(S_T - K, 0)

    X_T = np.log(S_T)

    theta_star = 0.2

    weights = np.exp(-theta_star * X_T)

    Y_theta = Y * weights

    phi = (U - np.mean(U)) / np.std(U)

    beta = np.mean(Y_theta * phi)

    Z = Y_theta - beta * phi

    var_plain = np.var(Y)
    var_scv = np.var(Z)

    efficiency = var_plain / var_scv

    results[name] = efficiency

    print(f"{name} efficiency: {efficiency:.4f}x")


names = list(results.keys())
values = list(results.values())

plt.figure(figsize=(10, 6))
plt.bar(names, values)

plt.ylabel("Efficiency Ratio")
plt.title("Cross-Asset Robustness")

plt.grid(True)
plt.tight_layout()

plt.savefig("cross_asset_robustness.png")

print("\nPlot saved: cross_asset_robustness.png")


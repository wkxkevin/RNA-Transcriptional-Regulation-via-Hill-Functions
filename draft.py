import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import root

# ============================================================
# PARAMETERS
# ============================================================

alpha = 10 ** (-11.5)
beta = 10 ** (-3.5)
gamma = 10 ** (-4.5)

alpha_max = 10 ** (-10.5)

# Activator
alpha_p = 10 ** (-12)
delta_p = 10 ** (-5.5)
mu_p = 10 ** (0.5)
K_p = 10 ** (-9.5)
n = 1

# Repressor
alpha_r = 10 ** (-12)
delta_r = 10 ** (-5.5)
mu_r = 10 ** (0.5)
K_r = 10 ** (-9.5)
m = 1

# ============================================================
# ODE SYSTEMS (steady-state form)
# ============================================================


def system_activator(y, alpha_max_val, mu_p_val, alpha_p_val):
    p, u, s = y
    return [
        alpha_p_val - delta_p * p - mu_p_val * s,
        alpha_max_val * (p**n / (K_p**n + p**n)) - beta * u,
        beta * u - gamma * s,
    ]


def system_repressor(y, alpha_max_val, mu_r_val, alpha_r_val):
    r, u, s = y
    return [
        alpha_r_val - delta_r * r + mu_r_val * s,
        alpha_max_val * (K_r**m / (K_r**m + r**m)) - beta * u,
        beta * u - gamma * s,
    ]


def system_4d(y, alpha_max_val, mu_p_val, mu_r_val, alpha_p_val, alpha_r_val):
    p, r, u, s = y
    return [
        alpha_p_val - delta_p * p - mu_p_val * s,
        alpha_r_val - delta_r * r + mu_r_val * s,
        alpha_max_val * (p**n / (K_p**n + p**n)) * (K_r**m / (K_r**m + r**m))
        - beta * u,
        beta * u - gamma * s,
    ]


# ============================================================
# FAST STEADY STATE SOLVER
# ============================================================


def get_ss(func, y0, args):
    sol = root(lambda y: func(y, *args), y0, method="hybr")
    return sol.x


# ============================================================
# PARAMETER SWEEPS
# ============================================================

N = 10000

alpha_p_vals = np.logspace(-13, -10, N)
alpha_r_vals = np.logspace(-13, -10, N)
mu_p_vals = np.logspace(-1, 2, N)
mu_r_vals = np.logspace(-1, 2, N)

# ============================================================
# 3D ACTIVATOR
# ============================================================

print("Running 3D Activator...")

y_prev = [alpha_p / delta_p, 1e-12, 1e-12]

s_act_alpha_p = []
for ap in alpha_p_vals:
    ss = get_ss(system_activator, y_prev, (alpha_max, mu_p, ap))
    s_act_alpha_p.append(ss[2])
    y_prev = ss

y_prev = [alpha_p / delta_p, 1e-12, 1e-12]

s_act_mu = []
for mu in mu_p_vals:
    ss = get_ss(system_activator, y_prev, (alpha_max, mu, alpha_p))
    s_act_mu.append(ss[2])
    y_prev = ss

# ============================================================
# 3D REPRESSOR
# ============================================================

print("Running 3D Repressor...")

y_prev = [alpha_r / delta_r, 1e-12, 1e-12]

s_rep_alpha_r = []
for ar in alpha_r_vals:
    ss = get_ss(system_repressor, y_prev, (alpha_max, mu_r, ar))
    s_rep_alpha_r.append(ss[2])
    y_prev = ss

y_prev = [alpha_r / delta_r, 1e-12, 1e-12]

s_rep_mu = []
for mu in mu_r_vals:
    ss = get_ss(system_repressor, y_prev, (alpha_max, mu, alpha_r))
    s_rep_mu.append(ss[2])
    y_prev = ss

# ============================================================
# 4D SYSTEM
# ============================================================

print("Running 4D system...")

y_prev = [alpha_p / delta_p, alpha_r / delta_r, 1e-12, 1e-12]

s_4d_alpha_p = []
for ap in alpha_p_vals:
    ss = get_ss(system_4d, y_prev, (alpha_max, mu_p, mu_r, ap, alpha_r))
    s_4d_alpha_p.append(ss[3])
    y_prev = ss

y_prev = [alpha_p / delta_p, alpha_r / delta_r, 1e-12, 1e-12]

s_4d_mu_p = []
for mu in mu_p_vals:
    ss = get_ss(system_4d, y_prev, (alpha_max, mu, mu_r, alpha_p, alpha_r))
    s_4d_mu_p.append(ss[3])
    y_prev = ss

y_prev = [alpha_p / delta_p, alpha_r / delta_r, 1e-12, 1e-12]

s_4d_alpha_r = []
for ar in alpha_r_vals:
    ss = get_ss(system_4d, y_prev, (alpha_max, mu_p, mu_r, alpha_p, ar))
    s_4d_alpha_r.append(ss[3])
    y_prev = ss

y_prev = [alpha_p / delta_p, alpha_r / delta_r, 1e-12, 1e-12]

s_4d_mu_r = []
for mu in mu_r_vals:
    ss = get_ss(system_4d, y_prev, (alpha_max, mu_p, mu, alpha_p, alpha_r))
    s_4d_mu_r.append(ss[3])
    y_prev = ss

# ============================================================
# PLOTTING
# ============================================================

print("Saving plots...")
plt.tight_layout(rect=[0, 0, 1, 0.95])

# 3D plots
fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)

axes[0, 0].plot(alpha_p_vals, s_act_alpha_p)
axes[0, 0].set_xscale("log")
axes[0, 0].set_yscale("log")
axes[0, 0].set_title("Activator: α_p vs s*")

axes[0, 1].plot(mu_p_vals, s_act_mu)
axes[0, 1].set_xscale("log")
axes[0, 1].set_yscale("log")
axes[0, 1].set_title("Activator: μ_p vs s*")

axes[1, 0].plot(alpha_r_vals, s_rep_alpha_r)
axes[1, 0].set_xscale("log")
axes[1, 0].set_yscale("log")
axes[1, 0].set_title("Repressor: α_r vs s*")

axes[1, 1].plot(mu_r_vals, s_rep_mu)
axes[1, 1].set_xscale("log")
axes[1, 1].set_yscale("log")
axes[1, 1].set_title("Repressor: μ_r vs s*")

plt.tight_layout()
plt.savefig("bifurcation_3d.png", dpi=150)

# 4D plots
fig2, axes2 = plt.subplots(2, 2, figsize=(10, 8))

axes2[0, 0].plot(alpha_p_vals, s_4d_alpha_p)
axes2[0, 0].set_xscale("log")
axes2[0, 0].set_yscale("log")
axes2[0, 0].set_title("4D: α_p vs s*")

axes2[0, 1].plot(mu_p_vals, s_4d_mu_p)
axes2[0, 1].set_xscale("log")
axes2[0, 1].set_yscale("log")
axes2[0, 1].set_title("4D: μ_p vs s*")

axes2[1, 0].plot(alpha_r_vals, s_4d_alpha_r)
axes2[1, 0].set_xscale("log")
axes2[1, 0].set_yscale("log")
axes2[1, 0].set_title("4D: α_r vs s*")

axes2[1, 1].plot(mu_r_vals, s_4d_mu_r)
axes2[1, 1].set_xscale("log")
axes2[1, 1].set_yscale("log")
axes2[1, 1].set_title("4D: μ_r vs s*")

plt.tight_layout()
plt.savefig("bifurcation_4d.png", dpi=150)

print("Done. Saved as bifurcation_3d.png and bifurcation_4d.png")

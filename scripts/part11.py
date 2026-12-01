# Figures for the chapter on GANs and their GBC equivalents (numpy only).
# The neural network experiment itself is in scripts/gan_gbc (PyTorch).
import numpy as np
from common import *

# Jensen Shannon divergence saturates, Wasserstein distance does not
x = np.linspace(-3, 9, 24001); dx = x[1] - x[0]; s = 0.25
def dens(m): return np.exp(-(x - m) ** 2 / (2 * s * s)) / (s * np.sqrt(2 * np.pi))
dl = np.linspace(0, 6, 61); js = []; w1 = []
p = dens(0.0)
for d in dl:
    q = dens(d); m = 0.5 * (p + q)
    kl = lambda a: np.sum(np.where(a > 1e-300, a * np.log(np.maximum(a, 1e-300) / np.maximum(m, 1e-300)), 0.0)) * dx
    js.append(0.5 * kl(p) + 0.5 * kl(q)); w1.append(d)
f, ax = fig()
ax.plot(dl, js, label="Jensen Shannon divergence"); ax.plot(dl, np.array(w1) / 6 * np.log(2) * 1.6, label="Wasserstein distance (rescaled)")
ax.axhline(np.log(2), color=INK2, ls=":"); ax.text(4.1, np.log(2) - 0.07, "log 2", color=INK2)
ax.set_xlabel("separation of the two distributions"); ax.set_ylabel("discrepancy"); ax.legend(loc="upper left"); ax.set_title("A saturating divergence gives the generator no gradient")
save(f, "chgan_jsw")

# Exact posteriors and quantile functions for the bimodal model
g = np.linspace(-4, 4, 4000); dg = g[1] - g[0]
f, axs = plt.subplots(1, 2, figsize=(6.6, 2.9))
for k, y0 in enumerate([0.5, 1.0, 2.0, 3.0]):
    lp = -g ** 2 / 2 - (y0 - g ** 2) ** 2 / (2 * 0.25); pp = np.exp(lp - lp.max()); pp /= pp.sum() * dg; cdf = np.cumsum(pp) * dg
    axs[0].plot(g, pp, color=C[k], label="$y_0=%g$" % y0)
    tau = np.linspace(0.002, 0.998, 500); axs[1].plot(tau, np.interp(tau, cdf, g), color=C[k])
axs[0].set_xlim(-2.6, 2.6); axs[0].set_xlabel(r"$\theta$"); axs[0].set_ylabel("posterior density"); axs[0].legend(); axs[0].set_title("Exact posterior")
axs[1].set_xlabel(r"$\tau$"); axs[1].set_ylabel(r"$Q(\tau\mid y_0)$"); axs[1].set_title("Exact posterior quantile function")
f.tight_layout(); save(f, "chgan_exact")

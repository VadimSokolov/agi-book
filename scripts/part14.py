# Figures for recursive self improvement and for reinforcement learning with
# human verification.
import numpy as np
from math import erf, sqrt, pi, exp, comb
from common import *
NUM = {}
Phi = lambda z: 0.5 * (1 + erf(z / sqrt(2))); phi = lambda z: exp(-z * z / 2) / sqrt(2 * pi)

# 1. Growth regimes and the bottleneck law
f, axs = plt.subplots(1, 2, figsize=(6.6, 2.9))
t = np.linspace(0, 6, 600); a = 0.5
axs[0].semilogy(t, (1 + a * 0.5 * t) ** 2, label="$k=0.5$, polynomial"); axs[0].semilogy(t, np.exp(a * t), label="$k=1$, exponential")
tb = 1 / (a * 0.5); tt = t[t < tb - 1e-3]; axs[0].semilogy(tt, (1 - a * 0.5 * tt) ** (-2.0), label="$k=1.5$, finite time"); axs[0].axvline(tb, color=INK2, ls=":")
axs[0].set_ylim(1, 1e4); axs[0].set_xlabel("time"); axs[0].set_ylabel("capability $C(t)$"); axs[0].legend(fontsize=7.5); axs[0].set_title(r"$dC/dt=aC^k$")
s = np.logspace(0, 4, 200)
for i, fr in enumerate([0.5, 0.9, 0.99]):
    axs[1].loglog(s, 1 / ((1 - fr) + fr / s), color=C[i], label="automated share %g" % fr); NUM["amdahl_%g" % fr] = [1 / ((1 - fr) + fr / 100), 1 / (1 - fr)]
axs[1].set_xlabel("speedup of the automated part"); axs[1].set_ylabel("speedup of the whole loop"); axs[1].legend(fontsize=7.5); axs[1].set_title("The slowest stage sets the pace")
f.tight_layout(); save(f, "chrsi_growth")
NUM["blowup_time"] = tb

# 2. Policy iteration as recursive improvement
S, A, g = 30, 4, 0.95
P = RNG.dirichlet(np.ones(S) * 0.3, size=(S, A)); Rw = RNG.random((S, A))
V = np.zeros(S)
for _ in range(5000): V = (Rw + g * P @ V).max(1)
Vs = V; pol = np.zeros(S, dtype=int); err = []
for k in range(12):
    Pp = P[np.arange(S), pol]; rp = Rw[np.arange(S), pol]; Vp = np.linalg.solve(np.eye(S) - g * Pp, rp); err.append(np.abs(Vs - Vp).max())
    new = (Rw + g * P @ Vp).argmax(1)
    if np.all(new == pol): break
    pol = new
Vv = np.zeros(S); errv = []
for k in range(500): errv.append(np.abs(Vs - Vv).max()); Vv = (Rw + g * P @ Vv).max(1)
f, ax = fig()
ax.semilogy(np.maximum(err, 1e-14), "o-", label="policy iteration (generations)"); ax.semilogy(errv[:40], label="value iteration (sweeps)"); ax.semilogy(err[0] * g ** np.arange(40), color=INK2, ls=":", label=r"bound $\gamma^j$")
ax.set_ylim(1e-13, 50); ax.set_xlabel("generation or sweep $j$"); ax.set_ylabel(r"$\|V^\star-V_j\|_\infty$"); ax.legend(); ax.set_title("Self improvement in a fixed world stops at the optimum")
save(f, "chrsi_pi")
NUM["pi_rounds"] = len(err); NUM["pi_err"] = err[:5]; NUM["vi_sweeps_to_1e-6"] = int(np.argmax(np.array(errv) < 1e-6))

# 3. Self modification with a noisy evaluator
mu, tau = -0.5, 1.0
def gain(sn, c):
    s = sqrt(tau ** 2 + sn ** 2); z = (c - mu) / s
    return mu * (1 - Phi(z)) + tau ** 2 / s * phi(z)
sn = np.linspace(0, 5, 200)
naive = [gain(x, 0.0) for x in sn]; bayes = [gain(x, -mu * x ** 2 / tau ** 2) for x in sn]
G = 200; runs = 400
def traj(sn_, rule):
    d = RNG.normal(mu, tau, (runs, G)); y = d + RNG.normal(0, sn_, (runs, G)) if sn_ > 0 else d
    c = 0.0 if rule == "naive" else -mu * sn_ ** 2 / tau ** 2
    return np.cumsum(d * (y > c), 1).mean(0)
f, axs = plt.subplots(1, 2, figsize=(6.6, 2.9))
T_ex, T_bay, T_nai = traj(0.0, "naive"), traj(2.0, "bayes"), traj(2.0, "naive")
axs[0].plot(T_ex, label="exact evaluation"); axs[0].plot(T_bay, color=C[2], label="noisy, Bayes threshold"); axs[0].plot(T_nai, color=C[1], label="noisy, accept if it looks better")
axs[0].axhline(0, color=INK2, lw=0.7); axs[0].set_xlabel("generation"); axs[0].set_ylabel("capability gained"); axs[0].legend(fontsize=7.5); axs[0].set_title("200 generations of self modification")
axs[1].plot(sn, naive, color=C[1], label="accept if it looks better"); axs[1].plot(sn, bayes, color=C[2], label="Bayes threshold"); axs[1].axhline(0, color=INK2, lw=0.7)
axs[1].set_xlabel(r"evaluation noise $\sigma_e$"); axs[1].set_ylabel("expected gain per generation"); axs[1].legend(fontsize=7.5); axs[1].set_title("Noise turns improvement into decay")
f.tight_layout(); save(f, "chrsi_noisy")
NUM["gain_exact_naive2_bayes2"] = [gain(0, 0), gain(2.0, 0.0), gain(2.0, 2.0)]; i0 = int(np.argmax(np.array(naive) < 0)); NUM["naive_zero_crossing"] = sn[i0 - 1] + (sn[i0] - sn[i0 - 1]) * naive[i0 - 1] / (naive[i0 - 1] - naive[i0])
NUM["accept_rate_naive2_bayes2"] = [1 - Phi((0 - mu) / sqrt(5)), 1 - Phi((2 - mu) / sqrt(5))]
NUM["traj_end_exact_bayes_naive"] = [T_ex[-1], T_bay[-1], T_nai[-1]]
_ = [traj(0.0, "naive"), traj(2.0, "bayes"), traj(2.0, "naive")]  # discarded; keeps the random stream (and later figures) unchanged

# 4. Training on one's own output: collapse, and the anchor that prevents it
def collapse(n, fresh, gens=300, runs=20000):
    out = np.zeros(gens); m = np.zeros(runs); s2 = np.ones(runs); k = int(round(fresh * n))
    for t in range(gens):
        out[t] = s2.mean()
        x = np.concatenate([m[:, None] + np.sqrt(s2)[:, None] * RNG.normal(size=(runs, n - k)), RNG.normal(size=(runs, k))], 1)
        m, s2 = x.mean(1), x.var(1)
    return out
c20 = collapse(20, 0.0); c100 = collapse(100, 0.0); c20f = collapse(20, 0.2)
f, ax = fig()
ax.semilogy(c20, label="$n=20$, own output only"); ax.semilogy(c100, label="$n=100$, own output only"); ax.semilogy(c20f, color=C[2], label="$n=20$, one sample in five is real")
ax.semilogy(((20 - 1) / 20.0) ** np.arange(300), color=INK2, ls=":", label=r"$(1-1/n)^t$")
ax.set_xlabel("generation $t$"); ax.set_ylabel("fitted variance (true value 1)"); ax.legend(fontsize=7.5); ax.set_title("A model trained on itself forgets the tails")
save(f, "chrsi_collapse")
NUM["collapse_100gen_n20_n100_fresh"] = [c20[100], c100[100], c20f[100]]; NUM["collapse_300_fresh"] = c20f[-50:].mean(); NUM["collapse_theory_100"] = [(19 / 20) ** 100, (99 / 100) ** 100]

# 5. Human verification: noisy but unbiased verdicts, and panels of verifiers
def hv(alpha, zeta, steps=12000, lr=0.05, runs=100):
    out = np.zeros(steps)
    for r in range(runs):
        th = np.zeros(10); b = 0.0
        for t in range(steps):
            p = np.exp(th - th.max()); p /= p.sum(); a = RNG.choice(10, p=p); out[t] += p[0] / runs
            x = float(RNG.random() < (alpha if a == 0 else zeta)); g_ = -p; g_[a] += 1.0; th += lr * (x - b) * g_; b += 0.01 * (x - b)
    return out
h1 = hv(1.0, 0.0); h2 = hv(0.8, 0.3); h3 = hv(0.65, 0.45)
def first(v, lev=0.9): 
    i = np.argmax(v > lev); return i if v[i] > lev else np.nan
f, axs = plt.subplots(1, 2, figsize=(6.6, 2.9))
axs[0].plot(h1, label=r"exact, $\alpha-\zeta=1$"); axs[0].plot(h2, label=r"$\alpha=0.8$, $\zeta=0.3$"); axs[0].plot(h3, label=r"$\alpha=0.65$, $\zeta=0.45$")
axs[0].set_xscale("log"); axs[0].set_xlim(10, 12000); axs[0].set_xlabel("training step"); axs[0].set_ylabel("probability of the correct answer"); axs[0].legend(fontsize=7.5); axs[0].set_title("Noisy but unbiased verdicts")
ms = np.arange(1, 32, 2)
for i, q in enumerate([0.6, 0.7, 0.8]):
    e = [sum(comb(m, j) * q ** j * (1 - q) ** (m - j) for j in range(0, (m - 1) // 2 + 1)) for m in ms]
    axs[1].semilogy(ms, e, "o-", ms=3, color=C[i], label="each right with probability %g" % q); NUM["panel_%g_m5_m15" % q] = [e[2], e[7]]
axs[1].set_xlabel("verifiers on the panel $m$"); axs[1].set_ylabel("error of the majority"); axs[1].legend(fontsize=7.5); axs[1].set_title("Independent verifiers compound")
f.tight_layout(); save(f, "chver_rlhv2")
NUM["hv_steps_to_90"] = [first(h1), first(h2), first(h3)]; NUM["hv_final"] = [h1[-200:].mean(), h2[-200:].mean(), h3[-200:].mean()]

with open(os.path.join(OUT, "part14_numbers.txt"), "w") as fh:
    for k_, v in NUM.items(): fh.write(k_ + " " + " ".join(f"{float(x):.4g}" for x in np.ravel(v)) + "\n")

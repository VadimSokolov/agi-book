from common import *
from scipy import stats
from scipy.integrate import solve_ivp

# ================ Chapter 27 finance
p = 25; T = 1000
Fct = RNG.normal(0.0004, 0.01, (T, 3)); B = RNG.normal(1, 0.4, (p, 3)) * [1, 0.5, 0.3]
R = Fct @ B.T + RNG.standard_t(5, (T, p)) * 0.008 + 0.0002 * np.arange(p) / p
mu = R.mean(0); S = np.cov(R.T)
def frontier(mu, S, targets):
    Si = np.linalg.inv(S); o = np.ones(len(mu)); A = o @ Si @ o; Bq = o @ Si @ mu; Cq = mu @ Si @ mu; D = A * Cq - Bq ** 2
    return np.sqrt((A * targets ** 2 - 2 * Bq * targets + Cq) / D)
tg = np.linspace(mu.min(), mu.max() * 1.5, 100)
shr = 0.5; S_sh = (1 - shr) * S + shr * np.diag(np.diag(S)).mean() * np.eye(p); mu_sh = 0.5 * mu + 0.5 * mu.mean()
f, ax = fig()
ax.plot(frontier(mu, S, tg) * np.sqrt(252), tg * 252, label="sample estimates")
ax.plot(frontier(mu_sh, S_sh, tg) * np.sqrt(252), tg * 252, label="Bayesian shrinkage estimates")
ax.plot(np.sqrt(np.diag(S) * 252), mu * 252, "o", color=INK2, ms=3, label="individual assets")
ax.set_xlabel("annualized volatility"); ax.set_ylabel("annualized mean return"); ax.legend(); ax.set_title("Efficient frontiers: estimation risk matters")
save(f, "ch27_frontier")

f, ax = fig()
pw, b = 0.55, 1.0; fk = pw - (1 - pw) / b
for k, (fr, lab) in enumerate([(fk / 2, "half Kelly"), (fk, "Kelly"), (2 * fk, "double Kelly"), (3 * fk, "triple Kelly")]):
    paths = []
    for s in range(30):
        r = np.random.default_rng(s); x = r.random(1000) < pw
        paths.append(np.cumsum(np.log1p(np.where(x, fr * b, -fr))))
    P = np.array(paths); ax.plot(np.median(P, 0), color=C[k], label=lab); ax.fill_between(range(1000), np.percentile(P, 10, 0), np.percentile(P, 90, 0), color=C[k], alpha=0.08)
ax.set_xlabel("bet number"); ax.set_ylabel("log wealth"); ax.legend(); ax.set_title("Kelly betting: median and 10 to 90 percent bands")
save(f, "ch27_kelly_paths")

# deep factor nonlinear: characteristic sorted returns
n = 3000; c1 = RNG.uniform(-1, 1, n); c2 = RNG.uniform(-1, 1, n)
ret = 0.02 * np.tanh(3 * c1) * (c2 > 0) + 0.01 * c2 ** 2 + 0.03 * RNG.normal(size=n)
from part1_mlp import mlp_train
Xc = np.c_[c1, c2]; tr = np.arange(n) < 2000
pr, _ = mlp_train(Xc[tr], ret[tr] * 50, [16, 16], epochs=2500, lr=0.003, seed=3)
lin = np.linalg.lstsq(np.c_[np.ones(tr.sum()), Xc[tr]], ret[tr], rcond=None)[0]
pd_ = pr(Xc[~tr]) / 50; pl = np.c_[np.ones((~tr).sum()), Xc[~tr]] @ lin
def decile_spread(pred, y):
    q = np.quantile(pred, np.linspace(0, 1, 11)); idx = np.clip(np.searchsorted(q, pred, side="right") - 1, 0, 9)
    return np.array([y[idx == k].mean() for k in range(10)])
f, ax = fig()
ax.bar(np.arange(10) - 0.2, decile_spread(pd_, ret[~tr]) * 100, width=0.4, label="deep learning forecast")
ax.bar(np.arange(10) + 0.2, decile_spread(pl, ret[~tr]) * 100, width=0.4, label="linear factor forecast")
ax.set_xlabel("forecast decile"); ax.set_ylabel("realized mean return (percent)"); ax.legend(); ax.set_title("Out of sample decile portfolios")
save(f, "ch27_deciles")

# ================ Chapter 28 AI for science
def lorenz(t, s, sg=10, r=28, bb=8 / 3): x, y, z = s; return [sg * (y - x), x * (r - z) - y, x * y - bb * z]
sol = solve_ivp(lorenz, [0, 30], [1, 1, 1], t_eval=np.linspace(0, 30, 6000), rtol=1e-9)
Xs = sol.y.T; dt = sol.t[1] - sol.t[0]; dX = np.gradient(Xs, dt, axis=0)
x, y, z = Xs.T
lib = np.c_[np.ones_like(x), x, y, z, x * x, x * y, x * z, y * y, y * z, z * z]
names = ["1", "x", "y", "z", "xx", "xy", "xz", "yy", "yz", "zz"]
Xi = np.linalg.lstsq(lib, dX, rcond=None)[0]
for it in range(10):
    small = np.abs(Xi) < 0.1; Xi[small] = 0
    for k in range(3):
        big = ~small[:, k]; Xi[big, k] = np.linalg.lstsq(lib[:, big], dX[:, k], rcond=None)[0]
np.savetxt(os.path.join(OUT, "ch28_sindy.txt"), Xi, fmt="%.3f")
f = plt.figure(figsize=(5.0, 4.0)); ax = f.add_subplot(projection="3d")
ax.plot(x, y, z, lw=0.4, color=C[0]); ax.set_title("The Lorenz attractor"); ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
save(f, "ch28_lorenz")
sol2 = solve_ivp(lambda t, s: (np.array([1, *s, s[0] ** 2, s[0] * s[1], s[0] * s[2], s[1] ** 2, s[1] * s[2], s[2] ** 2]) @ Xi), [0, 25], [1, 1, 1], t_eval=np.linspace(0, 25, 4000), rtol=1e-9)
sol1 = solve_ivp(lorenz, [0, 25], [1, 1, 1], t_eval=np.linspace(0, 25, 4000), rtol=1e-9)
f, ax = fig()
ax.plot(sol1.t, sol1.y[0], color=INK, lw=1.1, label="true x(t)"); ax.plot(sol2.t, sol2.y[0], color=C[1], ls="dashed", label="discovered model")
ax.set_xlabel("time"); ax.legend(); ax.set_title("A sparse library regression rediscovers the law")
save(f, "ch28_sindy")
f, ax = fig(5.4, 3.0)
im = ax.imshow(np.abs(Xi.T), cmap="viridis", aspect="auto"); ax.grid(False)
ax.set_xticks(range(10)); ax.set_xticklabels(names); ax.set_yticks(range(3)); ax.set_yticklabels(["dx/dt", "dy/dt", "dz/dt"])
for i in range(3):
    for j in range(10):
        if Xi[j, i] != 0: ax.text(j, i, f"{Xi[j, i]:.2f}", ha="center", va="center", fontsize=7, color="white")
plt.colorbar(im, ax=ax); ax.set_title("Recovered coefficients")
save(f, "ch28_coefs")

g = 9.81; L = 1.0; th0 = np.linspace(0.05, 3.0, 40)
from scipy.special import ellipk
Tp = 4 * np.sqrt(L / g) * ellipk(np.sin(th0 / 2) ** 2)
f, ax = fig()
ax.plot(th0, Tp, color=C[0], label="exact period (elliptic integral)"); ax.axhline(2 * np.pi * np.sqrt(L / g), color=C[1], ls="dashed", label=r"small angle law $2\pi\sqrt{L/g}$")
obs = Tp + 0.02 * RNG.normal(size=40); ax.plot(th0, obs, "o", color=INK2, ms=3, label="noisy measurements")
ax.set_xlabel("release angle (radians)"); ax.set_ylabel("period (s)"); ax.legend(); ax.set_title("Validating a physical law against data")
save(f, "ch28_pendulum")

# ================ Chapter 29 AI assisted research
f, ax = fig()
t = np.arange(0, 40)
for k, (eta, lab) in enumerate([(0.05, "no memory of past work"), (0.12, "digital twin with feedback"), (0.25, "recursive self improvement")]):
    q = [0.2]
    for s in range(39): q.append(q[-1] + eta * q[-1] * (1 - q[-1]))
    ax.plot(t, q, color=C[k], label=lab)
ax.set_xlabel("paper number"); ax.set_ylabel("quality index"); ax.legend(); ax.set_title("Logistic model of recursive learning")
save(f, "ch29_recursive")

f, ax = fig()
for k, K in enumerate([10, 20, 40]):
    elo = [0.0]; truth = 0.0
    for gme in range(400):
        truth += 3 * np.exp(-gme / 150)
        opp = elo[-1]; ps = 1 / (1 + 10 ** (-(truth - opp) / 400)); s = RNG.random() < ps
        elo.append(elo[-1] + K * (s - 1 / (1 + 10 ** (-(elo[-1] - opp) / 400))) + 0.0)
    ax.plot(elo, color=C[k], label=f"K = {K}")
ax.set_xlabel("self play generation"); ax.set_ylabel("rating relative to start"); ax.legend(); ax.set_title("Elo tracking of a self improving agent")
save(f, "ch29_elo_track")

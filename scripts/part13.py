# Figures added in the second AGI revision: posterior sampling for reinforcement
# learning, temporal differences against Monte Carlo, maximization bias, long
# horizons, reward hacking, the Dalal and Mallows stopping rule, multi fidelity
# surrogates and rare event estimation.
import numpy as np
from math import erf, sqrt
from common import *
NUM = {}
Phi = lambda z: 0.5 * (1 + erf(z / sqrt(2)))

# 1. Bayes plus Bellman made computable: posterior sampling on RiverSwim
S, A, H, EP = 6, 2, 20, 400
P = np.zeros((S, A, S)); Rw = np.zeros((S, A))
for s in range(S):
    P[s, 0, max(s - 1, 0)] = 1.0                                   # left always works
    if s == 0: P[s, 1, 0], P[s, 1, 1] = 0.4, 0.6
    elif s == S - 1: P[s, 1, s - 1], P[s, 1, s] = 0.4, 0.6
    else: P[s, 1, s - 1], P[s, 1, s], P[s, 1, s + 1] = 0.05, 0.6, 0.35
Rw[0, 0] = 0.005; Rw[S - 1, 1] = 1.0
def plan(Pm):
    V = np.zeros(S); pol = np.zeros((H, S), dtype=int)
    for h in range(H - 1, -1, -1):
        Q = Rw + Pm @ V; pol[h] = Q.argmax(1); V = Q.max(1)
    return pol, V
pol_star, Vstar = plan(P)
def episode(choose, record):
    s = 0; G = 0.0
    for h in range(H):
        a = choose(h, s); s2 = RNG.choice(S, p=P[s, a]); G += Rw[s, a]; record(h, s, a, Rw[s, a], s2); s = s2
    return G
def run_psrl():
    cnt = np.ones((S, A, S)) * 0.5; out = []
    for e in range(EP):
        Pm = np.array([[RNG.dirichlet(cnt[s, a]) for a in range(A)] for s in range(S)])
        pol, _ = plan(Pm)
        def rec(h, s, a, r, s2): cnt[s, a, s2] += 1
        out.append(episode(lambda h, s: pol[h, s], rec))
    return np.array(out)
def run_q(eps):
    Q = np.zeros((H, S, A)); n = np.zeros((H, S, A)); out = []
    for e in range(EP):
        def rec(h, s, a, r, s2):
            n[h, s, a] += 1; tgt = r + (Q[h + 1, s2].max() if h + 1 < H else 0.0)
            Q[h, s, a] += (tgt - Q[h, s, a]) / n[h, s, a] ** 0.6
        out.append(episode(lambda h, s: RNG.integers(A) if RNG.random() < eps else int(np.argmax(Q[h, s] + 1e-9 * RNG.random(A))), rec))
    return np.array(out)
runs = 40
ps = np.mean([run_psrl() for _ in range(runs)], 0); q1 = np.mean([run_q(0.1) for _ in range(runs)], 0); q3 = np.mean([run_q(0.3) for _ in range(runs)], 0)
f, ax = fig()
for v, lab in [(ps, "posterior sampling (Bayes plus Bellman)"), (q1, r"Q learning, $\epsilon=0.1$"), (q3, r"Q learning, $\epsilon=0.3$")]:
    ax.plot(np.cumsum(Vstar[0] - v), label=lab)
ax.set_xlabel("episode"); ax.set_ylabel("cumulative regret"); ax.legend(loc="upper left"); ax.set_title("RiverSwim: exploring where the posterior is uncertain")
save(f, "chagi_psrl")
NUM["psrl_vstar"] = Vstar[0]; NUM["psrl_regret_ps_q1_q3"] = [np.sum(Vstar[0] - ps), np.sum(Vstar[0] - q1), np.sum(Vstar[0] - q3)]
NUM["psrl_last50_ps_q1_q3"] = [ps[-50:].mean(), q1[-50:].mean(), q3[-50:].mean()]

# 2. Temporal differences against Monte Carlo on the five state random walk
true = np.arange(1, 6) / 6.0
def walk(method, alpha, episodes=100, runs=100):
    err = np.zeros(episodes)
    for r in range(runs):
        V = np.full(7, 0.5); V[0] = V[6] = 0.0
        for e in range(episodes):
            s = 3; traj = [s]
            while 0 < s < 6:
                s2 = s + (1 if RNG.random() < 0.5 else -1)
                if method == "td": V[s] += alpha * ((1.0 if s2 == 6 else 0.0) + V[s2] - V[s])
                s = s2; traj.append(s)
            if method == "mc":
                G = 1.0 if s == 6 else 0.0
                for x in traj[:-1]: V[x] += alpha * (G - V[x])
            err[e] += np.sqrt(np.mean((V[1:6] - true) ** 2)) / runs
    return err
f, ax = fig()
for i, a in enumerate([0.05, 0.1, 0.15]):
    e = walk("td", a); ax.plot(e, color=C[0], alpha=0.45 + 0.25 * i, label=r"TD, $\alpha=%g$" % a); NUM["td_%g" % a] = e[-1]
for i, a in enumerate([0.01, 0.02, 0.04]):
    e = walk("mc", a); ax.plot(e, color=C[1], alpha=0.45 + 0.25 * i, ls="dashed", label=r"Monte Carlo, $\alpha=%g$" % a); NUM["mc_%g" % a] = e[-1]
ax.set_xlabel("episodes"); ax.set_ylabel("root mean squared error of $V$"); ax.legend(ncol=2, fontsize=7.5); ax.set_title("Bootstrapping lowers variance")
save(f, "chrl_td")

# 3. Maximization bias: Q learning against double Q learning
def maxbias(double, episodes=300, runs=2000, alpha=0.1, eps=0.1, nb=10):
    left = np.zeros(episodes)
    for r in range(runs):
        QA = [np.zeros(2), np.zeros(nb)]; QB = [np.zeros(2), np.zeros(nb)]
        for e in range(episodes):
            qa = QA[0] + QB[0] if double else QA[0]
            a = RNG.integers(2) if RNG.random() < eps else int(np.argmax(qa + 1e-9 * RNG.random(2)))
            left[e] += (a == 1) / runs
            if a == 0: 
                upd = QA if (not double or RNG.random() < 0.5) else QB
                upd[0][0] += alpha * (0.0 - upd[0][0])
            else:
                first, second = (QA, QB) if (not double or RNG.random() < 0.5) else (QB, QA)
                if double: tgt = second[1][int(np.argmax(first[1] + 1e-9 * RNG.random(nb)))]
                else: tgt = first[1].max()
                first[0][1] += alpha * (tgt - first[0][1])
                b = RNG.integers(nb) if RNG.random() < eps else int(np.argmax((QA[1] + QB[1] if double else QA[1]) + 1e-9 * RNG.random(nb)))
                upd = QA if (not double or RNG.random() < 0.5) else QB
                upd[1][b] += alpha * (RNG.normal(-0.1, 1.0) - upd[1][b])
    return left
mq = maxbias(False); md = maxbias(True)
f, ax = fig()
ax.plot(100 * mq, label="Q learning"); ax.plot(100 * md, label="double Q learning"); ax.axhline(5, color=INK2, ls=":", label="optimal, 5 percent")
ax.set_xlabel("episode"); ax.set_ylabel("percent choosing the bad action"); ax.set_ylim(0, 100); ax.legend(); ax.set_title("The maximum of noisy estimates is biased upward")
save(f, "chrl_doubleq")
NUM["maxbias_peak_q_d"] = [100 * mq.max(), 100 * md.max()]; NUM["maxbias_end_q_d"] = [100 * mq[-20:].mean(), 100 * md[-20:].mean()]

# 4. Long horizons: success probability and expected work with and without checks
f, axs = plt.subplots(1, 2, figsize=(6.6, 2.9))
n = np.arange(1, 501)
for i, p in enumerate([0.99, 0.95]):
    axs[0].plot(n, p ** n, color=C[i], label="$p=%g$, no checks" % p)
    axs[0].plot(n, (1 - (1 - p) ** 2) ** n, color=C[i], ls="dashed", label="$p=%g$, one retry" % p)
axs[0].set_xscale("log"); axs[0].set_xlabel("steps in the task $n$"); axs[0].set_ylabel("probability of success"); axs[0].legend(fontsize=7); axs[0].set_title("Success of an $n$ step task")
p = 0.95
axs[1].semilogy(n, n * p ** (-n.astype(float)), label="check only at the end"); axs[1].semilogy(n, n / p, label="check every step")
for m in [10]: axs[1].semilogy(n, n * p ** (-float(m)), color=C[2], label="check every 10 steps")
axs[1].set_ylim(1, 1e9); axs[1].set_xlabel("steps in the task $n$"); axs[1].set_ylabel("expected steps of work"); axs[1].legend(fontsize=7); axs[1].set_title("Expected work to finish, $p=0.95$")
f.tight_layout(); save(f, "chver_horizon")
NUM["horizon_p99_100_retry"] = [0.99 ** 100, (1 - 0.01 ** 2) ** 100]; NUM["horizon_work_100"] = [100 * 0.95 ** -100.0, 100 / 0.95, 100 * 0.95 ** -10.0]

# 5. Reward hacking: the training verifier against a held out one
def hack(q, steps=6000, lr=0.05, runs=100):
    tr = np.zeros(steps); ok = np.zeros(steps)
    K = 30; passes = np.zeros(K); passes[0] = 1.0; passes[1:7] = 1.0          # answer 0 correct, six exploits pass the training verifier
    for r in range(runs):
        th = np.zeros(K); th[0] = -1.0; b = 0.0                               # the correct answer starts out less likely
        for t in range(steps):
            p = np.exp(th - th.max()); p /= p.sum(); a = RNG.choice(K, p=p); tr[t] += p @ passes / runs; ok[t] += p[0] / runs
            x = passes[a]
            if RNG.random() < q: x = 3.0 if a == 0 else -3.0                    # held out, exact check on a fraction q of episodes
            g = -p; g[a] += 1.0; th += lr * (x - b) * g; b += 0.01 * (x - b)
    return tr, ok
t0, o0 = hack(0.0); t1, o1 = hack(0.1); t3, o3 = hack(0.3)
f, axs = plt.subplots(1, 2, figsize=(6.6, 2.8), sharey=True)
for ax, t_, o_, ttl in [(axs[0], t0, o0, "Trained on the fallible verifier"), (axs[1], t3, o3, "Three episodes in ten checked exactly")]:
    ax.plot(t_, label="passes the training verifier"); ax.plot(o_, label="actually correct"); ax.set_xlabel("training step"); ax.set_title(ttl); ax.set_ylim(0, 1.02)
axs[1].plot(o1, color=C[1], ls="dashed", label="actually correct, one in ten checked")
axs[0].set_ylabel("probability"); axs[0].legend(loc="center right", fontsize=7.5); axs[1].legend(loc="center right", fontsize=7.5)
f.tight_layout(); save(f, "chver_hack")
NUM["hack_final_train_ok"] = [t0[-200:].mean(), o0[-200:].mean()]; NUM["hack_q10_train_ok"] = [t1[-200:].mean(), o1[-200:].mean()]; NUM["hack_q30_train_ok"] = [t3[-200:].mean(), o3[-200:].mean()]; NUM["hack_init_ok"] = o0[0]

# 6. When to stop testing: Dalal and Mallows
lam, mu = 60.0, 0.05; cfield, ctest = 20.0, 1.0
rb = np.random.default_rng(3); N = rb.poisson(lam); times = np.sort(rb.exponential(1 / mu, N)); tt = np.linspace(0, 150, 600)
f, axs = plt.subplots(1, 2, figsize=(6.6, 2.8))
axs[0].step(np.r_[0, times[times <= 150], 150], np.r_[np.arange(np.sum(times <= 150) + 1), np.sum(times <= 150)], where="post", label="faults found"); axs[0].plot(tt, lam * (1 - np.exp(-mu * tt)), color=INK2, ls="dashed", label="expected")
axs[0].set_xlim(0, 150); axs[0].set_xlabel("testing time $t$"); axs[0].set_ylabel("faults found"); axs[0].legend(loc="lower right"); axs[0].set_title("One simulated test campaign")
cost = ctest * tt + cfield * lam * np.exp(-mu * tt); tstar = np.log(cfield * lam * mu / ctest) / mu
axs[1].plot(tt, cost); axs[1].axvline(tstar, color=INK2, ls=":"); axs[1].set_xlabel("stopping time $t$"); axs[1].set_ylabel("expected total cost"); axs[1].set_title("Cost of testing plus cost of escaped faults")
f.tight_layout(); save(f, "chver_bugs")
NUM["bugs_tstar_remaining_cost"] = [tstar, lam * np.exp(-mu * tstar), ctest * tstar + cfield * lam * np.exp(-mu * tstar)]; NUM["bugs_N_found_by_tstar"] = [N, np.sum(times <= tstar)]
NUM["bugs_p_clean_at_tstar_and_150"] = [np.exp(-lam * np.exp(-mu * tstar)), np.exp(-lam * np.exp(-mu * 150))]

# 7. Multi fidelity surrogate on the Forrester test function
fH = lambda x: (6 * x - 2) ** 2 * np.sin(12 * x - 4); fL = lambda x: 0.5 * fH(x) + 10 * (x - 0.5) - 5
def gp(xt, yt, xs, ell, s2):
    k = lambda a, b: s2 * np.exp(-0.5 * (a[:, None] - b[None, :]) ** 2 / ell ** 2)
    K = k(xt, xt) + 1e-8 * s2 * np.eye(len(xt)); Ks = k(xs, xt); m0 = yt.mean()
    mean = m0 + Ks @ np.linalg.solve(K, yt - m0); var = s2 - np.sum(Ks * np.linalg.solve(K, Ks.T).T, 1)
    return mean, np.sqrt(np.maximum(var, 0))
xs = np.linspace(0, 1, 400); xH = np.array([0.0, 0.4, 0.6, 1.0]); xL = np.linspace(0, 1, 11)
mH, sH = gp(xH, fH(xH), xs, 0.2, 40.0)
mL_s, _ = gp(xL, fL(xL), xs, 0.12, 40.0); mL_H, _ = gp(xL, fL(xL), xH, 0.12, 40.0)
best = None
for rho in np.linspace(0.5, 3.0, 251):                                        # rho by least squares on a smooth discrepancy
    d = fH(xH) - rho * mL_H; res = np.sum((d - np.polyval(np.polyfit(xH, d, 1), xH)) ** 2)
    if best is None or res < best[0]: best = (res, rho)
rho = best[1]; d = fH(xH) - rho * mL_H; lin = np.polyfit(xH, d, 1)
dm, ds = gp(xH, d - np.polyval(lin, xH), xs, 0.3, 1.0); mMF = rho * mL_s + np.polyval(lin, xs) + dm
f, ax = fig(5.6, 3.3)
ax.plot(xs, fH(xs), color=INK, label="expensive model"); ax.plot(xs, fL(xs), color=INK2, ls=":", label="cheap model")
ax.plot(xs, mH, color=C[1], ls="dashed", label="surrogate, 4 expensive runs"); ax.plot(xs, mMF, color=C[0], label="surrogate, 4 expensive and 11 cheap")
ax.plot(xH, fH(xH), "o", color=INK, ms=5); ax.plot(xL, fL(xL), "s", color=INK2, ms=3)
ax.set_xlabel("design variable $x$"); ax.set_ylabel("performance"); ax.legend(fontsize=7.5); ax.set_title("Cheap runs give the shape, expensive runs the correction")
save(f, "chage_mf")
NUM["mf_rho_rmse_H_MF"] = [rho, np.sqrt(np.mean((mH - fH(xs)) ** 2)), np.sqrt(np.mean((mMF - fH(xs)) ** 2))]
NUM["mf_argmin_true_H_MF"] = [xs[np.argmin(fH(xs))], xs[np.argmin(mH)], xs[np.argmin(mMF)]]

# 8. Rare events: importance sampling, and a surrogate that is wrong in the tail
beta = 3.5; pf = 1 - Phi(beta); sizes = np.array([100, 300, 1000, 3000, 10000, 30000, 100000]); reps = 300
mc_err = []; is_err = []
for m in sizes:
    a = np.array([np.mean(RNG.normal(size=m) > beta) for _ in range(reps)])
    z = RNG.normal(beta, 1.0, size=(reps, m)); b = np.mean((z > beta) * np.exp(-beta * z + beta ** 2 / 2), 1)
    mc_err.append(np.sqrt(np.mean((a - pf) ** 2)) / pf); is_err.append(np.sqrt(np.mean((b - pf) ** 2)) / pf)
g_true = lambda x: 3.0 - x - 0.3 * np.maximum(x - 2.0, 0.0) ** 2
xt = RNG.normal(size=200); coef = np.polyfit(xt, g_true(xt), 1); xg = np.linspace(-3, 4, 400)
xfail_true = (0.2 + np.sqrt(0.04 + 4 * 0.3 * 1.8)) / 0.6; xfail_sur = -coef[1] / coef[0]
f, axs = plt.subplots(1, 2, figsize=(6.6, 2.8))
axs[0].loglog(sizes, mc_err, "o-", label="plain Monte Carlo"); axs[0].loglog(sizes, is_err, "s-", label="importance sampling"); axs[0].set_xlabel("number of model runs"); axs[0].set_ylabel("relative error of $\\hat p_f$"); axs[0].legend(); axs[0].set_title("Estimating $p_f=2.3\\times10^{-4}$")
axs[1].plot(xg, g_true(xg), color=INK, label="true limit state"); axs[1].plot(xg, np.polyval(coef, xg), color=C[1], ls="dashed", label="surrogate"); axs[1].plot(xt, g_true(xt), ".", color=C[0], ms=3, alpha=0.6, label="training runs")
axs[1].axhline(0, color=INK2, lw=0.7); axs[1].set_ylim(-2, 6.5); axs[1].set_xlabel(r"load $\xi$"); axs[1].set_ylabel(r"margin $g(\xi)$"); axs[1].legend(fontsize=7.5); axs[1].set_title("A surrogate fitted where the data are")
f.tight_layout(); save(f, "chage_rare")
NUM["rare_pf"] = pf; NUM["rare_relerr_10000_mc_is"] = [mc_err[4], is_err[4]]; NUM["rare_relerr_1000_is"] = is_err[2]
NUM["rare_surr_xfail_true_sur"] = [xfail_true, xfail_sur]; NUM["rare_surr_pf_true_sur"] = [1 - Phi(xfail_true), 1 - Phi(xfail_sur)]; NUM["rare_train_beyond2"] = np.sum(xt > 2)

with open(os.path.join(OUT, "part13_numbers.txt"), "w") as fh:
    for k_, v in NUM.items(): fh.write(k_ + " " + " ".join(f"{float(x):.4g}" for x in np.ravel(v)) + "\n")

# Figures for the AGI chapters: universal agents, Bellman operators, temporal
# difference control, policy gradients, human feedback and verification.
import numpy as np
from common import *
NUM = {}

# 1. Generality: specialists against a Bayes mixture agent over a family of bandits
envs = np.array([[0.8, 0.2, 0.2], [0.2, 0.8, 0.2], [0.2, 0.2, 0.8], [0.6, 0.5, 0.1], [0.1, 0.6, 0.5], [0.5, 0.1, 0.6]])
K, T, R = len(envs), 200, 400
def run_mix(k):
    tot = 0.0
    for r in range(R):
        logw = np.zeros(K)
        for t in range(T):
            w = np.exp(logw - logw.max()); w /= w.sum()
            j = RNG.choice(K, p=w); a = int(np.argmax(envs[j]))      # posterior sampling over environments
            x = RNG.random() < envs[k, a]; tot += x
            logw += np.log(envs[:, a] if x else 1 - envs[:, a])
    return tot / (R * T)
mix = np.array([run_mix(k) for k in range(K)])
spec = np.array([[envs[k, int(np.argmax(envs[j]))] for k in range(K)] for j in range(K)])   # specialist j in environment k
best = envs.max(1)
f, ax = fig(5.6, 3.2)
xx = np.arange(K)
ax.bar(xx - 0.27, spec[0], 0.26, label="specialist for environment 1", color=C[1])
ax.bar(xx, spec.mean(0), 0.26, label="average specialist", color=C[3])
ax.bar(xx + 0.27, mix, 0.26, label="Bayes mixture agent", color=C[0])
ax.plot(xx, best, "k_", ms=22, mew=1.6, label="best possible")
ax.set_xticks(xx); ax.set_xticklabels([str(k + 1) for k in range(K)]); ax.set_xlabel("environment"); ax.set_ylabel("average reward per step"); ax.set_ylim(0, 1.0)
ax.legend(ncol=2, fontsize=7.5, loc="upper center"); ax.set_title("Generality is averaging over environments")
save(f, "chagi_mixture")
NUM["mix"] = mix; NUM["best"] = best; NUM["spec1"] = spec[0]; NUM["mix_avg_best_spec1avg_specavg"] = [mix.mean(), best.mean(), spec[0].mean(), spec.mean()]

# 2. The Bellman operator is a contraction: value iteration on a random MDP
S, A = 30, 4
P = RNG.dirichlet(np.ones(S) * 0.3, size=(S, A)); Rw = RNG.random((S, A))
f, ax = fig()
for i, g in enumerate([0.5, 0.8, 0.95]):
    V = np.zeros(S)
    for _ in range(5000): V = (Rw + g * P @ V).max(1)
    Vs = V.copy(); V = np.zeros(S); err = []
    for k in range(60):
        err.append(np.abs(V - Vs).max()); V = (Rw + g * P @ V).max(1)
    ax.semilogy(err, color=C[i], label=r"$\gamma=%g$" % g); ax.semilogy(err[0] * g ** np.arange(60), color=C[i], ls=":")
    NUM["contr_%g" % g] = [err[10] / err[0], g ** 10]
ax.set_ylim(1e-12, 30); ax.set_xlabel("sweeps of value iteration $k$"); ax.set_ylabel(r"$\|V_k-V^\star\|_\infty$"); ax.legend(); ax.set_title(r"Error (solid) and the bound $\gamma^k\|V_0-V^\star\|_\infty$ (dotted)")
save(f, "chrl_contraction")

# 3. Cliff walking: SARSA against Q learning
H, W = 4, 12
def step(s, a):
    r, c = s; dr, dc = [(-1, 0), (0, 1), (1, 0), (0, -1)][a]
    r = min(max(r + dr, 0), H - 1); c = min(max(c + dc, 0), W - 1)
    if r == H - 1 and 0 < c < W - 1: return (H - 1, 0), -100.0, False
    return (r, c), -1.0, (r == H - 1 and c == W - 1)
def control(method, eps=0.1, alpha=0.5, episodes=500):
    Q = np.zeros((H, W, 4)); ret = []
    def pol(s): return RNG.integers(4) if RNG.random() < eps else int(np.argmax(Q[s[0], s[1]]))
    for e in range(episodes):
        s = (H - 1, 0); a = pol(s); G = 0.0
        for t in range(2000):
            s2, r, done = step(s, a); a2 = pol(s2); G += r
            target = r + (0.0 if done else (Q[s2[0], s2[1], a2] if method == "sarsa" else Q[s2[0], s2[1]].max()))
            Q[s[0], s[1], a] += alpha * (target - Q[s[0], s[1], a]); s, a = s2, a2
            if done: break
        ret.append(G)
    return np.array(ret), Q
def greedy_path(Q):
    s = (H - 1, 0); path = [s]
    for _ in range(60):
        s, r, d = step(s, int(np.argmax(Q[s[0], s[1]]))); path.append(s)
        if d: break
    return path
runs = 60; rs = np.zeros(500); rq = np.zeros(500)
for i in range(runs):
    a_, Qs = control("sarsa"); b_, Qq = control("q"); rs += a_ / runs; rq += b_ / runs
sm = lambda v: np.convolve(v, np.ones(20) / 20, mode="valid")
f, axs = plt.subplots(1, 2, figsize=(6.6, 2.8), gridspec_kw={"width_ratios": [1.15, 1]})
axs[0].plot(sm(rs), label="SARSA"); axs[0].plot(sm(rq), label="Q learning"); axs[0].set_ylim(-110, 0); axs[0].set_xlabel("episode"); axs[0].set_ylabel("return while learning"); axs[0].legend(); axs[0].set_title("Online return")
ax = axs[1]; ax.set_xlim(-0.5, W - 0.5); ax.set_ylim(H - 0.5, -0.5); ax.grid(False)
ax.add_patch(plt.Rectangle((0.5, H - 1.5), W - 2, 1, color=GRID)); ax.text(W / 2 - 0.5, H - 1, "cliff", ha="center", va="center", fontsize=8, color=INK2)
for Qm, col, lab in [(Qs, C[0], "SARSA"), (Qq, C[1], "Q learning")]:
    p = np.array(greedy_path(Qm)); ax.plot(p[:, 1], p[:, 0] + (0.08 if lab == "SARSA" else -0.08), color=col, marker="o", ms=3, label=lab)
ax.set_xticks([]); ax.set_yticks([]); ax.set_title("Greedy paths after learning"); ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=False)
f.tight_layout(); save(f, "chrl_cliff")
NUM["cliff_last100_sarsa_q"] = [rs[-100:].mean(), rq[-100:].mean()]

# 4. Policy gradient with and without a baseline (softmax policy, ten armed bandit)
def reinforce(baseline, steps=1500, lr=0.1, runs=200):
    out = np.zeros(steps)
    for r in range(runs):
        mu = RNG.normal(4.0, 1.0, 10); th = np.zeros(10); b = 0.0; best = int(np.argmax(mu))
        for t in range(steps):
            p = np.exp(th - th.max()); p /= p.sum(); a = RNG.choice(10, p=p); x = mu[a] + RNG.normal()
            out[t] += (a == best) / runs
            g = -p; g[a] += 1.0; th += lr * (x - (b if baseline else 0.0)) * g; b += (x - b) / (t + 1)
    return out
pg0 = reinforce(False); pg1 = reinforce(True)
f, ax = fig()
ax.plot(pg1, label="with baseline"); ax.plot(pg0, label="without baseline"); ax.set_xlabel("step"); ax.set_ylabel("probability of the best action chosen"); ax.set_ylim(0, 1); ax.legend(); ax.set_title("Policy gradient with and without a baseline")
save(f, "chrl_pg")
NUM["pg_final_base_nobase"] = [pg1[-100:].mean(), pg0[-100:].mean()]

# 5. Verification as Bayes: probability an answer is right after k passed checks
f, ax = fig()
k = np.arange(0, 11); p0 = 0.3
for i, b in enumerate([0.5, 0.2, 0.05]):
    post = p0 / (p0 + (1 - p0) * b ** k); ax.plot(k, post, "o-", color=C[i], label=r"false pass rate $\zeta=%g$" % b); NUM["post_%g" % b] = post[[1, 3, 5]]
ax.set_xlabel("independent checks passed $k$"); ax.set_ylabel("posterior probability the answer is correct"); ax.set_ylim(0.25, 1.02); ax.legend(loc="lower right"); ax.set_title("Each passed check multiplies the odds by $1/\\zeta$")
save(f, "chver_posterior")

# 6. Human feedback against a verifier as the reward (softmax policy over ten answers)
def train(kind, steps=4000, lr=0.05, runs=100):
    out = np.zeros(steps)
    for r in range(runs):
        th = np.zeros(10); b = 0.0
        for t in range(steps):
            p = np.exp(th - th.max()); p /= p.sum(); a = RNG.choice(10, p=p); out[t] += p[0] / runs
            if kind == "verifier": x = float(a == 0)
            elif kind == "human": x = float(RNG.random() < (0.75 if a == 0 else 0.85 if a == 1 else 0.15))   # answer 1 is persuasive but wrong
            else: x = float(RNG.random() < (0.75 if a == 0 else 0.85 if a == 1 else 0.15)) if RNG.random() < 0.9 else float(a == 0) * 4.0 - 2.0 * float(a != 0)
            g = -p; g[a] += 1.0; th += lr * (x - b) * g; b += 0.01 * (x - b)
    return out
hv = train("verifier"); hh = train("human"); hm = train("mixed")
f, ax = fig()
ax.plot(hv, label="verifiable reward"); ax.plot(hm, label="human feedback, one in ten verified", color=C[2]); ax.plot(hh, label="human feedback only", color=C[1])
ax.set_xlabel("training step"); ax.set_ylabel("probability of the correct answer"); ax.set_ylim(0, 1.02); ax.legend(loc="center right"); ax.set_title("What the policy learns depends on who supplies the reward")
save(f, "chver_rlhv")
NUM["rl_final_ver_mixed_human"] = [hv[-200:].mean(), hm[-200:].mean(), hh[-200:].mean()]

# 7. Generate and verify: success of best of k, and the cost optimal k
f, axs = plt.subplots(1, 2, figsize=(6.6, 2.8))
kk = np.arange(1, 65)
for i, p in enumerate([0.02, 0.1, 0.3]):
    axs[0].plot(kk, 1 - (1 - p) ** kk, color=C[i], label="$p=%g$" % p)
axs[0].set_xscale("log", base=2); axs[0].set_xlabel("candidates generated $k$"); axs[0].set_ylabel("probability at least one verifies"); axs[0].legend(); axs[0].set_title("Best of $k$ with a verifier")
p = 0.1; cg, cv, Vv = 1.0, 0.2, 100.0
net = Vv * (1 - (1 - p) ** kk) - (cg + cv) * kk; ks = int(kk[np.argmax(net)])
axs[1].plot(kk, net); axs[1].axvline(ks, color=INK2, ls=":"); axs[1].set_xlabel("candidates generated $k$"); axs[1].set_ylabel("expected net value"); axs[1].set_title("Value 100, cost 1.2 per candidate, $p=0.1$")
f.tight_layout(); save(f, "chver_bestofk")
NUM["bestofk_kstar_net"] = [ks, net.max(), np.log((cg + cv) / (Vv * -np.log(1 - p))) / np.log(1 - p)]

with open(os.path.join(OUT, "part12_numbers.txt"), "w") as fh:
    for k_, v in NUM.items(): fh.write(k_ + " " + " ".join(f"{float(x):.4g}" for x in np.ravel(v)) + "\n")

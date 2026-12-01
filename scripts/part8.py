from common import *
from scipy import stats
import networkx as nx

# ================ Graph neural networks: Florentine families
G = nx.florentine_families_graph(); nodes = sorted(G.nodes()); idx = {n: i for i, n in enumerate(nodes)}
A = nx.to_numpy_array(G, nodelist=nodes); n = len(nodes)
pos = nx.spring_layout(G, seed=3)
bc = nx.betweenness_centrality(G); deg = dict(G.degree())
f, ax = fig(5.4, 4.4)
ax.axis("off"); ax.grid(False)
for u, v in G.edges(): ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]], color=GRID, lw=1.2, zorder=1)
for nd in nodes:
    ax.scatter(*pos[nd], s=120 + 2400 * bc[nd], color=C[0] if nd != "Medici" else C[1], zorder=2, edgecolor="white", lw=1.5)
    dx, dy, ha_ = {"Pazzi": (0, -0.15, "center"), "Acciaiuoli": (-0.05, -0.12, "right"), "Peruzzi": (0, -0.15, "center"), "Castellani": (0.04, 0.09, "left")}.get(nd, (0, 0.09, "center"))
    ax.text(pos[nd][0] + dx, pos[nd][1] + dy, nd, ha=ha_, fontsize=7.5, color=INK)
ax.set_title("Florentine marriage network; size shows betweenness")
save(f, "chgnn_medici")

# message passing: diffusion of a signal from the Medici
Ahat = A + np.eye(n); Dm = np.diag(1 / np.sqrt(Ahat.sum(1))); S = Dm @ Ahat @ Dm
h = np.zeros(n); h[idx["Medici"]] = 1.0; H = [h]
for k in range(6): h = S @ h; H.append(h)
H = np.array(H)
f, ax = fig(5.6, 3.6)
im = ax.imshow(H.T, aspect="auto", cmap="viridis"); ax.grid(False); plt.colorbar(im, ax=ax)
ax.set_yticks(range(n)); ax.set_yticklabels(nodes, fontsize=7); ax.set_xlabel("message passing layer"); ax.set_title("Spreading influence from the Medici by graph convolution")
save(f, "chgnn_diffusion")

# spectral embedding and attention weights
Lp = np.diag(A.sum(1)) - A; ev, evec = np.linalg.eigh(Lp)
f, ax = fig(5.0, 4.2)
ax.scatter(evec[:, 1], evec[:, 2], s=[60 + 30 * deg[nd] for nd in nodes], color=C[2])
for i, nd in enumerate(nodes):
    dx, dy, ha_ = {"Pazzi": (0, -0.06, "center"), "Acciaiuoli": (0.03, -0.06, "left"), "Medici": (-0.01, 0.04, "center"), "Tornabuoni": (-0.03, 0.025, "right"), "Peruzzi": (0, -0.06, "center"), "Castellani": (0.02, 0.025, "left")}.get(nd, (0, 0.025, "center"))
    ax.text(evec[i, 1] + dx, evec[i, 2] + dy, nd, fontsize=7, ha=ha_)
ax.set_xlabel("Fiedler vector"); ax.set_ylabel("third Laplacian eigenvector"); ax.set_title("Spectral positional encoding of the families")
save(f, "chgnn_spectral")

cent = pd_c = np.array([bc[nd] for nd in nodes]); dg = np.array([deg[nd] for nd in nodes])
eig = nx.eigenvector_centrality_numpy(G); pr = nx.pagerank(G)
f, ax = fig()
order = np.argsort(-cent); x_ = np.arange(n)
ax.bar(x_ - 0.27, cent[order], 0.27, label="betweenness"); ax.bar(x_, np.array([eig[nodes[i]] for i in order]), 0.27, label="eigenvector")
ax.bar(x_ + 0.27, np.array([pr[nodes[i]] for i in order]) * 3, 0.27, label="PageRank (times 3)")
ax.set_xticks(x_); ax.set_xticklabels([nodes[i] for i in order], rotation=70, fontsize=7); ax.legend(); ax.set_title("Three centralities of the Florentine families")
save(f, "chgnn_centrality")

# semi supervised node classification on a stochastic block model with graph convolution propagation
r = np.random.default_rng(4); sizes = [40, 40, 40]; P = np.array([[0.2, 0.02, 0.02], [0.02, 0.2, 0.02], [0.02, 0.02, 0.2]])
Gs = nx.stochastic_block_model(sizes, P, seed=4); As = nx.to_numpy_array(Gs); N = As.shape[0]; lab = np.repeat([0, 1, 2], 40)
Xf = r.normal(size=(N, 5)) + np.eye(3)[lab] @ r.normal(size=(3, 5)) * 0.6
Ah = As + np.eye(N); Dd = np.diag(1 / np.sqrt(Ah.sum(1))); Sn = Dd @ Ah @ Dd
accs = []
for K in range(0, 6):
    Z = Xf.copy()
    for _ in range(K): Z = Sn @ Z
    tr = np.zeros(N, bool); tr[np.r_[0:4, 40:44, 80:84]] = True
    Y = np.eye(3)[lab]; W = np.linalg.solve(Z[tr].T @ Z[tr] + 0.1 * np.eye(5), Z[tr].T @ Y[tr])
    accs.append(np.mean((Z[~tr] @ W).argmax(1) == lab[~tr]))
f, ax = fig()
ax.plot(range(6), accs, "o-", color=C[0]); ax.set_xlabel("number of propagation steps"); ax.set_ylabel("test accuracy")
ax.set_title("Node classification with 12 labeled nodes out of 120"); ax.set_ylim(0, 1.05)
save(f, "chgnn_sbm")

# ================ Causal inference
n = 2000; Xc = RNG.normal(size=n); ps = 1 / (1 + np.exp(-1.5 * Xc)); T = (RNG.random(n) < ps).astype(float)
tau = 1.0 + 0.8 * np.tanh(Xc); Y = 0.5 + 1.2 * Xc + tau * T + RNG.normal(size=n)
naive = Y[T == 1].mean() - Y[T == 0].mean(); ate = tau.mean()
Xd = np.c_[np.ones(n), Xc, T]; reg = np.linalg.lstsq(Xd, Y, rcond=None)[0][2]
w = T / ps - (1 - T) / (1 - ps); ipw = np.mean(w * Y)
f, ax = fig()
ax.hist(ps[T == 1], bins=40, alpha=0.5, color=C[0], density=True, label="treated"); ax.hist(ps[T == 0], bins=40, alpha=0.5, color=C[1], density=True, label="control")
ax.set_xlabel("propensity score"); ax.legend(); ax.set_title("Overlap of propensity scores")
save(f, "chcausal_overlap")
f, ax = fig()
ests = {"difference in means": naive, "regression adjustment": reg, "inverse probability weighting": ipw}
bt_ = []
for b in range(300):
    i = RNG.integers(0, n, n); bt_.append(np.mean(w[i] * Y[i]))
ax.barh(list(ests.keys()), list(ests.values()), color=[C[1], C[2], C[0]]); ax.axvline(ate, color=INK, ls=":", label=f"true average effect {ate:.2f}")
ax.legend(); ax.set_xlabel("estimated average treatment effect"); ax.set_title("Confounding biases the naive comparison")
save(f, "chcausal_estimates")
np.savetxt(os.path.join(OUT, "chcausal_numbers.txt"), [naive, reg, ipw, ate])

# Bayesian heterogeneous effect via random features with treatment interaction
W_ = RNG.normal(0, 1.5, 30); b_ = RNG.uniform(0, 2 * np.pi, 30)
Phi = np.c_[np.ones(n), np.cos(np.outer(Xc, W_) + b_)]
Dsg = np.c_[Phi, Phi * T[:, None]]
Prec = Dsg.T @ Dsg + np.eye(Dsg.shape[1]) * 1.0; Vp = np.linalg.inv(Prec); mp = Vp @ Dsg.T @ Y
xg = np.linspace(-2.5, 2.5, 200); Pg = np.c_[np.ones(200), np.cos(np.outer(xg, W_) + b_)]
draws = RNG.multivariate_normal(mp, Vp, 500)
cate = draws[:, Phi.shape[1]:] @ Pg.T
f, ax = fig()
ax.plot(xg, 1 + 0.8 * np.tanh(xg), color=INK, lw=1.2, label="true effect")
ax.plot(xg, cate.mean(0), color=C[0], label="posterior mean"); ax.fill_between(xg, np.percentile(cate, 5, 0), np.percentile(cate, 95, 0), color=C[0], alpha=0.2, label="90% credible band")
ax.set_xlabel("covariate x"); ax.set_ylabel("conditional treatment effect"); ax.legend(); ax.set_title("Bayesian estimation of heterogeneous effects")
save(f, "chcausal_cate")

# ================ Prediction powered inference and conformal
truth_mean = 0.3
def ppi_sim(nl=100, nu=5000, bias=0.15, reps=400):
    cov_c = []; cov_p = []; w_c = []; w_p = []
    for r_ in range(reps):
        Xl = RNG.normal(size=nl); Yl = truth_mean + Xl * 0.5 + RNG.normal(0, 0.5, nl); fl = truth_mean + bias + 0.5 * Xl + RNG.normal(0, 0.2, nl)
        Xu = RNG.normal(size=nu); fu = truth_mean + bias + 0.5 * Xu + RNG.normal(0, 0.2, nu)
        m_c = Yl.mean(); s_c = Yl.std() / np.sqrt(nl)
        rect = (Yl - fl); m_p = fu.mean() + rect.mean(); s_p = np.sqrt(fu.var() / nu + rect.var() / nl)
        cov_c.append(abs(m_c - truth_mean) < 1.96 * s_c); cov_p.append(abs(m_p - truth_mean) < 1.96 * s_p); w_c.append(2 * 1.96 * s_c); w_p.append(2 * 1.96 * s_p)
    return np.mean(cov_c), np.mean(cov_p), np.mean(w_c), np.mean(w_p)
nls = [25, 50, 100, 200, 400]; res = np.array([ppi_sim(k) for k in nls])
f, axs = fig(5.8, 2.8, 1, 2)
axs[0].plot(nls, res[:, 2], "o-", label="labeled data only"); axs[0].plot(nls, res[:, 3], "s-", label="prediction powered"); axs[0].set_xscale("log"); axs[0].set_xlabel("labeled sample size"); axs[0].set_ylabel("interval width"); axs[0].legend(fontsize=7)
axs[1].plot(nls, res[:, 0], "o-"); axs[1].plot(nls, res[:, 1], "s-"); axs[1].axhline(0.95, color=INK2, ls=":"); axs[1].set_ylim(0.85, 1.0); axs[1].set_xscale("log"); axs[1].set_xlabel("labeled sample size"); axs[1].set_ylabel("coverage")
for a in axs: a.set_xticks(nls); a.set_xticklabels([str(k) for k in nls]); a.minorticks_off()
save(f, "chppi_width")
f, ax = fig()
nb = [0, 0.1, 0.2, 0.4, 0.8]; naive_cov = []
for b in nb:
    cov = 0
    for r_ in range(300):
        Xu = RNG.normal(size=5000); fu = truth_mean + b + 0.5 * Xu + RNG.normal(0, 0.2, 5000); m = fu.mean(); s = fu.std() / np.sqrt(5000)
        cov += abs(m - truth_mean) < 1.96 * s
    naive_cov.append(cov / 300)
ax.plot(nb, naive_cov, "o-", color=C[1], label="treating predictions as data"); ax.axhline(0.95, color=INK2, ls=":", label="nominal 95%")
ax.set_xlabel("bias of the prediction model"); ax.set_ylabel("coverage"); ax.legend(); ax.set_title("Imputing labels with a model destroys coverage")
save(f, "chppi_naive")

xs = RNG.uniform(-2, 2, 600); ys = np.sin(2 * xs) + (0.2 + 0.3 * np.abs(xs)) * RNG.normal(size=600)
tr, cal = np.arange(300), np.arange(300, 600)
cf = np.polyfit(xs[tr], ys[tr], 5); resid = np.abs(ys[cal] - np.polyval(cf, xs[cal]))
qhat = np.sort(resid)[int(np.ceil(301 * 0.9)) - 1]  # the 271st smallest of 300 residuals, the split conformal order statistic
xg = np.linspace(-2, 2, 300)
f, ax = fig()
ax.plot(xs, ys, ".", ms=3, color=GRID); ax.plot(xg, np.polyval(cf, xg), color=C[0], label="point prediction")
ax.fill_between(xg, np.polyval(cf, xg) - qhat, np.polyval(cf, xg) + qhat, color=C[0], alpha=0.2, label="split conformal 90% band")
xt = RNG.uniform(-2, 2, 5000); yt = np.sin(2 * xt) + (0.2 + 0.3 * np.abs(xt)) * RNG.normal(size=5000)
covr = np.mean(np.abs(yt - np.polyval(cf, xt)) <= qhat)
ax.legend(); ax.set_title(f"Split conformal prediction, test coverage {covr:.3f}")
save(f, "chppi_conformal")
np.savetxt(os.path.join(OUT, "chppi_numbers.txt"), [covr])

# ================ Interpretability: ICE, PDP, Shapley
n = 1000; X1 = RNG.uniform(-2, 2, n); X2 = RNG.uniform(-2, 2, n); X3 = RNG.normal(size=n)
fmod = lambda a, b, c: np.sin(a) * (b > 0) + 0.5 * a * (b <= 0) + 0.3 * c
xg = np.linspace(-2, 2, 100)
f, ax = fig()
ice = np.array([fmod(xg, X2[i], X3[i]) for i in range(60)])
for i in range(60): ax.plot(xg, ice[i], color=C[0] if X2[i] > 0 else C[1], lw=0.6, alpha=0.6)
ax.plot([], [], color=C[0], label="$x_2 > 0$"); ax.plot([], [], color=C[1], label="$x_2 \\leq 0$")
ax.plot(xg, np.mean([fmod(xg, X2[i], X3[i]) for i in range(n)], 0), color=INK, lw=2, label="partial dependence (average)")
ax.legend(); ax.set_xlabel("feature $x_1$"); ax.set_ylabel("prediction"); ax.set_title("Individual conditional expectation curves split by $x_2$")
save(f, "chice_ice")

def shap_exact(xq, Xbg):
    feats = [0, 1, 2]; import itertools, math
    phi = np.zeros(3)
    def v(S):
        Z = Xbg.copy()
        for j in S: Z[:, j] = xq[j]
        return fmod(Z[:, 0], Z[:, 1], Z[:, 2]).mean()
    for j in feats:
        others = [k for k in feats if k != j]
        for r in range(3):
            for S in itertools.combinations(others, r):
                wgt = math.factorial(len(S)) * math.factorial(3 - len(S) - 1) / math.factorial(3)
                phi[j] += wgt * (v(list(S) + [j]) - v(list(S)))
    return phi
Xbg = np.c_[X1, X2, X3][:300]
SH = np.array([shap_exact(np.array([X1[i], X2[i], X3[i]]), Xbg) for i in range(150)])
f, ax = fig()
for j, nm in enumerate(["$x_1$", "$x_2$", "$x_3$"]):
    ax.scatter(SH[:, j], j + 0.15 * RNG.normal(size=150), s=8, color=C[j], alpha=0.7)
ax.set_yticks([0, 1, 2]); ax.set_yticklabels(["$x_1$", "$x_2$", "$x_3$"]); ax.axvline(0, color=INK2, lw=0.8)
ax.set_xlabel("Shapley value"); ax.set_title("Exact Shapley attributions for 150 predictions")
save(f, "chice_shapley")
f, ax = fig()
ax.bar(["$x_1$", "$x_2$", "$x_3$"], np.abs(SH).mean(0), color=C[:3]); ax.set_ylabel("mean absolute Shapley value"); ax.set_title("Global importance from local attributions")
save(f, "chice_importance")

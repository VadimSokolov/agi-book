from common import *
from scipy import stats
import time

# ================ ICA
T = 2000; t = np.linspace(0, 8, T)
S = np.c_[np.sign(np.sin(3 * t)), np.sin(5 * t + 1) ** 3, stats.laplace.rvs(size=T, random_state=1) * 0.5]
S = (S - S.mean(0)) / S.std(0)
Amix = np.array([[1, 0.6, 0.4], [0.5, 1, 0.7], [0.3, 0.8, 1]]); X = S @ Amix.T
Xc = X - X.mean(0); ev, E = np.linalg.eigh(np.cov(Xc.T)); Wh = E @ np.diag(ev ** -0.5) @ E.T; Z = Xc @ Wh.T
def fastica(Z, k, iters=200, seed=0):
    r = np.random.default_rng(seed); W = np.linalg.qr(r.normal(size=(k, k)))[0]; hist = []
    for it in range(iters):
        G = np.tanh(Z @ W.T); Gp = 1 - G ** 2
        Wn = (G.T @ Z) / len(Z) - np.diag(Gp.mean(0)) @ W
        U, s_, Vt = np.linalg.svd(Wn); Wn = U @ Vt
        hist.append(np.max(np.abs(np.abs(np.diag(Wn @ W.T)) - 1))); W = Wn
        if hist[-1] < 1e-10: break
    return W, hist
Wica, hist = fastica(Z, 3)
Y = Z @ Wica.T
f, axs = fig(5.8, 4.6, 3, 3, sharex=True)
for j in range(3):
    axs[j, 0].plot(t[:600], S[:600, j], color=C[0], lw=0.8); axs[j, 1].plot(t[:600], X[:600, j], color=C[1], lw=0.8)
    k = np.argmax([abs(np.corrcoef(Y[:, i], S[:, j])[0, 1]) for i in range(3)]); sg = np.sign(np.corrcoef(Y[:, k], S[:, j])[0, 1])
    axs[j, 2].plot(t[:600], sg * Y[:600, k], color=C[2], lw=0.8)
for a, ttl in zip(axs[0], ["sources", "observed mixtures", "recovered by ICA"]): a.set_title(ttl)
for a in axs.ravel(): a.set_yticks([])
save(f, "chica_signals")
f, ax = fig(5.4, 2.8)
ax.semilogy(np.maximum(hist, 1e-16), "o-", ms=3, color=C[0]); ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True)); ax.set_xlabel("iteration"); ax.set_ylabel("change in unmixing matrix"); ax.set_title("Fixed point iterations of FastICA")
save(f, "chica_conv")
f, ax = fig()
xg = np.linspace(-5, 5, 400)
ax.plot(xg, stats.norm.pdf(xg), label="Gaussian (not identifiable)")
ax.plot(xg, stats.laplace(scale=1 / np.sqrt(2)).pdf(xg), label="Laplace, unit variance")
ax.plot(xg, stats.logistic(scale=np.sqrt(3) / np.pi).pdf(xg), label="logistic, unit variance")
ax.plot(xg, stats.t(3).pdf(xg * np.sqrt(3)) * np.sqrt(3), label="Student t3, unit variance")
ax.set_yscale("log"); ax.set_ylim(1e-4, 1); ax.legend(); ax.set_title("Super Gaussian source priors are scale mixtures of normals")
save(f, "chica_priors")
f, axs = fig(5.8, 2.9, 1, 2)
axs[0].plot(X[:, 0], X[:, 1], ".", ms=1, color=C[1]); axs[0].set_title("mixtures"); axs[0].set_aspect("equal")
axs[1].plot(Y[:, 0], Y[:, 1], ".", ms=1, color=C[2]); axs[1].set_title("recovered components"); axs[1].set_aspect("equal")
save(f, "chica_scatter")

# ================ Options and volatility
from scipy.stats import norm
def bs_call(S, K, T, r, s):
    d1 = (np.log(S / K) + (r + 0.5 * s ** 2) * T) / (s * np.sqrt(T)); d2 = d1 - s * np.sqrt(T); return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
def implied_vol(price, S, K, T, r):
    lo, hi = 1e-4, 3.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if bs_call(S, K, T, r, mid) > price: hi = mid
        else: lo = mid
    return 0.5 * (lo + hi)
# Heston style stochastic vol Monte Carlo to produce a smile
def sv_prices(Ks, T=0.5, n=40000, rho=-0.7, kappa=2.0, theta=0.04, xi=0.6, v0=0.04, steps=100, seed=0):
    r_ = np.random.default_rng(seed); dt = T / steps; Sx = np.zeros(n); v = np.full(n, v0)
    for k in range(steps):
        z1 = r_.normal(size=n); z2 = rho * z1 + np.sqrt(1 - rho ** 2) * r_.normal(size=n)
        Sx += -0.5 * v * dt + np.sqrt(v * dt) * z1; v = np.abs(v + kappa * (theta - v) * dt + xi * np.sqrt(v * dt) * z2)
    ST = 100 * np.exp(Sx); return np.array([np.mean(np.maximum(ST - K, 0)) for K in Ks])
Ks = np.linspace(75, 130, 23)
f, ax = fig()
for k, (rho, lab) in enumerate([(-0.7, "correlation minus 0.7 (leverage)"), (0.0, "correlation 0"), (0.5, "correlation 0.5")]):
    pr = sv_prices(Ks, rho=rho); iv = np.array([implied_vol(p, 100, K, 0.5, 0.0) for p, K in zip(pr, Ks)]); ok = iv > 0.03
    ax.plot(Ks[ok] / 100, iv[ok], "o-", ms=3, color=C[k], label=lab)
ax.axhline(0.2, color=INK2, ls=":", lw=1, label="Black Scholes, constant volatility")
ax.set_xlabel("moneyness K / S"); ax.set_ylabel("implied volatility"); ax.legend(); ax.set_title("Stochastic volatility produces smiles and skews")
save(f, "chvol_smile")

# network pricer: learn BS price from (moneyness, T, sigma) with random features ridge
r_ = np.random.default_rng(1); n = 6000
m_ = r_.uniform(0.7, 1.3, n); T_ = r_.uniform(0.05, 1.0, n); s_ = r_.uniform(0.1, 0.5, n)
y_ = bs_call(1.0, m_, T_, 0.0, s_)
Xin = np.c_[(m_ - 1) / 0.3, (T_ - 0.5) / 0.5, (s_ - 0.3) / 0.2]
Wf = r_.normal(size=(3, 800)) * 1.2; bf = r_.uniform(-2, 2, 800)
F = np.maximum(Xin @ Wf + bf, 0); coef = np.linalg.solve(F.T @ F + 1e-3 * np.eye(800), F.T @ y_)
mt = np.linspace(0.7, 1.3, 100); Xt = np.c_[(mt - 1) / 0.3, np.zeros(100), np.zeros(100)]
f, axs = fig(5.8, 2.8, 1, 2)
axs[0].plot(mt, bs_call(1.0, mt, 0.5, 0.0, 0.3), color=INK, lw=1.2, label="Black Scholes")
axs[0].plot(mt, np.maximum(Xt @ Wf + bf, 0) @ coef, ls="dashed", color=C[0], label="ReLU network"); axs[0].set_xlabel("strike"); axs[0].set_title("price, T = 0.5, vol = 0.3"); axs[0].legend(fontsize=7)
mtest = r_.uniform(0.7, 1.3, 3000); Ttest = r_.uniform(0.05, 1.0, 3000); stest = r_.uniform(0.1, 0.5, 3000)
pt = np.maximum(np.c_[(mtest - 1) / 0.3, (Ttest - 0.5) / 0.5, (stest - 0.3) / 0.2] @ Wf + bf, 0) @ coef
err = pt - bs_call(1.0, mtest, Ttest, 0.0, stest)
axs[1].hist(err * 1e4, bins=50, color=C[0]); axs[1].set_xlabel("pricing error (basis points of spot)"); axs[1].set_title("test errors")
save(f, "chvol_network")
np.savetxt(os.path.join(OUT, "chvol_numbers.txt"), [np.sqrt(np.mean(err ** 2)) * 1e4])

# realized volatility estimators and GARCH like filtering
r_ = np.random.default_rng(7); days = 500; h = np.zeros(days); h[0] = np.log(0.01 ** 2)
for d in range(1, days): h[d] = -9.2 * 0.02 + 0.98 * h[d - 1] + 0.15 * r_.normal()
sig = np.exp(h / 2); intr = 78
rets = sig[:, None] / np.sqrt(intr) * r_.normal(size=(days, intr))
rv = np.sqrt(np.sum(rets ** 2, 1)); daily = rets.sum(1)
hi = np.max(np.cumsum(rets, 1), 1); lo = np.min(np.cumsum(rets, 1), 1); park = np.sqrt((hi - np.minimum(lo, 0) - 0 + 0) ** 0 * (np.maximum(hi, 0) - np.minimum(lo, 0)) ** 2 / (4 * np.log(2)))
ewma = np.zeros(days); ewma[0] = sig[0] ** 2
for d in range(1, days): ewma[d] = 0.94 * ewma[d - 1] + 0.06 * daily[d - 1] ** 2
f, ax = fig()
ax.plot(sig * np.sqrt(252), color=INK, lw=1.2, label="true volatility")
ax.plot(rv * np.sqrt(252), color=C[0], lw=0.8, label="realized (5 minute returns)")
ax.plot(np.sqrt(ewma * 252), color=C[1], lw=1.0, label="exponential smoothing of daily returns")
ax.set_xlabel("day"); ax.set_ylabel("annualized volatility"); ax.legend(); ax.set_title("High frequency data sharpen volatility estimates")
save(f, "chvol_realized")

# ================ E values and sequential testing
f, ax = fig()
p1 = 0.55
for k in range(12):
    r_ = np.random.default_rng(k); x = r_.random(800) < p1
    lam = 0.2; W = np.cumprod(np.where(x, 1 + lam, 1 - lam)); ax.semilogy(W, color=C[0], lw=0.7, alpha=0.7)
    x0 = r_.random(800) < 0.5; W0 = np.cumprod(np.where(x0, 1 + lam, 1 - lam)); ax.semilogy(W0, color=C[1], lw=0.7, alpha=0.7)
ax.axhline(20, color=INK, ls=":", label="reject at wealth 20 (level 0.05)")
ax.plot([], [], color=C[0], label="alternative true, p = 0.55"); ax.plot([], [], color=C[1], label="null true, p = 0.5")
ax.set_xlabel("observations"); ax.set_ylabel("test martingale (wealth)"); ax.legend(); ax.set_title("Testing by betting: e processes")
save(f, "chev_wealth")
f, ax = fig()
ns = np.arange(1, 801); r_ = np.random.default_rng(3); x = (r_.random(800) < 0.55).astype(float); s = np.cumsum(x)
from scipy.special import betaln
bf = np.exp(betaln(1 + s, 1 + ns - s) - ns * np.log(0.5))
lam = 0.2; W = np.cumprod(np.where(x == 1, 1 + lam, 1 - lam))
z = (s - ns / 2) / np.sqrt(ns / 4); pv = 2 * (1 - norm.cdf(np.abs(z)))
ax.semilogy(ns, bf, label="Bayes factor, uniform prior on p"); ax.semilogy(ns, W, label="betting e process, fixed bet 0.2"); ax.semilogy(ns, 1 / np.maximum(pv, 1e-12), label="1 / p value (not an e value)")
ax.axhline(20, color=INK, ls=":"); ax.set_xlabel("observations"); ax.set_ylabel("evidence against the null"); ax.legend(); ax.set_title("Three measures of evidence along one data stream")
save(f, "chev_compare")
f, ax = fig()
looks = [1, 5, 20, 100, 400]; typeI_p = []; typeI_e = []
for L in looks:
    rej_p = 0; rej_e = 0
    for rep in range(2000):
        r_ = np.random.default_rng(10000 + rep); x = (r_.random(400) < 0.5).astype(float)
        idx = np.unique(np.linspace(400 / L, 400, L).astype(int)) - 1; s = np.cumsum(x)[idx]; nn = idx + 1
        zz = (s - nn / 2) / np.sqrt(nn / 4); rej_p += np.any(np.abs(zz) > 1.96)
        Wp = np.cumprod(np.where(x == 1, 1.2, 0.8)); Wm = np.cumprod(np.where(x == 1, 0.8, 1.2)); rej_e += np.any(0.5 * (Wp + Wm)[idx] >= 20)
    typeI_p.append(rej_p / 2000); typeI_e.append(rej_e / 2000)
ax.plot(looks, typeI_p, "o-", label="repeated z tests at level 0.05"); ax.plot(looks, typeI_e, "s-", label="e process with threshold 20")
ax.axhline(0.05, color=INK2, ls=":"); ax.set_xscale("log"); ax.set_xlabel("number of interim looks"); ax.set_ylabel("type I error"); ax.legend(); ax.set_title("Optional stopping inflates p value errors but not e value errors")
save(f, "chev_typeI")
np.savetxt(os.path.join(OUT, "chev_numbers.txt"), np.c_[looks, typeI_p, typeI_e], fmt="%.4f")

# ================ KQK endgame by retrograde analysis
def sq(r, c): return r * 8 + c
KM = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0)]
QD = KM
def kmoves(s):
    r, c = divmod(s, 8); return [sq(r + a, c + b) for a, b in KM if 0 <= r + a < 8 and 0 <= c + b < 8]
KMV = [kmoves(s) for s in range(64)]
def adj(a, b): return max(abs(a // 8 - b // 8), abs(a % 8 - b % 8)) <= 1
def qrays(q, block):
    r, c = divmod(q, 8); out = []
    for a, b in QD:
        rr, cc = r + a, c + b
        while 0 <= rr < 8 and 0 <= cc < 8:
            s2 = sq(rr, cc); out.append(s2)
            if s2 == block: break
            rr += a; cc += b
    return out
def q_attacks(q, wk, target): return target in qrays(q, wk) and not (target == wk)
t0 = time.time()
# state: (wk, bk, wq) with black to move ; values: DTM in plies for white win
legal = {}
for wk in range(64):
    for bk in range(64):
        if bk == wk or adj(wk, bk): continue
        for wq in range(64):
            if wq in (wk, bk): continue
            legal[(wk, bk, wq)] = True
def black_moves(wk, bk, wq):
    res = []
    for m in KMV[bk]:
        if m == wk or adj(m, wk): continue
        if m == wq:
            if adj(wq, wk): continue
            res.append(None); continue  # capture queen -> draw
        if m in qrays(wq, wk): continue
        res.append((wk, m, wq))
    return res
def in_check(wk, bk, wq): return bk in qrays(wq, wk)
btm = {}; wtm = {}
# black to move terminal: mate
for (wk, bk, wq) in legal:
    if in_check(wk, bk, wq) and not black_moves(wk, bk, wq): btm[(wk, bk, wq)] = 0
def white_succ(wk, bk, wq):
    out = []
    for m in KMV[wk]:
        if m == wq or adj(m, bk): continue
        out.append((m, bk, wq))
    for m in qrays(wq, wk):
        if m == bk: continue
        out.append((wk, bk, m))
    return out
ply = 0
while True:
    changed = False; ply += 1
    # white to move positions with a move into btm with value ply-1
    for (wk, bk, wq) in legal:
        if in_check(wk, bk, wq): continue  # white to move cannot have black in check
        key = (wk, bk, wq)
        if key in wtm: continue
        for s2 in white_succ(wk, bk, wq):
            if s2 in btm and btm[s2] == ply - 1 and not (adj(s2[2], s2[1]) and not adj(s2[2], s2[0])):
                wtm[key] = ply; changed = True; break
    ply += 1
    for key in legal:
        if key in btm: continue
        mv = black_moves(*key)
        if not mv or any(m is None for m in mv): continue
        vals = [wtm.get(m) for m in mv]
        if all(v is not None for v in vals) and max(vals) == ply - 1:
            btm[key] = ply; changed = True
    if not changed: break
dtm_w = np.array([(v + 1) // 2 for v in wtm.values()])
np.savetxt(os.path.join(OUT, "chkqk_numbers.txt"), [len(wtm), dtm_w.max(), time.time() - t0, len(legal)])
f, ax = fig()
vals, cnts = np.unique(dtm_w, return_counts=True)
ax.bar(vals, cnts, color=C[0]); ax.set_xlabel("moves to mate with best play (white to move)"); ax.set_ylabel("number of positions")
ax.set_title("Distance to mate in king and queen against king")
save(f, "chkqk_dtm")
# heatmap: average DTM by black king square
M = np.zeros(64); Cn = np.zeros(64)
for (wk, bk, wq), v in wtm.items(): M[bk] += (v + 1) // 2; Cn[bk] += 1
f, ax = fig(4.6, 4.0)
im = ax.imshow((M / np.maximum(Cn, 1)).reshape(8, 8), cmap="viridis", origin="lower"); ax.grid(False); plt.colorbar(im, ax=ax, label="mean moves to mate")
ax.set_xticks(range(8)); ax.set_xticklabels("abcdefgh"); ax.set_yticks(range(8)); ax.set_yticklabels(range(1, 9)); ax.set_title("The defending king is safest in the center")
save(f, "chkqk_heat")

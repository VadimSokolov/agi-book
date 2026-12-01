# Figures for the chapter on the artificial general engineer (from the AGE deck).
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os, sys

out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "figs")
os.makedirs(out, exist_ok=True)
MAROON = "#800000"
GREY = "#666666"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})

# 1. Topology optimization (SIMP, density filter, OC)
def lk():
    E, nu = 1.0, 0.3
    k = np.array([1/2-nu/6, 1/8+nu/8, -1/4-nu/12, -1/8+3*nu/8,
                  -1/4+nu/12, -1/8-nu/8, nu/6, 1/8-3*nu/8])
    i = [[0, 1, 2, 3, 4, 5, 6, 7], [1, 0, 7, 6, 5, 4, 3, 2], [2, 7, 0, 5, 6, 3, 4, 1], [3, 6, 5, 0, 7, 2, 1, 4], 
         [4, 5, 6, 7, 0, 1, 2, 3], [5, 4, 3, 2, 1, 0, 7, 6], [6, 3, 4, 1, 2, 7, 0, 5], [7, 2, 1, 4, 3, 6, 5, 0]]
    return E/(1-nu**2)*k[np.array(i)]

def top(nelx, nely, volfrac, penal, rmin, iters):
    Emin, E0 = 1e-9, 1.0
    ndof = 2*(nelx+1)*(nely+1)
    KE = lk()
    edof = np.zeros((nelx*nely, 8), dtype=int)
    for elx in range(nelx):
        for ely in range(nely):
            el = ely + elx*nely
            n1 = (nely+1)*elx + ely
            n2 = (nely+1)*(elx+1) + ely
            edof[el] = [2*n1+2, 2*n1+3, 2*n2+2, 2*n2+3, 2*n2, 2*n2+1, 2*n1, 2*n1+1]
    iK = np.kron(edof, np.ones((8, 1))).flatten()
    jK = np.kron(edof, np.ones((1, 8))).flatten()
    # filter
    rows, cols, vals = [], [], []
    r = int(np.ceil(rmin)) - 1
    for i in range(nelx):
        for j in range(nely):
            e1 = i*nely + j
            for k in range(max(i-r, 0), min(i+r+1, nelx)):
                for l in range(max(j-r, 0), min(j+r+1, nely)):
                    w = max(0.0, rmin - np.hypot(i-k, j-l))
                    rows.append(e1); cols.append(k*nely + l); vals.append(w)
    H = sp.coo_matrix((vals, (rows, cols)), shape=(nelx*nely, nelx*nely)).tocsc()
    Hs = np.asarray(H.sum(1)).flatten()
    # MBB half beam
    dofs = np.arange(ndof)
    fixed = np.union1d(dofs[0:2*(nely+1):2], [ndof-1])
    free = np.setdiff1d(dofs, fixed)
    f = np.zeros(ndof); f[1] = -1.0
    x = volfrac*np.ones(nelx*nely); xPhys = x.copy()
    hist = []
    for it in range(iters):
        sK = (KE.flatten()[None, :]*(Emin + xPhys[:, None]**penal*(E0-Emin))).flatten()
        K = sp.coo_matrix((sK, (iK, jK)), shape=(ndof, ndof)).tocsc()
        K = (K + K.T)/2
        u = np.zeros(ndof)
        u[free] = spsolve(K[free][:, free], f[free])
        ue = u[edof]
        ce = np.einsum("ij,jk,ik->i", ue, KE, ue)
        c = np.sum((Emin + xPhys**penal*(E0-Emin))*ce)
        hist.append(c)
        dc = -penal*xPhys**(penal-1)*(E0-Emin)*ce
        dv = np.ones(nelx*nely)
        dc = H @ (dc/Hs); dv = H @ (dv/Hs)
        l1, l2, move = 0.0, 1e9, 0.2
        while (l2-l1)/(l1+l2) > 1e-3:
            lm = 0.5*(l1+l2)
            xnew = np.clip(x*np.sqrt(np.maximum(-dc/dv/lm, 0)), np.maximum(0, x-move), np.minimum(1, x+move))
            xPhys = (H @ xnew)/Hs
            if xPhys.mean() > volfrac: l1 = lm
            else: l2 = lm
        x = xnew
    return xPhys.reshape((nelx, nely)).T, np.array(hist)

nelx, nely = 120, 40
img, hist = top(nelx, nely, 0.5, 3.0, 2.5, 80)
full = np.hstack([img[:, ::-1], img])  # mirror the half beam to show full MBB beam
fig, ax = plt.subplots(figsize=(9, 2.6))
ax.imshow(1-full, cmap="gray", vmin=0, vmax=1, interpolation="none")
ax.axis("off")
plt.tight_layout(); plt.savefig(f"{out}/chage_topopt.pdf"); plt.close()
fig, ax = plt.subplots(figsize=(4.5, 3))
ax.plot(hist, color=MAROON, lw=2)
ax.set_xlabel("iteration"); ax.set_ylabel("compliance $c(\\rho)$")
plt.tight_layout(); plt.savefig(f"{out}/chage_topopt_hist.pdf"); plt.close()
print("topopt: c0 %.1f  cfinal %.1f  solves %d  dofs %d" % (hist[0], hist[-1], len(hist), 2*(nelx+1)*(nely+1)))

# 2. Bayesian optimization with EI
rng = np.random.default_rng(3)
def ftrue(x): return np.sin(3*x) + 0.5*np.cos(7*x) + 0.3*x
def kern(a, b, ell=0.35, s2=1.0): return s2*np.exp(-0.5*(a[:, None]-b[None, :])**2/ell**2)
xs = np.linspace(0, 3, 400)
X = np.array([0.2, 1.1, 1.9, 2.7]); y = ftrue(X)
Kn = kern(X, X) + 1e-6*np.eye(len(X))
L = np.linalg.cholesky(Kn)
alpha = np.linalg.solve(L.T, np.linalg.solve(L, y - y.mean()))
ks = kern(xs, X)
mu = y.mean() + ks @ alpha
v = np.linalg.solve(L, ks.T)
sd = np.sqrt(np.maximum(1.0 - np.sum(v**2, 0), 1e-12))
fstar = y.min()
z = (fstar - mu)/sd
ei = (fstar - mu)*norm.cdf(z) + sd*norm.pdf(z)
xnext = xs[np.argmax(ei)]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.5, 4.4), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
a1.plot(xs, ftrue(xs), color=GREY, ls=":", lw=1.5, label="true performance")
a1.plot(xs, mu, color=MAROON, lw=2, label="posterior mean")
a1.fill_between(xs, mu-2*sd, mu+2*sd, color=MAROON, alpha=0.15, label="95% band")
a1.scatter(X, y, color="black", zorder=5, label="simulations run")
a1.axvline(xnext, color="black", lw=1, ls="dashed")
a1.legend(fontsize=9, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4)
a1.set_ylabel("$f(x)$")
a2.plot(xs, ei, color=MAROON, lw=2)
a2.axvline(xnext, color="black", lw=1, ls="dashed")
a2.set_ylabel("EI$(x)$"); a2.set_xlabel("design variable $x$")
plt.tight_layout(); plt.savefig(f"{out}/chage_bo.pdf"); plt.close()
print("BO next x %.3f" % xnext)

# 3. Fourier mode truncation
n = 512
t = np.linspace(0, 1, n, endpoint=False)
field = np.exp(-((t-0.35)/0.08)**2) + 0.6*np.exp(-((t-0.7)/0.12)**2) + 0.05*np.sin(2*np.pi*40*t)
F = np.fft.rfft(field)
def trunc(k):
    G = F.copy(); G[k+1:] = 0
    return np.fft.irfft(G, n)
ks_list = [2, 4, 8, 16, 32, 64]
errs = [np.linalg.norm(field-trunc(k))/np.linalg.norm(field) for k in ks_list]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.2))
a1.plot(t, field, color=GREY, lw=1, label="field $v(x)$")
a1.plot(t, trunc(4), color=MAROON, lw=1.5, ls="dashed", label="$k_{\\max}=4$")
a1.plot(t, trunc(16), color=MAROON, lw=2, label="$k_{\\max}=16$")
a1.legend(fontsize=9, frameon=False); a1.set_xlabel("$x$")
a2.semilogy(ks_list, errs, "o-", color=MAROON, lw=2)
a2.set_xscale("log", base=2)
a2.set_xlabel("modes kept $k_{\\max}$"); a2.set_ylabel("relative $L^2$ error")
plt.tight_layout(); plt.savefig(f"{out}/chage_fourier.pdf"); plt.close()
print("fourier errs", dict(zip(ks_list, np.round(errs, 4))))

# 4. Break even
cf, cs, N = 24.0, 0.01/3600, 1000
M = np.logspace(1, 5, 200)
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.loglog(M, M*cf, color=GREY, lw=2, label="direct simulation $M c_f$")
ax.loglog(M, N*cf + M*cs, color=MAROON, lw=2, label="surrogate $N c_f + M c_s$")
ax.axvline(N*cf/(cf-cs), color="black", lw=1, ls="dashed")
ax.set_xlabel("design evaluations $M$"); ax.set_ylabel("compute hours")
ax.legend(frameon=False, fontsize=10)
plt.tight_layout(); plt.savefig(f"{out}/chage_breakeven.pdf"); plt.close()

# 5. Tolerance stack Monte Carlo
sig = np.array([0.02, 0.03, 0.015, 0.025, 0.02])  # mm
T = 0.1
ss = np.sqrt(np.sum(sig**2))
yld = norm.cdf(T/ss) - norm.cdf(-T/ss)
draws = rng.normal(0, 1, (200000, len(sig))) @ sig
mc = np.mean(np.abs(draws) <= T)
fig, ax = plt.subplots(figsize=(5.5, 3.2))
ax.hist(draws, bins=120, density=True, color=MAROON, alpha=0.5)
xx = np.linspace(-0.2, 0.2, 400)
ax.plot(xx, norm.pdf(xx, 0, ss), color="black", lw=1.5)
for s in (-T, T): ax.axvline(s, color="black", ls="dashed", lw=1)
ax.set_xlabel("stack deviation (mm)"); ax.set_yticks([])
plt.tight_layout(); plt.savefig(f"{out}/chage_stack.pdf"); plt.close()
print("stack sigma %.4f  yield %.4f  MC %.4f  ppm out %.0f" % (ss, yld, mc, (1-yld)*1e6))

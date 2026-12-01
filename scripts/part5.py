from common import *
from scipy import stats

# ================ Chapter 23 dynamic programming and Q learning
H, Wd = 8, 10
walls = {(2, 3), (3, 3), (4, 3), (5, 3), (5, 6), (4, 6), (3, 6), (1, 7)}
goal, pit = (7, 9), (6, 5)
acts = [(1, 0), (-1, 0), (0, 1), (0, -1)]
def step(s, a):
    ns = (s[0] + a[0], s[1] + a[1])
    if not (0 <= ns[0] < H and 0 <= ns[1] < Wd) or ns in walls: ns = s
    r = 1.0 if ns == goal else (-1.0 if ns == pit else -0.02)
    return ns, r, ns in (goal, pit)
V = np.zeros((H, Wd)); gamma = 0.95; deltas = []
for it in range(200):
    Vn = V.copy()
    for i in range(H):
        for j in range(Wd):
            if (i, j) in walls or (i, j) in (goal, pit): continue
            vals = []
            for a in acts:
                ns, r, done = step((i, j), a); vals.append(r + (0 if done else gamma * V[ns]))
            Vn[i, j] = max(vals)
    deltas.append(np.abs(Vn - V).max()); V = Vn
f, ax = fig(5.2, 4.2)
Vm = np.ma.array(V, mask=np.zeros_like(V, bool))
for w in walls: Vm.mask[w] = True
im = ax.imshow(Vm, cmap="viridis", origin="lower"); ax.grid(False); plt.colorbar(im, ax=ax, fraction=0.04)
for i in range(H):
    for j in range(Wd):
        if (i, j) in walls or (i, j) in (goal, pit): continue
        best = max(acts, key=lambda a: step((i, j), a)[1] + (0 if step((i, j), a)[2] else gamma * V[step((i, j), a)[0]]))
        ax.arrow(j, i, 0.3 * best[1], 0.3 * best[0], head_width=0.15, color="white", lw=0.8)
ax.text(goal[1], goal[0], "G", ha="center", va="center", color="white", fontsize=12); ax.text(pit[1], pit[0], "X", ha="center", va="center", color="white", fontsize=12)
for w in walls: ax.add_patch(plt.Rectangle((w[1] - 0.5, w[0] - 0.5), 1, 1, color=INK2))
ax.set_title("Value iteration: optimal values and greedy policy")
save(f, "ch23_gridworld")
f, ax = fig(5.4, 2.7)
ax.semilogy(np.maximum(deltas, 1e-16), color=C[0]); ax.set_xlim(0, 60); ax.set_xlabel("sweep"); ax.set_ylabel(r"$\|V_{k+1}-V_k\|_\infty$"); ax.set_title(r"Contraction at rate $\gamma$")
save(f, "ch23_vi_conv")

def qlearn(eps, alpha, episodes, seed):
    r_ = np.random.default_rng(seed); Q = np.zeros((H, Wd, 4)); ret = []
    for ep in range(episodes):
        s = (0, 0); tot = 0
        for t in range(200):
            a = r_.integers(4) if r_.random() < eps else int(np.argmax(Q[s] + 1e-9 * r_.random(4)))
            ns, r, done = step(s, acts[a]); tot += r
            Q[s][a] += alpha * (r + (0 if done else gamma * Q[ns].max()) - Q[s][a]); s = ns
            if done: break
        ret.append(tot)
    return Q, np.array(ret)
f, ax = fig()
for k, (eps, al) in enumerate([(0.05, 0.5), (0.1, 0.5), (0.3, 0.5), (0.1, 0.1)]):
    R = np.mean([qlearn(eps, al, 600, s)[1] for s in range(8)], 0)
    ax.plot(np.convolve(R, np.ones(20) / 20, "valid"), color=C[k], label=fr"$\epsilon$ = {eps}, $\alpha$ = {al}")
ax.set_xlabel("episode"); ax.set_ylabel("return (moving average)"); ax.legend(); ax.set_title("Q learning on the grid world")
save(f, "ch23_qlearn")

# ================ Chapter 24 AlphaZero chess
f, ax = fig()
Nn = np.arange(0, 200)
for k, (prior, cpuct) in enumerate([(0.5, 1.5), (0.1, 1.5), (0.5, 4.0)]):
    ax.plot(Nn, cpuct * prior * np.sqrt(1000) / (1 + Nn), color=C[k], label=f"P = {prior}, c = {cpuct}")
ax.set_xlabel("visits to the child action"); ax.set_ylabel("exploration bonus U(s, a)"); ax.legend(); ax.set_yscale("log")
ax.set_title(r"PUCT bonus $c\,P(s,a)\sqrt{N(s)}/(1+N(s,a))$ with $N(s)=1000$")
save(f, "ch24_puct")

f, ax = fig()
dr = np.linspace(-800, 800, 400); ax.plot(dr, 1 / (1 + 10 ** (-dr / 400)), color=C[0], label="logistic Elo curve")
ax.plot(dr, stats.norm.cdf(dr / (200 * np.sqrt(2))), color=C[1], ls="dashed", label="normal Elo curve")
ax.set_xlabel("rating difference"); ax.set_ylabel("expected score"); ax.legend(); ax.set_title("Elo expected score")
save(f, "ch24_elo")

def mobility(piece):
    M = np.zeros((8, 8))
    for r in range(8):
        for c in range(8):
            if piece == "N":
                M[r, c] = sum(0 <= r + a < 8 and 0 <= c + b < 8 for a, b in [(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)])
            else:
                dirs = {"B": [(1, 1), (1, -1), (-1, 1), (-1, -1)], "R": [(1, 0), (-1, 0), (0, 1), (0, -1)]}
                ds = dirs["B"] + dirs["R"] if piece == "Q" else dirs[piece]
                for a, b in ds:
                    rr, cc = r + a, c + b
                    while 0 <= rr < 8 and 0 <= cc < 8: M[r, c] += 1; rr += a; cc += b
    return M
f, axs = fig(5.8, 2.2, 1, 4)
for a, pc, nm in zip(axs, "NBRQ", ["knight", "bishop", "rook", "queen"]):
    im = a.imshow(mobility(pc), cmap="viridis", origin="lower"); a.set_title(f"{nm}"); a.grid(False)
    a.set_xticks(range(8)); a.set_xticklabels("abcdefgh", fontsize=6); a.set_yticks(range(8)); a.set_yticklabels(range(1, 9), fontsize=6)
    for i in range(8):
        for j in range(8): a.text(j, i, int(mobility(pc)[i, j]), ha="center", va="center", fontsize=4.5, color="white")
save(f, "ch24_mobility")

# knight's tour by Warnsdorff
def warnsdorff(start=(0, 0)):
    moves = [(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)]
    B = -np.ones((8, 8), int); r, c = start; B[r, c] = 0; path = [(r, c)]
    for k in range(1, 64):
        cand = [(r + a, c + b) for a, b in moves if 0 <= r + a < 8 and 0 <= c + b < 8 and B[r + a, c + b] < 0]
        def deg(p): return sum(0 <= p[0] + a < 8 and 0 <= p[1] + b < 8 and B[p[0] + a, p[1] + b] < 0 for a, b in moves)
        r, c = min(cand, key=lambda p: (deg(p), p)); B[r, c] = k; path.append((r, c))
    return B, path
B, path = warnsdorff()
f, ax = fig(4.2, 4.2)
ax.imshow(np.add.outer(np.arange(8), np.arange(8)) % 2, cmap="Greys", alpha=0.25, origin="lower"); ax.grid(False)
pp = np.array(path); ax.plot(pp[:, 1], pp[:, 0], color=C[0], lw=1.2)
for k, (r, c) in enumerate(path): ax.text(c, r, k + 1, ha="center", va="center", fontsize=6, color=INK)
ax.set_xticks(range(8)); ax.set_xticklabels("abcdefgh"); ax.set_yticks(range(8)); ax.set_yticklabels(range(1, 9)); ax.set_title("A knight's tour by Warnsdorff's greedy rule")
save(f, "ch24_knight_tour")

# MCTS on tic tac toe
lines = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]
def winner(b):
    for a, b_, c in lines:
        if b[a] != 0 and b[a] == b[b_] == b[c]: return b[a]
    return 0 if 0 in b else 2
class Node:
    __slots__ = ("b", "p", "kids", "N", "W", "move")
    def __init__(s, b, p, move=None): s.b = b; s.p = p; s.kids = None; s.N = 0; s.W = 0.0; s.move = move
def rollout(b, p, r_):
    b = list(b)
    while True:
        w = winner(b)
        if w: return 0 if w == 2 else w
        mv = [i for i in range(9) if b[i] == 0]; b[r_.choice(mv)] = p; p = -p
def mcts(b, p, iters, r_, c=1.4):
    root = Node(tuple(b), p)
    for _ in range(iters):
        node = root; path = [node]
        while node.kids is not None and node.kids and not winner(node.b):
            node = max(node.kids, key=lambda k: (k.W / k.N if k.N else 0) + c * np.sqrt(np.log(node.N + 1) / (k.N + 1e-9)) if k.N else 1e9)
            path.append(node)
        if not winner(node.b):
            node.kids = []
            for i in range(9):
                if node.b[i] == 0:
                    nb = list(node.b); nb[i] = node.p; node.kids.append(Node(tuple(nb), -node.p, i))
            node = node.kids[r_.integers(len(node.kids))]; path.append(node)
        w = winner(node.b); v = (0 if w == 2 else w) if w else rollout(node.b, node.p, r_)
        for nd in path:
            nd.N += 1; nd.W += v * (-nd.p)  # reward from perspective of player who moved into nd
    return root
r_ = np.random.default_rng(5)
root = mcts([0] * 9, 1, 4000, r_)
Nv = np.zeros(9)
for k in root.kids: Nv[k.move] = k.N
f, ax = fig(3.8, 3.6)
im = ax.imshow(Nv.reshape(3, 3), cmap="viridis"); ax.grid(False); plt.colorbar(im, ax=ax)
for i in range(9): ax.text(i % 3, i // 3, int(Nv[i]), ha="center", va="center", color="white")
ax.set_xticks([]); ax.set_yticks([]); ax.set_title("MCTS visit counts at the empty board")
save(f, "ch24_ttt_visits")

def play(iters_x, iters_o, seed):
    r2 = np.random.default_rng(seed); b = [0] * 9; p = 1
    while not winner(b):
        it = iters_x if p == 1 else iters_o
        if it == 0: mv = r2.choice([i for i in range(9) if b[i] == 0])
        else:
            rt = mcts(b, p, it, r2); mv = max(rt.kids, key=lambda k: k.N).move
        b[mv] = p; p = -p
    return winner(b)
f, ax = fig()
its = [5, 20, 50, 200, 800]; W = []; D = []; Lr = []
for it in its:
    res = [play(it, 0, s) for s in range(60)]
    W.append(np.mean([r == 1 for r in res])); D.append(np.mean([r == 2 for r in res])); Lr.append(np.mean([r == -1 for r in res]))
ax.plot(its, W, "o-", label="MCTS wins"); ax.plot(its, D, "s-", label="draws"); ax.plot(its, Lr, "^-", label="losses")
ax.set_xscale("log"); ax.set_xlabel("MCTS iterations per move"); ax.set_ylabel("fraction of 60 games"); ax.legend(); ax.set_title("MCTS (as X) against a random player")
save(f, "ch24_ttt_strength")
res_self = [play(800, 800, 100 + s) for s in range(40)]
np.savetxt(os.path.join(OUT, "ch24_selfplay.txt"), [np.mean([r == 2 for r in res_self])])

# ================ Chapter 25 Go and bandits
f, ax = fig()
games = ["tic tac toe", "connect four", "checkers", "chess", "Go 19x19"]
logs = [np.log10(5478), np.log10(4.53e12), np.log10(5e20), 44.0, np.log10(2.08e170) ]
ax.barh(games, logs, color=[C[0], C[1], C[2], C[3], C[6]]); ax.set_xlabel(r"$\log_{10}$ of the number of legal positions")
for i, v in enumerate(logs): ax.text(v + 2, i, f"$10^{{{v:.0f}}}$", va="center", fontsize=8)
ax.set_xlim(0, 190); ax.set_title("State space sizes of classic games"); ax.grid(axis="y")
save(f, "ch25_state_space")

K = 10; mus = np.linspace(0.2, 0.7, K); T = 5000
def bandit(policy, seed):
    r = np.random.default_rng(seed); N = np.zeros(K); S = np.zeros(K); reg = []; tot = 0
    for t in range(1, T + 1):
        if policy == "ucb": a = int(np.argmax(np.where(N > 0, S / np.maximum(N, 1) + np.sqrt(2 * np.log(t) / np.maximum(N, 1)), 1e9)))
        elif policy == "ts": a = int(np.argmax(r.beta(1 + S, 1 + N - S)))
        elif policy == "eps": a = r.integers(K) if r.random() < 0.1 else int(np.argmax(S / np.maximum(N, 1)))
        else: a = int(np.argmax(np.where(N > 0, S / np.maximum(N, 1), 1e9)))
        x = r.random() < mus[a]; N[a] += 1; S[a] += x; tot += mus.max() - mus[a]; reg.append(tot)
    return np.array(reg)
f, ax = fig()
for k, (pl, lab) in enumerate([("ucb", "UCB1"), ("ts", "Thompson sampling (Bayes)"), ("eps", r"$\epsilon$ greedy, 0.1"), ("greedy", "greedy")]):
    ax.plot(np.mean([bandit(pl, s) for s in range(20)], 0), color=C[k], label=lab)
ax.set_xlabel("round"); ax.set_ylabel("cumulative regret"); ax.legend(); ax.set_title("Bandits: the engine inside tree search")
save(f, "ch25_bandits")

f, ax = fig()
tt = np.arange(1, T + 1); ax.plot(tt, np.mean([bandit("ucb", s) for s in range(20)], 0), color=C[0], label="UCB1")
ax.plot(tt, 8 * np.log(tt), color=INK2, ls=":", label=r"$c\log t$")
ax.set_xscale("log"); ax.set_xlabel("round (log scale)"); ax.set_ylabel("regret"); ax.legend(); ax.set_title("UCB1 regret on a logarithmic time axis")
save(f, "ch25_logregret")

# Go: random play territory estimate on small board with simple capture rules
def go_random_game(N, r):
    b = np.zeros((N, N), int); p = 1; passes = 0
    def group(b, i, j):
        col = b[i, j]; st = [(i, j)]; seen = {(i, j)}; libs = set()
        while st:
            x, y = st.pop()
            for a, c in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                u, v = x + a, y + c
                if 0 <= u < N and 0 <= v < N:
                    if b[u, v] == 0: libs.add((u, v))
                    elif b[u, v] == col and (u, v) not in seen: seen.add((u, v)); st.append((u, v))
        return seen, libs
    for mv in range(N * N * 3):
        empt = list(zip(*np.where(b == 0))); r.shuffle(empt); played = False
        for (i, j) in empt:
            # avoid filling own eye
            nb = [b[i + a, j + c] for a, c in ((1, 0), (-1, 0), (0, 1), (0, -1)) if 0 <= i + a < N and 0 <= j + c < N]
            if all(x == p for x in nb): continue
            b2 = b.copy(); b2[i, j] = p
            for a, c in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                u, v = i + a, j + c
                if 0 <= u < N and 0 <= v < N and b2[u, v] == -p:
                    g, l = group(b2, u, v)
                    if not l:
                        for x in g: b2[x] = 0
            g, l = group(b2, i, j)
            if not l: continue
            b = b2; played = True; break
        if not played:
            passes += 1
            if passes >= 2: break
        else: passes = 0
        p = -p
    own = np.sign(b).astype(float)
    for i in range(N):
        for j in range(N):
            if b[i, j] == 0:
                nb = [b[i + a, j + c] for a, c in ((1, 0), (-1, 0), (0, 1), (0, -1)) if 0 <= i + a < N and 0 <= j + c < N]
                own[i, j] = np.sign(sum(nb))
    return own
r = np.random.default_rng(9); Own = np.mean([go_random_game(9, r) for _ in range(150)], 0)
f, ax = fig(4.2, 3.8)
im = ax.imshow(Own, cmap="RdBu_r", vmin=-0.3, vmax=0.3); ax.grid(False); plt.colorbar(im, ax=ax, label="mean ownership (black +)")
ax.set_xticks([]); ax.set_yticks([]); ax.set_title("Monte Carlo ownership on a 9x9 Go board")
save(f, "ch25_go_ownership")

# ================ Chapter 26 TD self play for tic tac toe
def all_moves(b): return [i for i in range(9) if b[i] == 0]
def td_selfplay(games, alpha=0.2, eps=0.1, seed=0):
    r = np.random.default_rng(seed); Vt = {}; curve = []
    def val(b):
        w = winner(b)
        if w: return {1: 1.0, -1: 0.0, 2: 0.5}[w]
        return Vt.get(b, 0.5)
    for g in range(games):
        b = (0,) * 9; p = 1
        while not winner(b):
            mv = all_moves(b); nexts = [tuple(p if i == m else b[i] for i in range(9)) for m in mv]
            vals = [val(nb) if p == 1 else 1 - val(nb) for nb in nexts]
            nb = nexts[r.integers(len(nexts))] if r.random() < eps else nexts[int(np.argmax(vals))]
            Vt[b] = val(b) + alpha * (val(nb) - val(b)); b = nb; p = -p
        if g % 250 == 0:
            res = []
            for s in range(100):
                bb = (0,) * 9; pp = 1; r3 = np.random.default_rng(s)
                while not winner(bb):
                    mv = all_moves(bb)
                    if pp == 1:
                        nexts = [tuple(1 if i == m else bb[i] for i in range(9)) for m in mv]; bb = nexts[int(np.argmax([val(x) for x in nexts]))]
                    else:
                        m = r3.choice(mv); bb = tuple(-1 if i == m else bb[i] for i in range(9))
                    pp = -pp
                res.append(winner(bb))
            curve.append((g, np.mean([x == 1 for x in res]), np.mean([x == -1 for x in res])))
    return np.array(curve)
cv = td_selfplay(6000)
f, ax = fig()
ax.plot(cv[:, 0], cv[:, 1], "o-", ms=3, label="win rate against random"); ax.plot(cv[:, 0], cv[:, 2], "s-", ms=3, label="loss rate against random")
ax.set_xlabel("self play games"); ax.legend(); ax.set_title("Temporal difference learning by self play")
save(f, "ch26_td_curve")

f, ax = fig()
c_vals = [0.25, 0.7, 1.4, 3, 6]; out = []
for cc in c_vals:
    sc = 0
    for s in range(30):
        r2 = np.random.default_rng(300 + s); b = [0] * 9; p = 1
        while not winner(b):
            if p == 1:
                rt = mcts(b, p, 300, r2, c=cc); mv = max(rt.kids, key=lambda k: k.N).move
            else:
                mv = r2.choice([i for i in range(9) if b[i] == 0])
            b[mv] = p; p = -p
        w = winner(b); sc += 1 if w == 1 else (0.5 if w == 2 else 0)
    out.append(sc / 30)
ax.plot(c_vals, out, "o-", color=C[0]); ax.set_xscale("log"); ax.set_xlabel("exploration constant c"); ax.set_ylabel("score against random (300 iterations)")
ax.set_title("Sensitivity to the exploration constant")
save(f, "ch26_c_sens")

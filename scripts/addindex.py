import re, glob, sys
terms = ["Bayes' rule","posterior predictive","marginal likelihood","Bayes factor","Lindley's paradox","Tweedie's formula","empirical Bayes","hierarchical model","Kelly criterion","expected utility","Bayes action",
"Kolmogorov superposition","Hilbert's thirteenth problem","universal approximation","ridge function","curse of dimensionality","Kolmogorov Arnold network","Kolmogorov GAM network","KGAM",
"ReLU","dropout","spike and slab","deep ensemble","weight decay","early stopping","posterior concentration",
"ridge regression","lasso","horseshoe","half Cauchy","global local shrinkage","scale mixture","variance mean mixture","coordinate descent","regularization path","best subset",
"proximal operator","soft thresholding","hard thresholding","ISTA","FISTA","Moreau envelope","Huber","ADMM","total variation","majorization","EM algorithm",
"data augmentation","Pólya Gamma","support vector machine","hinge loss","Gibbs sampler","logistic regression",
"scale mixture EM","Nesterov","learning rate","Adam","momentum",
"simulated annealing","Boltzmann distribution","slice sampling","maximum expected utility","stochastic programming",
"stochastic gradient descent","Langevin","stochastic gradient Langevin dynamics","Hamiltonian Monte Carlo","edge of stability",
"vertical likelihood","nested sampling","split sampling","N queens","random polynomial time","partition function",
"particle filter","particle learning","effective sample size","sufficient statistics","Kalman filter",
"generative Bayesian computation","quantile network","check loss","approximate Bayesian computation","simulation based calibration","amortized",
"newsvendor","weighted Bayesian bootstrap","Bayesian bootstrap","double descent","interpolation threshold","minimum norm","random features",
"Gaussian process","kernel trick","neural tangent kernel","Matérn","length scale",
"variational inference","evidence lower bound","ELBO","mean field","variational autoencoder","Kullback Leibler",
"Bayesian optimization","expected improvement","upper confidence bound","Thompson sampling",
"diffusion model","score matching","probability flow","classifier free guidance",
"attention","Nadaraya Watson","kernel smoother","positional encoding","in context learning","bandwidth",
"prior fitted network","TabPFN","Hopfield network","associative memory","Boltzmann machine",
"recurrent neural network","LSTM","state space model","Mamba","vanishing gradient",
"language model","perplexity","Zipf's law","n gram","temperature",
"mixture of experts","gating network","load balancing","top k routing","Switch Transformer",
"partial least squares","principal components","Krylov subspace","deep portfolio theory",
"Lighthill Whitham Richards","fundamental diagram",
"Bellman equation","value iteration","Q learning","temporal difference","Markov decision process",
"AlphaZero","AlphaGo","MuZero","Monte Carlo tree search","PUCT","UCT","UCB1","multi armed bandit","regret","self play","Stockfish","Leela Chess Zero","Plaskett's puzzle","Elo","knight's tour",
"Bradley Terry","reward model","direct preference optimization","reinforcement learning from human feedback","verifiable rewards",
"efficient frontier","stochastic volatility","sparse library regression","Lorenz","digital twin","scaling law","transformer"]
terms = sorted(set(terms), key=len, reverse=True)
def protect(line):
    # return list of (start,end) spans that are forbidden: math, commands args
    spans=[]
    for m in re.finditer(r"\$[^$]*\$|\\[a-zA-Z]+\*?(\[[^\]]*\])?(\{[^{}]*\})*|\\\(.*?\\\)", line): spans.append((m.start(), m.end()))
    return spans
for fn in sorted(glob.glob("chapters/ch*.tex")):
    src = open(fn).read()
    if "\\index{" in src: continue
    out=[]; inenv=False
    for line in src.split("\n"):
        st=line.strip()
        if st.startswith("\\begin{equation") or st.startswith("\\begin{align") or st.startswith("\\begin{tabular") or st.startswith("\\begin{algo"): inenv=True
        if inenv or not st or st.startswith("\\") or st.startswith("%"):
            if st.startswith("\\end{equation") or st.startswith("\\end{align") or st.startswith("\\end{tabular") or st.startswith("\\end{algo"): inenv=False
            out.append(line); continue
        spans=protect(line); used=set(); ins=[]
        for t in terms:
            for m in re.finditer(r"(?<![A-Za-z])"+re.escape(t)+r"(s|es)?(?![A-Za-z])", line, flags=re.I if t[0].islower() else 0):
                if any(a<=m.start()<b for a,b in spans) or any(a<=m.start()<b or m.start()<=a<m.end() for a,b,_ in ins): continue
                if t.lower() in used: break
                used.add(t.lower()); ins.append((m.start(), m.end(), t)); break
        for a,b,t in sorted(ins, reverse=True):
            key = t if not t[0].islower() else t
            line = line[:b] + "\\index{" + key.replace("!", "\"!").replace("@", "\"@") + "}" + line[b:]
        out.append(line)
    open(fn,"w").write("\n".join(out))
print("done")

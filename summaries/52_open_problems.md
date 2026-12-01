# Chapter 52. Open Problems

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 52. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

What are the important and tractable problems left open by the book's themes of algorithms, learning, architectures and decisions? Chapter 52 poses twenty numbered problems in prose, without theorem environments or labels, so none is catalogued. Algorithms: (1) a proof of an O(1/t^2) rate for scale mixture EM with Nesterov extrapolation; (2) a minibatch scale mixture EM that preserves monotonicity in expectation; (3) polynomial mixing bounds for vertical likelihood ladders in N queens counting; (4) characterization of the stationary distribution of constant step SGD in overparameterized networks. Learning: (5) the right prior for prior fitted networks on tabular data; (6) finite sample calibration of generative Bayesian computation posteriors; (7) double descent with a horseshoe prior on random feature weights. Architectures: (8) optimal Kolmogorov embeddings for KGAM networks; (9) when local linear attention reduces boundary bias; (10) routing in mixtures of experts as Dirichlet posterior inference. Games and decisions: (11) PUCT exploration derived from a posterior over the policy; (12) a regret analysis for Thompson sampling in trees; (13) expected utility decoding for language models. Toward AGI: (14) the prior induced by a trained model and a usable regret guarantee; (15) conditions on a fallible verifier under which success decays polynomially, not geometrically, with horizon; (16) a rate for degradation when training against a verifier with false pass rate zeta; (17) allocation of cheap and expensive checks as a Markov decision process; (18) neural operators with calibrated error bars; (19) the long run rate of recursive self improvement, with a conjecture that a verifier of fixed cost per check cannot give a returns exponent above one; (20) protocols for human verification at scale. Problem 19 contains the one explicit conjecture.

## From the literature

The problems build on results presented earlier: the Bayes agent and mixture regret, the greedy policy value error bound with factor 2 gamma over 1 minus gamma, Thompson sampling and UCB for bandits, PUCT in AlphaZero (Silver et al. 2018), local linear attention (Zuo et al. 2025), Nesterov acceleration (Nesterov 1983), and the Kolmogorov Arnold superposition theorem.

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

open problems, acceleration of scale mixture EM, Nesterov extrapolation, stochastic EM, vertical likelihood mixing, N queens counting, SGD stationary distribution, prior fitted networks, calibration of generative posteriors, double descent horseshoe, Kolmogorov embeddings, attention as local polynomial regression, Bayesian routing mixture of experts, Thompson sampling tree search, expected utility decoding, compounding error, fallible verifier, verification allocation, neural operators with error bars, recursive self improvement rate, human verification

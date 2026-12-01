# Chapter 6. Regularization: From Tikhonov to the Horseshoe

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 6. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

Chapter 6 traces regularization from Tikhonov's treatment of ill posed inverse problems to the horseshoe prior. A penalty on coefficients in a penalized least squares objective is the negative log of a prior, so ridge, lasso, bridge and nonconvex penalties correspond to Gaussian, Laplace and heavier tailed priors, and the normal means problem shows each estimator's shrinkage profile. Most shrinkage priors are normal scale mixtures with local scales lambda_j and a global scale tau. The horseshoe (Carvalho, Polson and Scott 2010) takes half Cauchy local scales, which induces a Beta one half one half prior on the shrinkage weight kappa, a logarithmic pole at zero for noise and heavy tails for signals. Theorem 6.1 gives the exact marginal density in terms of the exponential integral E1 and the two sided bounds (K/2) log(1+4/theta^2) < p(theta) < K log(1+2/theta^2), with K = 1/sqrt(2 pi^3), with the pole and the theta to the minus two tail; tail robustness follows from Tweedie's formula. The chapter also covers the lasso path and coordinate descent with soft thresholding, the NP hard l0 problem and spike and slab selection, hierarchical duality between penalties and priors, choosing the global scale, and regularization for deep networks. The universal prior of Chapter 2 is related to shrinkage priors as computable relatives.

## From the literature

Tikhonov regularization and ridge regression (Tikhonov 1963). The lasso (Tibshirani 1996) and coordinate descent with soft thresholding. Laplace prior as an exponential scale mixture of normals (Andrews and Mallows 1974). Tweedie's formula for the posterior mean. Minimax risk 2 s log(n/s) for sparse normal means (Donoho, Johnstone, Hoch and Stern 1992). The origin of the horseshoe density bounds is Theorem 1 of Carvalho, Polson and Scott (2010). Half Cauchy priors for scales (Polson and Scott 2012). Hierarchical duality of penalties and priors (Polson and Scott 2016). Bayesian l0 methods (Polson and Sun 2019). Lasso meets horseshoe survey (Bhadra and colleagues 2019).

## New results

<!-- results:begin -->
- [Horseshoe marginal density and two sided bounds](../RESULTS.md#horseshoe_density_bounds) (Theorem 6.1, page 47; proved): The horseshoe prior has an exact marginal density in terms of the exponential integral, with logarithmic upper and lower bounds that show a pole at zero and tails decaying like theta to the minus two. First stated in Carvalho, Polson and Scott (2010), The horseshoe estimator for sparse signals, Biometrika 97(2).
- [Tail robustness of the horseshoe posterior mean](../RESULTS.md#horseshoe_tail_robustness) (Proposition 6.2, page 49; proved): Under the standard horseshoe prior and a normal observation of unit variance, the posterior mean equals the observation plus the score of the marginal density, and the difference between them vanishes for large observations. First stated in Carvalho, Polson and Scott (2010), The horseshoe estimator for sparse signals, Biometrika 97(2).
<!-- results:end -->

## Key terms

regularization, Tikhonov, ill posed problem, ridge regression, lasso, penalty, shrinkage prior, normal scale mixture, local scale, global scale, global local shrinkage, horseshoe prior, half Cauchy, Beta one half one half, shrinkage weight, exponential integral, sparsity, normal means problem, soft thresholding, coordinate descent, regularization path, best subset, l0 penalty, spike and slab, hierarchical duality, tail robustness, minimax risk, Bayesian lasso

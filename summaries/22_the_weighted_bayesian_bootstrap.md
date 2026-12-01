# Chapter 22. The Weighted Bayesian Bootstrap

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 22. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

The weighted Bayesian bootstrap (WBB) turns posterior sampling into a collection of independent optimization problems. Random weights, for example independent Exponential(1), multiply each log likelihood term and the log prior, and each draw of the weights is solved by maximization (or Newton steps, or a lasso solver), so the solutions are approximately posterior draws. The method builds on Rubin's Bayesian bootstrap and the weighted likelihood bootstrap, adding a randomly weighted prior term that regularizes each problem and works in high dimensions. Under regularity conditions the draws are asymptotically normal around the posterior mode with the inverse observed information as covariance, matching the Bernstein von Mises approximation, and with the sandwich covariance under misspecification. The chapter compares WBB with random walk Metropolis for logistic regression, measures frequentist coverage of its intervals (which undercover in small samples and approach nominal coverage as the sample grows), and uses weighted lasso paths to quantify uncertainty about variable selection. It views the weight to solution map as a generator, links deep ensembles to the weighted bootstrap, and discusses parallel scaling and subsampling.

## From the literature

The Bayesian bootstrap (Rubin 1981) with a Dirichlet posterior on data point probabilities. The weighted likelihood bootstrap (Newton and Raftery 1994). Bernstein von Mises approximation of the posterior. Sandwich covariance under misspecification. Lasso and the Laplace prior. Deep ensembles as approximate posterior samples.

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

weighted Bayesian bootstrap, Bayesian bootstrap, weighted likelihood bootstrap, random weights, posterior sampling by optimization, perturbation methods, randomized MAP, Bernstein von Mises, sandwich covariance, logistic regression, weighted lasso, variable selection uncertainty, coverage, deep ensembles, subsampling, embarrassingly parallel

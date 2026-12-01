# Chapter 32. Deep Partial Least Squares and Factor Models

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 32. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

This chapter covers supervised dimension reduction with deep partial least squares (deep PLS) and factor models in finance. Principal components regression compresses inputs by their own variance, which can miss directions that predict the response. Partial least squares chooses weight vectors that maximize covariance with the response, and a simulation with forty inputs and three latent factors shows PLS needs fewer components. Deep PLS models the response as a deep network of the K PLS scores, giving a supervised, linear, interpretable compression followed by a nonlinear learner, with a Bayesian version using horseshoe priors on loadings and Gaussian process or Bayesian network priors on the link. Applications are deep factor models and deep portfolios in empirical asset pricing, where the signal to noise ratio is low and strong regularization and supervised reduction help. The chapter shows PLS with K components minimizes least squares over a Krylov subspace, so for a single response it coincides with K steps of conjugate gradient on the normal equations, which acts as early stopping regularization.

## From the literature

Partial least squares (Wold 1966), the Krylov subspace characterization of PLS and its equivalence to conjugate gradient, principal components regression, deep learning for characteristics sorted factor models (Feng, He, Polson and Xu), and deep portfolios (Heaton, Polson and Witte 2017). Deep PLS is from the authors' paper (Polson, Sokolov and Xu 2022).

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

deep partial least squares, deep PLS, partial least squares, PLS, principal components regression, supervised dimension reduction, Krylov subspace, conjugate gradient, factor model, deep factor model, deep portfolio, asset pricing, characteristics, horseshoe prior, projection pursuit

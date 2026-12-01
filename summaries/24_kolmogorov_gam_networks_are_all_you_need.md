# Chapter 24. Kolmogorov GAM Networks Are All You Need

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 24. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

This chapter studies Kolmogorov GAM networks (KGAM), an architecture built from the Kolmogorov superposition theorem and generalized additive models. The question is whether a fixed, target independent embedding of the inputs, followed by learned univariate outer functions, can replace a deep network or transformer for function approximation and look up tables. A KGAM embeds the input in Q coordinates built from shifts of a single smooth inner function with fixed mixing weights, then fits a spline additive model by penalized least squares, which is a ridge type convex problem with a closed form solution and a Gaussian posterior with Bayesian credible bands. The chapter reports numerical experiments: a two dimensional exponential target, the effect of the number of embedding coordinates Q (steady progress in two dimensions, slow progress in four), accuracy per parameter against two hidden layer ReLU networks, and Iris classification. It compares KGAMs with Kolmogorov Arnold networks and transformers, discusses effective degrees of freedom and smoothing parameter selection, and lists open questions about the best inner function and quasi random mixing weights.

## From the literature

Kolmogorov superposition theorem (Kolmogorov 1957, Arnold 1957), Kolmogorov Arnold networks (Liu and coauthors 2025), generalized additive models and penalized regression splines, and the approximation theory of deep ReLU networks (Schmidt Hieber 2021). The KGAM architecture itself is from the authors' paper (Polson and Sokolov 2025).

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

Kolmogorov GAM network, KGAM, Kolmogorov superposition, Kolmogorov Arnold network, KAN, generalized additive model, GAM, spline, penalized least squares, ridge regression, embedding, inner function, outer function, look up table, universal approximation, effective degrees of freedom

# Chapter 20. Independent Components and Latent Sources

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 20. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

Independent component analysis (ICA) is the cocktail party problem: several microphones record different mixtures x = A s of independent sources, and the goal is to recover the sources, up to order and scale, from the mixtures alone. The chapter explains why non Gaussianity identifies the sources (rotations of Gaussian sources are indistinguishable, and mixtures tend toward Gaussian), presents FastICA, a fixed point iteration maximizing an approximation to negentropy on whitened data, and gives the likelihood with source densities and the infomax algorithm. It then develops the Bayesian formulation, in which super Gaussian source priors such as Laplace and logistic are normal scale mixtures, so that Polya Gamma data augmentation, EM and Gibbs sampling apply. Deep and nonlinear ICA, identifiability through auxiliary variables and normalizing flows as nonlinear ICA models are discussed, together with the role of independent latent sources in sparse coding, factor models and sparse autoencoders for language models. No theorems are stated; the chapter is expository and describes the authors' Bayesian ICA paper.

## From the literature

Independent component analysis and the cocktail party problem. FastICA and negentropy (Hyvarinen 1999). Infomax maximum likelihood ICA with super Gaussian sources. Normal scale mixture representations (Andrews and Mallows 1974). Identifiability of nonlinear ICA with auxiliary variables. Normalizing flows as nonlinear ICA. Sparse coding and sparse autoencoders.

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

independent component analysis, ICA, blind source separation, cocktail party problem, FastICA, negentropy, kurtosis, whitening, infomax, super Gaussian, scale mixture, Polya Gamma augmentation, Bayesian ICA, nonlinear ICA, identifiability, latent sources, sparse coding, sparse autoencoder, normalizing flow

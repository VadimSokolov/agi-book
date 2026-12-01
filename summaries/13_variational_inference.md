# Chapter 13. Variational Inference

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 13. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

How can a posterior be approximated by optimization instead of sampling, and what is lost? The chapter defines variational inference as minimizing the Kullback Leibler divergence from a tractable family to the posterior, equivalently maximizing the evidence lower bound (ELBO), a lower bound on the log marginal likelihood. It contrasts the mode seeking reverse KL with the mass covering forward KL on a bimodal target and explains why variational inference underestimates posterior variance. It covers mean field families and coordinate ascent updates for conditionally conjugate models, and derives the Jaakkola Jordan updates for Bayesian logistic regression as the mean field algorithm for the Pólya Gamma augmented model. It presents stochastic and black box variational inference with the score function and reparameterization gradient estimators, the variational autoencoder with its amortized encoder (compared with generative Bayesian computation and prior fitted networks), and guidance on when variational inference is a poor choice, with alternatives such as MCMC, importance sampling and the weighted Bayesian bootstrap.

## From the literature

The ELBO decomposition and mean field coordinate ascent are standard. The quadratic bound for logistic regression (Jaakkola and Jordan 2000). The variational autoencoder (Kingma and Welling 2014). Variational and Pólya Gamma augmentation (Polson, Scott and Windle 2013) and the weighted Bayesian bootstrap (Newton, Polson and Xu 2021) are the authors' own and are used here as comparisons.

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

variational inference, VI, evidence lower bound, ELBO, Kullback Leibler divergence, reverse KL, forward KL, mode seeking, mass covering, mean field, coordinate ascent variational inference, CAVI, Jaakkola Jordan bound, Bayesian logistic regression, black box variational inference, stochastic variational inference, score function estimator, reparameterization trick, variational autoencoder, VAE, amortized inference, encoder, marginal likelihood, variance underestimation, expectation propagation

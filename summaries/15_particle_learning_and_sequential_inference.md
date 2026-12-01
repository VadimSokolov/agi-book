# Chapter 15. Particle Learning and Sequential Inference

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 15. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

How can beliefs about latent states and static parameters be updated online as data arrive, without refitting? The chapter sets up state space models and the filtering and learning problems, with the Kalman filter for linear Gaussian models, and presents the bootstrap particle filter (propagate, weight, resample) with its error of order one over the square root of N and effective sample size diagnostic. It explains parameter degeneracy when static parameters are carried in the particle cloud, and presents particle learning: resample before propagating with the predictive likelihood, propagate states from their exact conditional, update conditional sufficient statistics deterministically, and redraw the parameters from their conditional posterior. A proposition shows that resample then propagate targets the filtering distribution exactly for fixed parameters. The chapter covers smoothing by backward sampling, particle learning for mixtures and Dirichlet process models as online clustering, Gaussian process models for sequential design and Bayesian optimization, and a comparison with transformers and Kalman linear attention.

## From the literature

The bootstrap particle filter (Gordon, Salmond and Smith 1993). The auxiliary particle filter idea of resampling before propagating (Pitt and Shephard 1999). The Kalman filter. The authors' own: particle learning and smoothing (Carvalho, Johannes, Lopes and Polson 2010), particle learning for sequential Bayesian computation (Lopes, Carvalho, Johannes and Polson 2011), for mixtures (Carvalho, Lopes, Polson and Taddy 2010), and for Gaussian process design and optimization (Gramacy and Polson 2011).

## New results

<!-- results:begin -->
- [Exactness of resample then propagate in particle learning](../RESULTS.md#particle_learning_exact_resample_propagate) (Proposition 15.1, page 122; proved): For fixed parameters, resampling states with the predictive likelihood and then propagating from the exact conditional gives a draw from the next filtering distribution. First stated in Carvalho, Johannes, Lopes and Polson (2010), Particle learning and smoothing, Statistical Science 25(1).
<!-- results:end -->

## Key terms

particle learning, particle filter, sequential Monte Carlo, SMC, bootstrap filter, auxiliary particle filter, state space model, hidden Markov model, Kalman filter, filtering, smoothing, sequential Bayesian learning, online learning, sufficient statistics, parameter degeneracy, resampling, effective sample size, predictive likelihood, Dirichlet process mixture, online clustering, sequential design, Gaussian process, Kalman linear attention, in context learning

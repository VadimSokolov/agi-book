# Chapter 17. Generative Bayesian Computation

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 17. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

Generative Bayesian computation (GBC) asks how the generative approach of modern AI can do Bayesian inference: instead of evaluating or sampling a posterior density by MCMC, learn a deterministic map theta = G(y, u) from data and uniform noise to posterior draws, so that sampling a new data set costs one forward pass. For a scalar parameter the ideal generator is the posterior quantile function (inverse distribution function), which is learned by a quantile network trained on simulations from the joint model p(theta) p(y | theta) with the check loss (pinball loss, quantile regression loss) and a uniformly drawn quantile level tau as an input. No likelihood is evaluated, the trained network is an amortized posterior, and vector parameters are handled by a triangular Knothe Rosenblatt transport built from the chain rule. The chapter proves that the quantile generator has the posterior law and that the check loss identifies it, then compares GBC with approximate Bayesian computation (ABC) on a Poisson rate, tests it on a normal mean, and shows with calibration checks and a bimodal prior that marginal calibration is necessary but not sufficient. It also reads language models and diffusion models as noise to data maps, and discusses simulation based calibration and extrapolation limits.

## From the literature

Inverse distribution function sampling and the generalized inverse (probability integral transform). The check loss and quantile regression (Koenker and Bassett 1978). Implicit quantile networks from distributional reinforcement learning (Dabney et al. 2018). Approximation theory for deep ReLU quantile regression (Padilla et al. 2022). The Knothe Rosenblatt rearrangement as a triangular transport map. Approximate Bayesian computation as the rejection baseline. Simulation based calibration (Talts et al. 2018).

## New results

<!-- results:begin -->
- [The check loss identifies the posterior quantile generator](../RESULTS.md#check_loss_identifies_posterior_quantile_generator) (Proposition 17.2, page 137; proved): Among all functions of the data and a uniformly drawn quantile level, the expected check loss is minimized by the posterior quantile function, so with unlimited simulations and a flexible enough network the trained map generates exact posterior draws. First stated in Polson and Sokolov (2025), Generative AI for Bayesian computation, Entropy 27.
<!-- results:end -->

## Key terms

generative Bayesian computation, GBC, quantile network, check loss, pinball loss, quantile regression, inverse CDF sampling, amortized inference, amortized posterior, simulation based inference, likelihood free inference, approximate Bayesian computation, ABC, simulation based calibration, marginal calibration, Knothe Rosenblatt map, triangular transport, neural posterior estimation, implicit quantile network

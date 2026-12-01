# Chapter 19. Diffusion Models and Score Matching

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 19. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

Diffusion models generate images, audio and molecules by adding Gaussian noise to data until nothing but noise remains and learning to reverse the process. The chapter explains them as Bayesian estimation. The variance preserving forward stochastic differential equation noises the data, Tweedie's formula says the posterior mean of the clean signal given a noisy observation equals the observation plus the noise variance times the score of the noisy density, and so denoising and score estimation are the same problem. Denoising score matching trains a network to estimate the score, equivalently to predict the added noise as in denoising diffusion probabilistic models (DDPM). Anderson's time reversal gives a reverse time stochastic differential equation with drift corrected by the score, and a deterministic probability flow ordinary differential equation with the same marginals gives a continuous normalizing flow. Flow matching and consistency models, conditional generation by classifier guidance and classifier free guidance (Bayes' rule in score form), and posterior sampling for inverse problems are described. Exact score fields for a Gaussian mixture illustrate the ideas, and the chapter reads diffusion as empirical Bayes at large scale. No new theorems are stated.

## From the literature

Tweedie's formula and empirical Bayes denoising (Efron 2011). Denoising score matching (Vincent 2011). Denoising diffusion probabilistic models (Ho et al. 2020). Score based generative modeling with stochastic differential equations and the probability flow ODE (Song et al. 2021). Time reversal of a diffusion (Anderson 1982). Classifier guidance and classifier free guidance as score decompositions. Flow matching and consistency models.

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

diffusion model, score matching, denoising score matching, score function, Tweedie's formula, empirical Bayes, DDPM, reverse time SDE, probability flow ODE, continuous normalizing flow, flow matching, consistency model, classifier guidance, classifier free guidance, variance preserving process, Ornstein Uhlenbeck, inverse problems, conditional generation

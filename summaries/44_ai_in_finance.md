# Chapter 44. AI in Finance

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 44. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

How should the tools of Bayesian learning and deep learning be used for investment decisions when signals are weak, data are nonstationary and exploiting a pattern removes it? The chapter treats mean variance portfolio choice and the efficient frontier, and shows by simulation that optimizing with sample estimates is optimistic because the optimizer exploits estimation error, while Bayesian shrinkage of means and covariances, or the predictive distribution of returns, gives more modest and more honest frontiers. It studies Kelly betting and the growth of wealth, with simulated paths at half, full, double and triple Kelly, and shows that for an even money bet with an estimated win probability the Bayesian Kelly fraction is twice the posterior mean minus one (floored at zero), which explains fractional Kelly. It describes deep portfolio theory with autoencoders and deep networks on firm characteristics, evaluated by out of sample decile portfolios, on a simulated example with an interaction effect. It reviews Bayesian stochastic volatility, jumps and high frequency models, and argues that the goal is a decision under uncertainty with heavy tails, not a point forecast. No theorems are stated; the evidence is simulation.

## From the literature

Markowitz mean variance portfolio theory and the efficient frontier (Markowitz 1952). The Kelly criterion for growth optimal betting (Kelly 1956). Bayesian analysis of stochastic volatility models by MCMC (Jacquier, Polson and Rossi 1994). The impact of jumps in volatility and returns (Eraker, Johannes and Polson 2003). Deep portfolios built from autoencoders (Heaton, Polson and Witte 2017). Deep learning in characteristics sorted factor models (Feng, He, Polson and Xu 2024). Deep learning for high frequency trading and the order book (Dixon, Polson and Sokolov 2019). Some of these are the authors' own papers and are cited, not new in this book.

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

AI in finance, portfolio choice, Markowitz efficient frontier, estimation risk, Bayesian shrinkage, predictive distribution, Kelly criterion, fractional Kelly, deep portfolio theory, autoencoder, characteristic sorted factors, decile portfolios, stochastic volatility, jumps, high frequency trading, expected utility, generative Bayesian computation

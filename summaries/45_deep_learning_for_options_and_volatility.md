# Chapter 45. Deep Learning for Options and Volatility

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 45. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

How can deep learning be used to price options, fit implied volatility surfaces and generate market scenarios, and how does this connect to the statistical view of volatility as a latent state? The chapter explains why constant volatility in the Black Scholes model cannot produce the observed smiles and skews, and simulates a Heston type stochastic volatility model with Monte Carlo pricing and inversion to implied volatility for three correlations between returns and volatility. It fits a random feature ReLU network by ridge regression to the Black Scholes price as a function of moneyness, maturity and volatility, with a test error of about four basis points of spot, and discusses the use of such pricers for fast calibration of stochastic and rough volatility models. It states two cautions: a network is only as good as its training region, and it can violate no arbitrage conditions (monotonicity and convexity in strike, calendar constraints) unless they are built in or penalized. It compares realized volatility from five minute returns with an exponentially weighted filter, mentions volatility estimation from price exit times using Wald's identity, and proposes generative Bayesian computation and diffusion models for joint scenarios of prices and volatility surfaces used in expected utility decisions. No theorems are stated; the evidence is simulation.

## From the literature

The Black Scholes option pricing model and the notion of implied volatility (Black and Scholes 1973). Stochastic volatility and the Heston model (Heston 1993). Bayesian stochastic volatility (Jacquier, Polson and Rossi 1994). Jumps in volatility and returns (Eraker, Johannes and Polson 2003). Realized volatility from high frequency returns and the RiskMetrics exponentially weighted filter. Deep portfolios (Heaton, Polson and Witte 2017). Wald's identity for exit times.

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

option pricing, implied volatility, volatility smile, volatility skew, Black Scholes, Heston model, stochastic volatility, rough volatility, neural network pricer, random feature network, no arbitrage constraints, realized volatility, RiskMetrics, exit times, Wald identity, generative scenarios, quantile network, diffusion model

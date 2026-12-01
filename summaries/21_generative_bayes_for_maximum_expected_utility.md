# Chapter 21. Generative Bayes for Maximum Expected Utility

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 21. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

The purpose of a posterior is to make decisions. This chapter shows how a generator theta = G(y, u) from generative Bayesian computation turns into a Bayes action: the expected utility of an action is a Monte Carlo average of the utility over generated draws, and the action maximizing it is the maximum expected utility (MEU) decision. The approach has three ingredients, a quantile network producing posterior or predictive draws, a Monte Carlo average of utilities, and a learned map from data to actions, so that the decision rule is amortized like the posterior. Utility itself can be treated as a random variable whose quantiles are learned, which gives risk measures. Worked examples are portfolio choice with exponential utility and heavy tailed returns, where the Bayes rule is the posterior mean divided by risk aversion times the predictive variance in the normal model, and the newsvendor problem, where the optimal order is the critical quantile of predictive demand. The chapter states the general principle that a convex piecewise linear loss with one kink gives a quantile as Bayes action, discusses sequential decisions and dynamic programming over posteriors, and argues for optimizing decisions and not prediction accuracy.

## From the literature

Bayes action and maximum expected utility (decision theory). Exponential utility and the mean variance allocation rule for a normal return. Newsvendor critical fractile solution c_u over (c_u plus c_o) as a quantile of demand. Simulation based approaches to Bayesian decisions (Muller 1999, Jacquier, Johannes and Polson 2009). Dynamic programming over posterior states.

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

maximum expected utility, MEU, Bayes action, Bayes decision rule, expected utility, generative Bayesian computation, quantile network, amortized decision, portfolio choice, exponential utility, risk aversion, newsvendor, critical fractile, asymmetric loss, quantile loss, sequential decisions, risk measures, utility distribution

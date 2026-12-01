# Chapter 29. Prior Fitted Networks and Amortized Bayes

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 29. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

This chapter presents prior fitted networks (PFNs) and TabPFN as amortized Bayesian inference. A PFN is a transformer trained on synthetic tasks drawn from a prior, scored by log loss on a held out query. Minimizing expected log loss over tasks gives the posterior predictive of the Bayesian model that generated the tasks, since the loss is an expected Kullback Leibler divergence plus a constant. After training, inference on a new data set is one forward pass, with no MCMC and no tuning. TabPFN uses a prior over structural causal models for tabular data. The chapter summarizes the authors' analysis of TabPFN: attention across samples is a learned kernel smoother, and the connection to generative Bayesian computation and particle learning. It compares exact Gaussian process posterior prediction with simpler in context rules as the context grows, and discusses amortization, its limits, and what PFNs imply for Bayesian practice, where the work moves from designing samplers to designing priors over data generating processes.

## From the literature

Transformers trained on a prior approximate the posterior predictive (Muller and coauthors 2022), TabPFN for tabular data (Hollmann and coauthors 2025), Gaussian process regression, amortized inference, and the fact that log loss is minimized by the true predictive distribution. The kernel smoother analysis of TabPFN is in the authors' paper (Polson and Sokolov 2026).

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

prior fitted network, PFN, TabPFN, amortized Bayes, amortized inference, posterior predictive, in context learning, synthetic prior, structural causal model, tabular data, Gaussian process, log loss, Kullback Leibler divergence, generative Bayesian computation, kernel smoother

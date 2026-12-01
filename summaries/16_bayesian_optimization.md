# Chapter 16. Bayesian Optimization

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 16. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

How should one optimize a function that is expensive to evaluate, has no gradients and may be noisy? The chapter presents Bayesian optimization: place a prior, usually a Gaussian process, on the objective, update the posterior after each evaluation, and choose the next point by maximizing an acquisition function that trades exploitation against exploration. It gives expected improvement in closed form under a Gaussian posterior and shows that it is the expected utility of the myopic Bayes action for the choice of experiment, and covers the upper confidence bound with sublinear regret guarantees for suitable schedules, Thompson sampling, and entropy search. A one dimensional example compares expected improvement, UCB and random search on simple regret. Applications include hyperparameter tuning, chess engine tuning, self driving laboratories and AutoML, and sequential Bayesian optimization with particle learning. Limits are discussed: roughly twenty dimensions, noise, batch evaluation, multi fidelity methods, and local or low dimensional surrogates.

## From the literature

Expected improvement (popularized by Jones, Schonlau and Welch 1998). The upper confidence bound and its regret analysis from the bandit literature (Auer, Cesa Bianchi and Fischer 2002). Thompson sampling (Thompson 1933). Gaussian process surrogates. Sequential design with particle learning (Gramacy and Polson 2011) is the authors' own.

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

Bayesian optimization, black box optimization, expensive function, Gaussian process surrogate, acquisition function, expected improvement, EI, upper confidence bound, UCB, Thompson sampling, entropy search, simple regret, exploration exploitation, hyperparameter tuning, AutoML, self driving laboratory, batch Bayesian optimization, multi fidelity, high dimensional Bayesian optimization, sequential design, particle learning, bandits

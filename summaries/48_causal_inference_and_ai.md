# Chapter 48. Causal Inference and AI

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 48. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

Why does a model that predicts well fail to guide decisions, and how can flexible machine learning be used to estimate causal effects? The chapter starts from confounded treatment assignment (sicker patients treated more aggressively) and introduces potential outcomes, the average treatment effect, unconfoundedness and overlap, under which the effect is the expected difference of the two outcome regressions, and the propensity score. A simulation with 2000 units and heterogeneous effect compares the naive difference in means (badly biased), regression adjustment and inverse probability weighting. It describes doubly robust estimators and double machine learning with sample splitting. It then gives the Bayesian approach: impute missing potential outcomes under flexible priors (Gaussian processes, BART, shrinkage neural networks), recover the conditional effect with credible bands that widen where overlap is weak, use separate priors for prognostic and treatment effect functions, and include the propensity score as a covariate. It ends with causality inside AI systems: recommender experiments, bandits, off policy evaluation, interpretability by counterfactuals, and the validation of physical laws as causal statements. No theorems are stated; it points to the authors' book on Bayesian causality.

## From the literature

Potential outcomes and causal inference as missing data (Rubin 1974). The propensity score (Rosenbaum and Rubin 1983). Bayesian nonparametric modeling for causal inference with BART (Hill 2011). Bayesian causal forests and regularization induced confounding (Hahn, Murray and Carvalho 2020). Doubly robust estimation and double machine learning. Inverse probability weighting.

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

causal inference, potential outcomes, Rubin causal model, average treatment effect, conditional average treatment effect, unconfoundedness, overlap, propensity score, inverse probability weighting, regression adjustment, doubly robust, augmented IPW, double machine learning, Bayesian causal inference, BART, Bayesian causal forests, regularization induced confounding, off policy evaluation, counterfactual

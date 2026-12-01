# Chapter 34. Interpretability: ICE Curves and Shapley Values

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 34. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

This chapter describes model agnostic interpretability for fitted models: partial dependence plots, individual conditional expectation (ICE) curves and Shapley values (SHAP), and ties each to a statistical idea. The partial dependence function averages the fitted model over the other features, and ICE curves show the response for each observation, revealing interactions and heterogeneity that the average hides. Shapley values come from cooperative game theory: the attribution of a feature is its average marginal contribution over all orders of joining, the unique rule satisfying efficiency, symmetry, additivity and the null player property. Applied to prediction, the value function is an expected prediction given a subset of features. The chapter computes exact Shapley values by enumeration, notes exponential cost, and lists approximations: sampling, tree algorithms and kernel SHAP. A Bayesian perspective computes explanations for each posterior draw to give credible bands, and treats the background distribution as a prior. Interpretability tools act as verifiers with known error rates.

## From the literature

Partial dependence and ICE curves (Goldstein, Kapelner, Bleich and Pitkin 2015), the Shapley value (Shapley 1953), and SHAP and kernel SHAP for explaining predictions (Lundberg and Lee 2017). The note on independent component estimation (ICE) refers to the authors' work with Datta (2024), a different subject.

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

interpretability, explainable AI, XAI, partial dependence plot, PDP, individual conditional expectation, ICE curve, Shapley value, SHAP, kernel SHAP, cooperative game, feature attribution, model agnostic explanation, black box, background distribution, credible bands for explanations

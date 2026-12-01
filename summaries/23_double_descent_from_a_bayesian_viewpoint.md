# Chapter 23. Double Descent from a Bayesian Viewpoint

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 23. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

Double descent is the observation that test error spikes at the interpolation threshold, where the number of parameters p equals the number of training points n, and then falls again in the overparameterized regime. The chapter reproduces it with random ReLU features and minimum norm least squares, states the asymptotic excess risk in the proportional limit p/n tending to gamma for isotropic features (Hastie, Montanari, Rosset and Tibshirani), and gives a Bayesian reading. The peak is a symptom of too little regularization: the posterior mean under a Gaussian prior is ridge regression, the optimal penalty sigma squared p over r squared is the Bayes rule for every design and aspect ratio, and least squares has risk sigma squared p over (n minus p minus 1) through an inverse Wishart mean. The Dickey Savage density ratio shows that the Bayes factor still favors smaller models when extra features carry no signal, so Occam's razor survives, and global local shrinkage priors such as the horseshoe adapt to an effective dimension. Implicit regularization by stochastic gradient descent, early stopping and weight decay, and epoch wise and sample wise double descent are discussed.

## From the literature

Double descent named by Belkin et al. 2019. Asymptotic risk of minimum norm least squares in the proportional limit (Hastie et al. 2022). Ridge regression as the posterior mean under a Gaussian prior. Inverse Wishart mean of the inverse sample covariance. Dickey Savage density ratio for nested Bayes factors. Horseshoe prior (Carvalho, Polson and Scott 2010). Implicit regularization of gradient descent toward the minimum norm solution.

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

double descent, interpolation threshold, minimum norm least squares, ridge regression, optimal ridge penalty, Bayes risk, random features, overparameterization, benign overfitting, bias variance tradeoff, inverse Wishart, Dickey Savage density ratio, Bayes factor, Occam's razor, horseshoe prior, implicit regularization, early stopping, weight decay, epoch wise double descent, sample wise double descent

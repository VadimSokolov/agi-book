# Chapter 10. Fast Compute: Scale Mixture EM

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 10. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

Can the learning rate be eliminated from optimization for losses that have a scale mixture or variance mean mixture representation? The chapter presents scale mixture EM (SM EM) for penalized losses, where the E step supplies per observation weights from the derivatives of the loss and per parameter weights from the penalty, and the M step is a weighted ridge regression with no step size. For logistic loss the observation weight is the Pólya Gamma mean tanh(z/2)/(2z). It proves that SM EM for ridge penalized logistic regression is a majorize minimize algorithm that never increases the objective, using the Jaakkola Jordan quadratic bound, and explains why its curvature is smaller than the global bound of gradient descent. Nesterov extrapolation, with a safeguard, accelerates it on ill conditioned problems. Experiments compare it with Adam over a learning rate grid for p up to 400, show regularization paths with shared sufficient statistics, and a robust Student t regression example. It unifies iteratively reweighted least squares, lasso and horseshoe EM, Huber and quantile regression, and discusses extension to deep networks through the last layer.

## From the literature

The EM algorithm (Dempster, Laird and Rubin 1977). The quadratic bound for the logistic function (Jaakkola and Jordan 2000). Nesterov acceleration (Nesterov 1983). Variance mean mixtures (Polson and Scott 2013) and mixture duality (Polson and Scott 2016). Adam (Kingma and Ba 2015) as the baseline. Majorize minimize convergence is standard. SM EM itself is from the authors' paper (Polson and Sokolov 2026).

## New results

<!-- results:begin -->
- [Monotone descent of scale mixture EM for ridge logistic regression](../RESULTS.md#smem_monotone_descent) (Proposition 10.2, page 84; proved): Each scale mixture EM step for ridge penalized logistic regression is a weighted ridge solve that never increases the objective. First stated in Polson and Sokolov (2026), Fast compute for ML optimization, arXiv:2602.14280.
<!-- results:end -->

## Key terms

scale mixture EM, SM EM, learning rate free optimization, adaptive step size, Adam, AdamW, weighted ridge regression, iteratively reweighted least squares, IRLS, majorize minimize, MM algorithm, monotone descent, Jaakkola Jordan bound, quadratic majorizer, Pólya Gamma mean, Nesterov extrapolation, ill conditioned problems, regularization path, warm start, sufficient statistics, Student t regression, robust regression, Huber, lasso EM, horseshoe EM, logistic regression, variance mean mixture

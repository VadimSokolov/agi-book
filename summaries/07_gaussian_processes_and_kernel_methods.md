# Chapter 7. Gaussian Processes and Kernel Methods

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 7. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

Chapter 7 presents Gaussian processes as priors placed directly on functions, specified by a mean and a covariance kernel, so that function values at any finite set of inputs are jointly normal. It covers valid kernels and their closure under sums and products, the squared exponential, Matern and periodic families, and the kernel matrix as a smoother. Posterior prediction gives a Gaussian posterior with mean K_* (K + sigma squared I) inverse y and an explicit covariance, a linear smoother whose weights adapt to the design. Kernel hyperparameters such as the length scale are learned by type II maximum likelihood or by the log marginal likelihood, in which a data fit term and a log determinant complexity penalty trade off. Mercer's theorem links kernels to feature maps and the kernel trick, with support vector machines and kernel ridge regression. The chapter shows that wide one hidden layer networks converge to Gaussian processes (Neal 1996), describes Gaussian processes as surrogate models in Bayesian optimization and other AI systems, and discusses computation with the Cholesky factor at cubic cost and sparse, inducing point and random feature approximations. No labeled theorem appears and no results are catalogued.

## From the literature

Gaussian process regression and the marginal likelihood (standard treatment in Rasmussen and Williams 2006). Mercer's theorem and the kernel trick. Infinite width neural networks as Gaussian processes (Neal 1996). Kernel ridge regression and support vector machines. Particle learning for Gaussian process sequential design (Gramacy and Polson 2011). Random Fourier feature approximations.

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

Gaussian process, GP regression, kernel, covariance function, squared exponential kernel, Matern, length scale, kernel matrix, posterior prediction, posterior variance, type II maximum likelihood, empirical Bayes, log marginal likelihood, Mercer's theorem, feature map, kernel trick, support vector machine, kernel ridge regression, neural network Gaussian process, infinite width limit, Bayesian optimization, Cholesky factorization, inducing points, random Fourier features, surrogate model

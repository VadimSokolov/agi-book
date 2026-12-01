# Chapter 5. Deep Learning: A Bayesian Perspective

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 5. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

Chapter 5 reads deep learning as Bayesian hierarchical modeling. A network of L layers is a composition of semi affine maps with elementwise activations, and a loss with a penalty is a maximum a posteriori estimate under a prior: weight decay is a Gaussian prior, an l1 penalty a Laplace prior, early stopping a form of shrinkage toward initialization. The chapter covers ReLU and other activation functions, how depth improves fit on a one dimensional regression, training dynamics with stochastic gradient descent and momentum on nonconvex objectives, dropout as a data dependent ridge penalty and as a spike and slab type prior, deep ensembles as posterior predictive averaging, and the Polson and Rockova result that a Bayesian sparse ReLU network with a spike and slab prior attains the minimax posterior concentration rate n to the minus alpha over 2 alpha plus d up to a logarithmic factor, adaptively in the smoothness alpha. A dictionary matches deep learning terms with statistical ones (batch normalization, softmax, cross entropy, attention as kernel smoothing, mixture of experts), following the merging of the two cultures. The concentration result is stated in prose without a labeled theorem, so no results are catalogued.

## From the literature

Maximum a posteriori estimation as penalized likelihood. Dropout (Srivastava and colleagues 2014) and Monte Carlo dropout as approximate Bayesian inference (Gal and Ghahramani 2016). Minimax rates for nonparametric regression and sparse deep network rates (Schmidt Hieber). Stochastic gradient descent with momentum. Deep ensembles. The Bernoulli dropout identity for linear regression. Authors' own related work: Polson and Sokolov (2017) on a Bayesian view of deep learning, Polson and Rockova (2018) on posterior concentration, Bhadra and colleagues (2021) on merging deep and statistical learning.

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

deep learning, Bayesian deep learning, hierarchical model, semi affine map, activation function, ReLU, GELU, depth, stochastic gradient descent, momentum, maximum a posteriori, weight decay, early stopping, dropout, spike and slab prior, ridge regression, deep ensemble, posterior concentration, minimax rate, sparse neural network, two cultures, deep learning as statistics, batch normalization, softmax, Monte Carlo dropout, uncertainty quantification

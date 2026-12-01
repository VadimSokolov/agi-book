# Chapter 9. Data Augmentation and Pólya Gamma Variables

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 9. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

How can hard likelihoods, such as the logistic, hinge and check (quantile) losses, be turned into conditionally Gaussian models so that exact Gibbs samplers, EM algorithms and variational updates need no tuning? The chapter presents data augmentation through variance mean mixtures of normals (scale mixtures as the special case), the pseudo likelihood representation of the support vector machine hinge loss, and the Pólya Gamma distribution for logistic and binomial regression. It defines PG(b,c) as an infinite sum of gamma variables, proves the Laplace transform of PG(b,0) via the Weierstrass product of the hyperbolic cosine, and proves the Pólya Gamma identity with the tilted PG(b,c) conditional and its mean tanh(c/2) b/(2c). It gives the Pólya Gamma Gibbs sampler for logistic regression, compares its effective sample size with random walk Metropolis, discusses uniform ergodicity, negative binomial and multinomial extensions, a Bayesian last layer for deep networks, and shows that one augmentation yields a sampler, an EM optimizer and the Jaakkola Jordan variational algorithm.

## From the literature

The EM algorithm and data augmentation (Dempster, Laird and Rubin 1977; Tanner and Wong). Variance mean mixtures (Polson and Scott 2013) and the Bayesian SVM (Polson and Scott 2011). The Pólya Gamma identity, the PG sampler and its Gibbs sampler for logistic models (Polson, Scott and Windle 2013), with sampling methods for general shape (Windle, Polson and Scott 2014). Uniform ergodicity of the PG Gibbs sampler (Choi and Hobert 2013). The Weierstrass product for the hyperbolic cosine. The variance mean mixture, SVM and Pólya Gamma augmentations are from the authors' papers; the two Pólya Gamma theorems are catalogued under New results.

## New results

<!-- results:begin -->
- [Laplace transform of the Pólya Gamma distribution](../RESULTS.md#polya_gamma_laplace_transform) (Theorem 9.2, page 75; proved): The Pólya Gamma variable with shape b and no tilting has Laplace transform equal to an inverse power of the hyperbolic cosine. First stated in Polson, Scott and Windle (2013), Bayesian inference for logistic models using Pólya Gamma latent variables, Journal of the American Statistical Association 108(504).
- [Pólya Gamma identity for logistic and binomial likelihoods](../RESULTS.md#polya_gamma_identity) (Theorem 9.3, page 75; proved): A binomial likelihood in the log odds is a mixture of Gaussian kernels over a Pólya Gamma variable, and the mixing variable has a Pólya Gamma conditional law with an explicit mean. First stated in Polson, Scott and Windle (2013), Bayesian inference for logistic models using Pólya Gamma latent variables, Journal of the American Statistical Association 108(504).
<!-- results:end -->

## Key terms

data augmentation, latent variables, variance mean mixture, scale mixture of normals, Pólya Gamma, Polya Gamma, PG distribution, logistic regression, binomial likelihood, negative binomial regression, multinomial logit, Gibbs sampler, EM algorithm, Bayesian support vector machine, hinge loss, check loss, quantile regression, Laplace transform, hyperbolic cosine, exponential tilting, Devroye, uniform ergodicity, effective sample size, Bayesian last layer, Jaakkola Jordan bound, softmax, label smoothing

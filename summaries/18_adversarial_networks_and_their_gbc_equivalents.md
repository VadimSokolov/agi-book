# Chapter 18. Adversarial Networks and Their GBC Equivalents

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 18. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

This chapter sets generative adversarial networks (GAN) beside generative Bayesian computation (GBC) and asks what each component of an adversarial architecture does and which GBC component does the same job. It covers the original GAN with its minimax game, the conditional GAN used for posterior sampling, the Wasserstein GAN with Kantorovich Rubinstein duality and gradient penalty, the adversarial autoencoder (AE GAN) and the variational autoencoder GAN (VAE GAN), and compares them with a summary network plus quantile network trained by the check loss. The results are the noise outsourcing lemma, the optimal discriminator and Jensen Shannon divergence, the one dimensional Wasserstein distance as an integral of quantile differences, the minimizer of the check loss as the posterior quantile function, the identity between the integrated check loss and half the continuous ranked probability score (CRPS, a proper scoring rule), and Parzen closure rules showing that monotone networks with nonnegative weights are quantile functions. A dictionary table maps adversary to proper score, encoder to sufficient summary and latent matching to the probability integral transform. An experiment on a bimodal posterior compares accuracy, seed stability and simulation based calibration of GBC and a conditional GAN.

## From the literature

Noise outsourcing (Kallenberg 2002). Generative adversarial networks (Goodfellow et al. 2014) and the optimal discriminator. Conditional GANs (Mirza and Osindero 2014). Wasserstein GAN (Arjovsky et al. 2017) with the gradient penalty (Gulrajani et al. 2017). Adversarial autoencoders (Makhzani et al. 2015), the alpha GAN (Rosca et al. 2017), bidirectional GAN and adversarially learned inference (Donahue et al. 2017, Dumoulin et al. 2017), VAE GAN (Larsen et al. 2016), variational autoencoder (Kingma and Welling 2014). Quantile approach to modeling, the quantile density and the closure of quantile functions under monotone transformation and nonnegative combination (Parzen 1979). Proper scoring rules and the kernel form of the CRPS (Gneiting and Raftery 2007). One dimensional Wasserstein distance by comonotone coupling. Simulation based calibration (Talts et al. 2018).

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

generative adversarial network, GAN, conditional GAN, Wasserstein GAN, WGAN, discriminator, critic, Jensen Shannon divergence, Kantorovich Rubinstein duality, adversarial autoencoder, VAE GAN, noise outsourcing, quantile network, check loss, CRPS, continuous ranked probability score, proper scoring rule, Cramer distance, energy distance, Parzen quantile density, mode collapse, simulation based calibration, Wasserstein distance, density quantile function

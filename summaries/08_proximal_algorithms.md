# Chapter 8. Proximal Algorithms

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 8. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

How can a composite objective, a smooth negative log likelihood plus a nonsmooth convex penalty or constraint, be minimized when gradient descent fails at the kinks that produce sparsity? The chapter develops proximal algorithms: the proximal operator as a generalized projection and a MAP denoiser, a catalogue of closed form operators (ridge shrinkage, lasso soft thresholding, hard thresholding for the l0 penalty, group lasso, nuclear norm, total variation), the proximal gradient method (ISTA for the lasso), Nesterov acceleration (FISTA), the Moreau envelope and its link to the Huber function, and the alternating direction method of multipliers (ADMM) with a total variation denoising example. It connects proximal methods to majorization minimization and the EM algorithm through the duality between scale mixture priors and penalties, to proximal Langevin sampling, and to deep learning practice (decoupled weight decay in AdamW, magnitude pruning, gradient clipping). It states the standard convergence rates: O(1/k) for proximal gradient, O(1/k^2) for FISTA, and linear rates under strong convexity with the condition number replaced by its square root under acceleration.

## From the literature

The proximal gradient method and ISTA with the O(1/k) rate. FISTA and its O(1/k^2) rate (Beck and Teboulle 2009), built on Nesterov's acceleration (Nesterov 1983). The Moreau envelope and its Huber function example. ADMM (Boyd and colleagues 2011). Majorization minimization and the EM algorithm (Dempster, Laird and Rubin 1977). The survey of proximal methods for statisticians (Polson, Scott and Willard 2015) and the penalty mixture duality (Polson and Scott 2016) are the authors' own.

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

proximal operator, proximal algorithm, proximal gradient, ISTA, FISTA, iterative shrinkage thresholding, Nesterov acceleration, momentum, Moreau envelope, Moreau Yosida regularization, Huber loss, soft thresholding, hard thresholding, lasso, group lasso, nuclear norm, total variation denoising, ADMM, alternating direction method of multipliers, composite optimization, majorization minimization, MM, EM algorithm, MAP denoiser, convex conjugate, proximal Langevin, AdamW weight decay, pruning, condition number, convergence rate

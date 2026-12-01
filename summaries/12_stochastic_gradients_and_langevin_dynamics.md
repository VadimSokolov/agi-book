# Chapter 12. Stochastic Gradients and Langevin Dynamics

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 12. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

How are large models trained with noisy gradients, and what does stochastic gradient descent have to do with Bayesian posterior sampling? The chapter covers stochastic approximation (Robbins and Monro), minibatch SGD and its O(1/sqrt t) and O(1/t) rates for convex problems, heavy ball momentum with the contraction factor (sqrt kappa minus 1)/(sqrt kappa plus 1) on quadratics, adaptive methods (Adam with bias corrected moments, AdamW as a proximal step for ridge), and learning rate schedules (step decay, cosine, warmup). It then treats constant step SGD near a minimum as an Ornstein Uhlenbeck process whose stationary covariance solves a Lyapunov equation, giving the approximate Bayesian reading of Mandt and colleagues and an argument for flat minima. Langevin dynamics, the unadjusted Langevin algorithm, stochastic gradient Langevin dynamics (SGLD), underdamped Langevin dynamics and Hamiltonian Monte Carlo are presented, with practical comparisons, and the edge of stability phenomenon is discussed.

## From the literature

Stochastic approximation (Robbins and Monro 1951). Heavy ball momentum (Polyak 1964). Adam (Kingma and Ba 2015) and cosine schedules (Loshchilov and Hutter 2017). SGD as approximate Bayesian inference (Mandt, Hoffman and Blei 2017). Stochastic gradient Langevin dynamics (Welling and Teh 2011). The Langevin diffusion and the unadjusted Langevin algorithm are classical. The edge of stability is an empirical finding reported in the recent literature.

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

stochastic gradient descent, SGD, stochastic approximation, Robbins Monro, minibatch, learning rate schedule, cosine decay, warmup, momentum, heavy ball, Adam, AdamW, adaptive methods, preconditioning, condition number, Ornstein Uhlenbeck, stationary distribution, Lyapunov equation, approximate Bayesian inference, flat minima, Langevin dynamics, unadjusted Langevin algorithm, SGLD, stochastic gradient Langevin dynamics, underdamped Langevin, Hamiltonian Monte Carlo, edge of stability, effective temperature, batch size

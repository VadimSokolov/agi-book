# Chapter 11. Optimization by Simulation

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 11. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

How can a sampler be used as an optimizer, and how can both the integral and the optimization in a Bayes decision be done by simulation? The chapter starts from the Boltzmann distribution at inverse temperature lambda, whose mass concentrates on the global maximizers as lambda grows, and Pincus's closed form for the maximizer as a limit of means. It covers simulated annealing (Metropolis chain with an increasing lambda, logarithmic cooling guarantees for finite spaces, geometric schedules in practice, the Rastrigin example), slice sampling and its use for optimization with only function comparisons, maximum expected utility by augmented MCMC with J replicated parameters whose decision marginal is proportional to expected utility to the power J, MCMC maximum likelihood for latent state models, and stochastic programming with recourse. It ends by reading stochastic gradient descent with a finite learning rate as a sampler at an effective temperature, so that annealing the learning rate is annealing the temperature.

## From the literature

Optimization as a limit of Boltzmann means (Pincus 1968). Simulated annealing (Kirkpatrick, Gelatt and Vecchi 1983) with convergence theory for Gibbs and Metropolis annealing (Geman and Geman 1984; Hajek 1988). Slice sampling (Neal 2003). Simulation based Bayesian design (Muller 1999). The authors' own methods are slice optimization (Birge and Polson 2012), maximum expected utility by MCMC (Jacquier, Johannes and Polson 2009), MCMC maximum likelihood (Jacquier, Johannes and Polson 2007) and augmented MCMC for stochastic programs (Ekin, Polson and Soyer 2014).

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

Boltzmann distribution, Gibbs distribution, inverse temperature, simulated annealing, Metropolis, cooling schedule, global optimization, Pincus theorem, slice sampling, slice variables, optimization by simulation, maximum expected utility, MEU, augmented MCMC, replicated parameters, simulation based design, MCMC maximum likelihood, latent state models, stochastic programming, recourse, Rastrigin function, effective temperature, SGD as sampler

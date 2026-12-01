# Chapter 14. Vertical Likelihood, Counting and Random Polynomial Time

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 14. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

How can the marginal likelihood, a partition function or a count be computed when the integrand lives on a tiny part of a huge space? The chapter presents the vertical representation of Polson and Scott: the evidence is the integral over likelihood levels of the prior mass X(lambda) above each level, a one dimensional integral that is also the integral of the generalized inverse likelihood over prior mass, which is the basis of Skilling's nested sampling. Weighted sampling over likelihood levels gives estimators of finite variance where the harmonic mean estimator fails. Rare event probabilities and counts are written as products of conditional probabilities along a ladder of thresholds, estimated by restricted MCMC, which is split sampling. The N queens problem is counted this way with energy equal to the number of attacking diagonal pairs, with exact counts for small boards and the Simkin asymptotics. The chapter discusses fully polynomial randomized approximation schemes, equivalence of approximate counting and sampling for self reducible problems, random polynomial time sampling of log concave densities, and why counting matters in AI.

## From the literature

Nested sampling (Skilling 2006). The N queens asymptotic count (Simkin 2021). The equivalence of approximate counting and approximate uniform sampling for self reducible problems (Jerrum, Valiant and Vazirani 1986). The authors' own work: vertical likelihood Monte Carlo (Polson and Scott 2014), split sampling (Birge, Chang and Polson 2012), counting N queens (Polson and Sokolov 2024), and random polynomial time sampling of log concave densities (Applegate, Kannan and Polson 1990; Frieze, Kannan and Polson 1994).

## New results

<!-- results:begin -->
- [Vertical representation of the marginal likelihood](../RESULTS.md#vertical_representation) (Proposition 14.1, page 112; proved): The marginal likelihood is the area under the curve of the prior mass above each likelihood level, which turns a high dimensional integral into a one dimensional one. First stated in Polson and Scott (2014), Vertical likelihood Monte Carlo, arXiv:1409.3601.
<!-- results:end -->

## Key terms

vertical likelihood, marginal likelihood, evidence, normalizing constant, partition function, nested sampling, Skilling, prior survival function, Tonelli theorem, slice sampling, harmonic mean estimator, split sampling, rare event simulation, counting, approximate counting, N queens, FPRAS, fully polynomial randomized approximation scheme, random polynomial time, self reducible, log concave sampling, volume computation, importance sampling, energy ladder, Metropolis

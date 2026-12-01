# Chapter 4. Representing Functions: Kolmogorov and Arnold

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 4. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

Chapter 4 asks how functions of many variables can be represented by simple building blocks, starting from Hilbert's thirteenth problem. Arnold refuted Hilbert's conjecture for three variables and Kolmogorov proved the superposition theorem (Theorem 4.1): every continuous function on the unit cube of any dimension d is a sum of 2d+1 continuous functions of one variable applied to sums of fixed continuous increasing inner functions of the coordinates. The chapter explains why the inner functions cannot be smooth, the Lorentz and Sprecher refinements to a single inner function and a single outer function, the Girosi and Poggio objection and the Kurkova reply, and the relation to ridge functions, the universal approximation theorem of Cybenko and Hornik and Barron's approximation rate. It presents two architectures descended from the theorem, Kolmogorov Arnold networks with learnable spline edges (Liu and colleagues 2025) and Kolmogorov GAM networks with a fixed universal embedding followed by an additive model (Polson and Sokolov), then revisits the curse of dimensionality, a worked example with products and polarization, and three lessons: representation and learning can be separated, one dimensional functions are cheap, and the price of universality is paid somewhere. The theorem is classical and is not catalogued.

## From the literature

The superposition theorem (Kolmogorov 1957) and the three variable case of Hilbert's thirteenth problem (Arnold 1957). Single inner function refinements (Lorentz, Sprecher 1965) and an explicit construction (Koppen 2002). The relevance debate (Girosi and Poggio 1989, Kurkova 1991). Universal approximation by ridge function sums (Cybenko 1989, Hornik, Stinchcombe and White 1989). Approximation rates for networks (Barron 1993). Minimax rates for nonparametric regression. Kolmogorov Arnold networks (Liu and colleagues 2025). Compositional approximation (Poggio and colleagues 2017) and the Kolmogorov Arnold representation viewed through Schmidt Hieber 2021.

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

Kolmogorov superposition theorem, Kolmogorov Arnold representation theorem, Hilbert's thirteenth problem, inner function, outer function, Sprecher, Lorentz, ridge function, universal approximation theorem, one hidden layer network, Barron class, curse of dimensionality, minimax rate, Kolmogorov Arnold network, KAN, Kolmogorov GAM network, KGAM, generalized additive model, spline, polarization identity, random features, representation versus learning

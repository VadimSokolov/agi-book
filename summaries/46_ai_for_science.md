# Chapter 46. AI for Science

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 46. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

Can an AI system recover governing equations from measurements and tell a scientist how far to trust a known law? The chapter presents sparse library regression (SINDy), which writes the time derivative of the state as a sparse combination of candidate functions and selects terms with a sparsity penalty, as an application of regularization and of a hard thresholding proximal step. In a simulation with a noise free trajectory of the Lorenz system and ten candidate terms, sequentially thresholded least squares recovers every true term with no false term, with coefficients within one percent, and the discovered system tracks the true trajectory. It gives the Bayesian reading as variable selection with spike and slab or horseshoe priors, yielding inclusion probabilities, shrinkage factors and credible intervals. It then separates discovery from validation: the exact pendulum period involves the complete elliptic integral of the first kind and departs from the small angle law as the release angle grows, and a generative model framing of the Stefan Boltzmann law as a causal question, from the authors' work on Gaia stars, estimates how the temperature effect varies with stellar radius and magnitude. It closes with Hilbert's sixth problem and probability as the language of scientific discovery. No theorems are stated.

## From the literature

Sparse identification of nonlinear dynamical systems (Brunton, Proctor and Kutz 2016). The Lorenz equations and the chaotic attractor (Lorenz 1963). The small angle pendulum law and the exact period by the elliptic integral. The Stefan Boltzmann law. Hilbert's sixth problem (Hilbert 1900). The authors' generative validation of the Stefan Boltzmann law (Nareklishvili, Polson and Sokolov 2025) is cited as their own earlier work, not catalogued here.

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

AI for science, equation discovery, symbolic regression, SINDy, sparse identification of nonlinear dynamics, sparse library regression, sequentially thresholded least squares, hard thresholding, Lorenz system, spike and slab, horseshoe prior, pendulum period, elliptic integral, Stefan Boltzmann law, Gaia, generative AI, counterfactual, causal question, Hilbert sixth problem

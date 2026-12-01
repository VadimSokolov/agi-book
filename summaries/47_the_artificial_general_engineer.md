# Chapter 47. The Artificial General Engineer

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 47. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

What would it take for an AI system to carry a physical product from concept through design, simulation and manufacturing, and where does it differ from a language model? The chapter, which is explicit that no architecture of the company Prometheus has been published, develops the mathematics of the model families used for physical design along the four ingredients of the general agent: world model, learning, planning and checking. The object learned is an operator between function spaces (neural operators, Fourier neural operators, DeepONet, mesh graph networks) and physics informed networks, and the ground truth is a partial differential equation confirmed by test. It treats engineering as optimization: generative design by guided diffusion with Bayes rule for scores, SIMP topology optimization with an adjoint sensitivity (Proposition on compliance sensitivity, with a beam simulation), Bayesian optimization with expected improvement, and multi fidelity modeling and calibration with model discrepancy on the Forrester test function. It casts the agent loop as a Markov decision process with costly actions, proves a break even count for when a trained surrogate beats direct simulation, and discusses reliability in the tails, extrapolation, verification and generality.
## From the literature

Topology optimization by density interpolation (Bendsoe and Sigmund 2003) and its adjoint sensitivity. Efficient global optimization and expected improvement (Jones, Schonlau and Welch 1998). Autoregressive multi fidelity Gaussian process models (Kennedy and O'Hagan 2000) and Bayesian calibration of computer models with discrepancy (Kennedy and O'Hagan 2001). The test function of Forrester, Sobester and Keane (2007). Neural operators (Kovachki et al. 2023), the Fourier neural operator (Li et al. 2021), DeepONet (Lu et al. 2021) after the universal approximation theorem for operators (Chen and Chen 1995), mesh graph networks (Pfaff et al. 2021), physics informed networks (Raissi, Perdikaris and Karniadakis 2019). Score based guidance in diffusion models.

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

artificial general engineer, AGE, Prometheus, engineering design, neural operator, Fourier neural operator, DeepONet, physics informed neural network, PINN, surrogate model, topology optimization, SIMP, compliance sensitivity, adjoint method, generative design, guided diffusion, Bayesian optimization, expected improvement, multi fidelity, Kennedy and O Hagan, model discrepancy, break even, reliability, rare events, tolerance stack

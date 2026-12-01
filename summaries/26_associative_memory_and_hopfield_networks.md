# Chapter 26. Associative Memory and Hopfield Networks

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 26. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

This chapter asks how a network can store patterns and retrieve one from a corrupted cue, and shows that attention is a modern associative memory. The classical Hopfield network has binary neurons, symmetric weights set by the Hebbian rule, and an energy that asynchronous updates never increase, so retrieval is descent to a local minimum. It is the Ising model with learned couplings, and its stochastic version is the Boltzmann machine, so retrieval is annealing. Capacity is linear in the number of neurons, about 0.138 patterns per neuron by a replica calculation, and a simulation of 200 neurons confirms the breakdown near that load. Modern continuous Hopfield networks use a log sum exp energy, have exponential storage capacity, and their update is softmax attention with inverse temperature beta equal to one over the squared bandwidth. The chapter places memory in large models: attention as inference time memory, feedforward layers as training time memory, mixture of experts, retrieval augmented generation and KGAM. Memory and smoothing are the same operation at different temperatures.

## From the literature

Hopfield networks and the energy function (Hopfield 1982), capacity of about 0.138 N patterns (Amit, Gutfreund and Sompolinsky, replica calculation), the Boltzmann machine, and modern continuous Hopfield networks equivalent to attention with exponential capacity (Ramsauer and coauthors 2021).

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

Hopfield network, associative memory, content addressable memory, energy function, Hebbian rule, Ising model, Boltzmann machine, storage capacity, crosstalk, modern Hopfield network, log sum exp energy, attention as memory, inverse temperature, retrieval augmented generation

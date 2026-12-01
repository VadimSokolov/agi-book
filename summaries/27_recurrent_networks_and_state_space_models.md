# Chapter 27. Recurrent Networks and State Space Models

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 27. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

This chapter explains why recurrent networks are hard to train, why linear recurrences escape the difficulty, and how recurrence, attention and filtering relate. A recurrent neural network carries a hidden state, and backpropagation through time multiplies Jacobians, so gradients vanish or explode according to the spectral radius. The LSTM with additive cell state and gates, and gated recurrent units, address vanishing gradients, and the forget gate is read as a learned discount like a Kalman gain. A scalar Kalman filter in steady state is a convolution with an exponentially decaying kernel, so a linear time invariant recurrence can be run sequentially for generation or as a convolution (fast Fourier transform) for parallel training. This is the basis of structured state space models (S4) and of selective state space models such as Mamba, where input dependent parameters replace the convolution by a parallel scan. The chapter compares recurrent networks, transformers and state space models as filters with different memory, mentions particle learning and hybrids, and applications to streaming data and stochastic volatility.

## From the literature

Backpropagation through time and the vanishing gradient problem, the LSTM (Hochreiter and Schmidhuber 1997) with the forget gate (Gers, Schmidhuber and Cummins 2000), the Kalman filter and its steady state convolution form, structured state space sequence models (Gu, Goel and Re 2022), and selective state space models, Mamba (Gu and Dao 2023).

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

recurrent neural network, RNN, state space model, SSM, S4, Mamba, selective state space, LSTM, GRU, gated recurrent unit, vanishing gradient, exploding gradient, backpropagation through time, Kalman filter, convolution, parallel scan, spectral radius, particle filter, stochastic volatility, long memory

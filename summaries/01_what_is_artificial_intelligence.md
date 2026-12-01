# Chapter 1. What Is Artificial Intelligence?

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 1. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

Chapter 1 asks what artificial intelligence is and organizes the book around three pillars: algorithms (what to compute), learning (how to learn from experience) and architectures (what structure carries the computation). It adopts a decision theoretic definition: an AI system is a computational procedure that maps inputs to actions, whose mapping is learned from data and whose quality is judged by expected utility, which makes Bayesian decision theory the common thread. The chapter tells a short history in four movements (logic and search, probability and learning, deep learning, transformers and scale), illustrates learning as sequential Bayesian updating with the beta binomial coin example and Laplace's rule of succession, states the bias variance decomposition of squared prediction error, and writes the Bayes action as the maximizer of posterior expected utility. It separates what is old (kernel smoothing, mixtures of experts, the superposition theorem, the Bellman equation) from what is new at scale, and previews the architectures of later parts: deep ReLU networks, Kolmogorov GAM networks, transformers and attention, prior fitted networks, mixture of experts, and policy and value networks with tree search. It states no theorems and catalogues no results.

## From the literature

Turing's imitation game and the child machine proposal (Turing 1950). Minimax search, evaluation functions and type A and type B search for chess (Shannon 1950). Learning an evaluation function by self play in checkers (Samuel 1959). The EM algorithm (Dempster, Laird and Rubin 1977) and Markov chain Monte Carlo (Gelfand and Smith 1990). The transformer (Vaswani and colleagues 2017) and empirical scaling laws (Kaplan and colleagues 2020). Kernel smoothing (Nadaraya 1964, Watson 1964), mixtures of experts (Jacobs and colleagues 1991), the superposition theorem (Kolmogorov 1957), the Bellman equation. The Beta posterior for a coin and the rule of succession (Laplace). The bias variance decomposition of expected squared error.

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

artificial intelligence, AI definition, algorithms learning architectures, three pillars, Bayesian decision theory, expected utility, Bayes action, utility maximization, history of AI, logic and search, probabilistic AI, deep learning, transformers, scaling laws, sequential Bayesian updating, beta binomial, Laplace rule of succession, posterior as prior, bias variance tradeoff, generalization, Turing test, imitation game, learning based AI

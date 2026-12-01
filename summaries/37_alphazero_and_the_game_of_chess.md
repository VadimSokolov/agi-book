# Chapter 37. AlphaZero and the Game of Chess

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 37. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

This chapter explains how AlphaZero plays chess. It starts from Shannon's type A design (alpha beta search with a hand crafted evaluation, as in Deep Blue and Stockfish) and contrasts it with AlphaZero, which pairs a deep residual network with policy and value heads with Monte Carlo tree search and learns by self play from the rules alone. The loss is a squared value error plus a policy cross entropy plus weight decay, read as a negative log posterior. The search uses the PUCT rule, an upper confidence bound with a network prior, and the chapter plots its exploration bonus. The central point is that search acts as policy improvement and training toward the visit distribution is approximate policy iteration, with a Bayesian reading of prior and posterior. A worked example runs plain UCT (uniform priors, random rollouts) on tic tac toe. The chapter also covers the authors' studies of Stockfish and Leela Chess Zero on Plaskett's puzzle, Karpov's sacrifices, the value of chess squares and piece mobility, and mentions MuZero.

## From the literature

- Alpha beta search and chess evaluation (Shannon 1950).
- AlphaZero, PUCT and self play (Silver et al 2018).
- The upper confidence bound for bandits (Auer et al 2002).
- MuZero (Schrittwieser et al 2020).
- UCT (Kocsis and Szepesvari 2006).

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

AlphaZero, chess, Monte Carlo tree search, MCTS, PUCT, UCT, upper confidence bound, self play, policy iteration, policy improvement, residual network, policy head, value head, Stockfish, Leela Chess Zero, Deep Blue, Shannon, alpha beta pruning, tic tac toe, MuZero, mobility, Plaskett's puzzle

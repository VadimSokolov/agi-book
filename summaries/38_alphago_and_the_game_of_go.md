# Chapter 38. AlphaGo and the Game of Go

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 38. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

This chapter explains why Go was hard for computers and how AlphaGo and AlphaGo Zero succeeded. Go has about 2.08 times 10 to the 170 legal positions, a branching factor near 250 and no good evaluation function. The chapter covers evaluation by random Monte Carlo playouts, Monte Carlo tree search with UCT, which applies the UCB1 bandit rule at every node, and the multi armed bandit problem with regret. It compares greedy, epsilon greedy, UCB1 and Thompson sampling on ten Bernoulli arms in simulation, notes the Lai and Robbins logarithmic lower bound on regret and the logarithmic regret of UCB1, and presents Thompson sampling as the Bayesian policy that matches the lower bound for Bernoulli arms. It then describes AlphaGo, which combines MCTS with policy and value networks, and AlphaGo Zero, which learns from self play alone.

## From the literature

- Monte Carlo tree search (Coulom 2006).
- The UCT algorithm (Kocsis and Szepesvari 2006).
- The logarithmic lower bound for regret (Lai and Robbins 1985).
- UCB1 and its logarithmic regret (Auer et al 2002).
- Thompson sampling as a Bayesian bandit policy.
- AlphaGo (Silver et al 2016) and AlphaGo Zero (Silver et al 2017).

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

AlphaGo, AlphaGo Zero, Go, Monte Carlo tree search, UCT, UCB1, multi armed bandit, regret, Lai Robbins lower bound, Thompson sampling, Monte Carlo playouts, random rollouts, policy network, value network, self play, exploration and exploitation, branching factor, state space

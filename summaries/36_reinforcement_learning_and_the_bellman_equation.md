# Chapter 36. Reinforcement Learning and the Bellman Equation

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 36. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

This chapter gives the theory of reinforcement learning for finite Markov decision processes and connects it to the training of language models. It proves that the Bellman expectation and optimality operators are contractions with modulus gamma in the supremum norm, so value iteration converges geometrically, and bounds the loss from acting greedily on an approximate value function by 2 gamma epsilon over 1 minus gamma (effective horizon). It proves the policy improvement theorem and shows policy iteration terminates, which explains self play as approximate policy iteration. It states Q learning convergence under Robbins and Monro step size conditions, contrasts on policy SARSA with off policy Q learning on the cliff walking problem, compares temporal difference with Monte Carlo targets (bootstrapping), shows maximization bias and double Q learning, and discusses function approximation and instability of the deadly triad. It derives the policy gradient theorem with baselines (REINFORCE, actor critic) and solves the Kullback Leibler regularized problem in closed form: the soft maximum, the exponential tilt of a reference policy, the soft Bellman equation and maximum entropy reinforcement learning.

## From the literature

- The Bellman equation and principle of optimality (Bellman 1957).
- Temporal difference learning (Sutton 1988) and the textbook treatment (Sutton and Barto 2018), including cliff walking and the random walk example.
- Q learning and its convergence theorem (Watkins and Dayan 1992), via stochastic approximation (Robbins and Monro 1951).
- Policy iteration and the policy improvement theorem.
- The greedy policy bound for approximate values.
- Maximization bias and double Q learning (van Hasselt 2010).
- Temporal differences with linear function approximation (Tsitsiklis and Van Roy 1997).
- The deep Q network (Mnih et al 2015).
- The policy gradient theorem and REINFORCE (Williams 1992).
- Maximum entropy reinforcement learning (Haarnoja et al 2018) and the Gibbs variational principle.

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

Bellman operator, contraction, value iteration, policy iteration, policy improvement theorem, Q learning, SARSA, on policy, off policy, temporal difference, TD learning, Monte Carlo, bootstrapping, maximization bias, double Q learning, function approximation, deadly triad, policy gradient, REINFORCE, baseline, actor critic, soft Bellman equation, entropy regularization, KL regularization, exponential tilting, soft maximum, maximum entropy reinforcement learning, effective horizon, cliff walking

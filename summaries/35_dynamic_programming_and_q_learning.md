# Chapter 35. Dynamic Programming and Q Learning

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 35. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

This chapter introduces sequential decision making by example. It defines a Markov decision process with finitely many states and actions, bounded rewards and a discount factor, the value of a policy, the Bellman equation and the Bellman operator, which is a contraction in the supremum norm, so that value iteration converges geometrically. Value iteration is run on an 8 by 10 grid world with walls, a goal and a pit, and the observed rate of convergence is compared with the contraction bound. The chapter then defines the optimal action value function (Q function) and Q learning, a model free temporal difference method that is stochastic approximation applied to the Bellman equation, and illustrates the tradeoff between exploration (epsilon greedy) and step size on the grid world. Further sections cover deep Q networks, with the authors' use of deep Q learning to value chess squares, Bayesian reinforcement learning, the Gittins index, Thompson sampling, distributional and quantile reinforcement learning with check losses, and optimal stopping and the probability of winning in chess endgames. The theory is deferred to the next chapter.

## From the literature

- The principle of optimality and the Bellman equation (Bellman 1957).
- Q learning and its convergence (Watkins and Dayan 1992).
- Temporal difference learning (Sutton 1988).
- Quantile distributional reinforcement learning (Dabney et al 2018).
- The Gittins index for discounted multi armed bandits and Thompson sampling.
- Deep Q networks (Mnih et al 2015, cited in the next chapter).

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

dynamic programming, Bellman equation, Bellman operator, value iteration, Markov decision process, MDP, contraction mapping, Q learning, Q function, action value function, temporal difference error, epsilon greedy exploration, deep Q network, DQN, Thompson sampling, Gittins index, multi armed bandit, quantile regression reinforcement learning, distributional reinforcement learning, optimal stopping, probability of winning, grid world, Bayesian reinforcement learning

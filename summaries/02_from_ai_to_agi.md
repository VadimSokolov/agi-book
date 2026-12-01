# Chapter 2. From AI to AGI

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 2. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

Chapter 2 asks what the G in artificial general intelligence should mean and what the best possible general agent would be. It reviews behavioral, economic and levels based definitions and adopts a mathematical one: universal intelligence, the expected reward of a policy averaged over all computable environments with weights 2 to the minus Kolmogorov complexity (Legg and Hutter 2007), an Occam prior in the sense of Solomonoff. Proposition 2.1 shows that this average equals a scaled value in a single mixture environment, so the optimal agent is a Bayes mixture over world models combined with Bellman planning, which is the AIXI agent of Hutter, summarized as AGI equals Bayes plus Bellman. Proposition 2.2 gives the classical bound that a Bayes mixture loses at most the log of the inverse prior weight of the truth in log loss, and the expected cumulative Kullback Leibler divergence is bounded by the same constant for every n. The chapter then follows the recipe on a small scale with posterior sampling for reinforcement learning on RiverSwim, compared with Q learning with random exploration, and a six environment bandit experiment with specialists versus a mixture. It names four ingredients (world model, learning, planning, checking), AlphaZero as the template, the rule that capability advances fastest where verification is cheapest, and four open gaps: the prior, the horizon, the reward and the cost of experience.

## From the literature

Universal intelligence (Legg and Hutter 2007). The AIXI agent as the Bayes optimal agent for the universal mixture (Hutter 2005). The universal prior and inductive inference (Solomonoff 1964). The mixture regret bound, a classical Bayesian fact (the log loss of a mixture exceeds that of any component by at most the log of its inverse weight). Posterior sampling for reinforcement learning (Strens 2000) and its regret bounds (Osband, Russo and Van Roy 2013). The RiverSwim problem (Strehl and Littman 2008). MuZero (Schrittwieser and colleagues 2020). Levels of AGI (Morris and colleagues 2024). The Turing imitation game (Turing 1950).

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

artificial general intelligence, AGI definition, universal intelligence, Legg and Hutter, AIXI, Solomonoff induction, Kolmogorov complexity, universal prior, Occam's razor, Bayes mixture, mixture environment, Bayes agent, Bellman recursion, expectimax, regret bound, log loss regret, cumulative Kullback Leibler divergence, posterior sampling, Thompson sampling, PSRL, RiverSwim, Q learning, exploration, bandit, AlphaZero, MuZero, verification, verifier, levels of AGI

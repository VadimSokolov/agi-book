# Chapter 41. Learning from Human Preferences

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 41. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

This chapter explains how rewards are learned from human preferences. Reinforcement learning from human feedback (RLHF) fits a reward model to pairwise comparisons and then optimizes a policy against it. The Bradley Terry model, which also underlies Elo ratings, gives the probability that one answer is preferred as a logistic function of the difference of latent rewards, so fitting is logistic regression (Polya Gamma augmentation or SM EM), illustrated on simulated comparisons. The KL regularized objective with weight beta has the closed form solution of the Gibbs variational principle, an exponential tilt of the reference policy, which is Bayes rule with the reference as prior. Direct preference optimization inverts the tilt to get a logistic loss on the policy with no reward model. The chapter closes with a Bayesian view of alignment, covering reward uncertainty, reward hacking and the role of beta, and with the link to verifiable rewards.

## From the literature

- Learning rewards from human comparisons (Christiano et al 2017) and instruction following with RLHF (Ouyang et al 2022).
- The Bradley Terry model (Bradley and Terry 1952).
- The Gibbs variational principle and the exponential tilt.
- Direct preference optimization (Rafailov et al 2023).

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

RLHF, reinforcement learning from human feedback, Bradley Terry model, preference model, reward model, KL regularization, exponential tilting, Gibbs variational principle, direct preference optimization, DPO, reward hacking, alignment, Bayesian alignment, Elo rating, logistic regression, Polya Gamma, reference policy, pairwise comparisons

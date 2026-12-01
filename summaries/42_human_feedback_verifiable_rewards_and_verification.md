# Chapter 42. Human Feedback, Verifiable Rewards and Verification

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 42. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

Who supplies the reward when rewards are not given by game rules? This chapter compares three sources: the environment, people (reinforcement learning with human feedback) and verifiers (reinforcement learning with verifiable rewards, RLVR), and singles out people acting as verifiers. It shows that bias in a reward model redirects a policy, with loss at most twice the sup norm bias and exponential amplification under tilting, whereas a noisy but even handed verifier (pass rate alpha for correct answers, false pass rate zeta) only slows learning by the factor alpha minus zeta. It derives a two threshold rule for when to ask a person to verify, treats verification as Bayesian inference (passed checks multiply the odds by the likelihood ratio), works out the economics of generate and verify with the best of k rule, shows that checking steps turns exponential work in the horizon into linear work with a square root rule for check spacing, and gives a stopping rule for testing with Poisson faults. It also covers reward hacking, held out and independent checks, sycophancy, and AlphaProof with the Lean proof assistant.

## From the literature

- Human preference rewards for deep reinforcement learning (Christiano et al 2017) and instruction following (Ouyang et al 2022).
- Sycophancy under preference optimization (Sharma et al 2024).
- Reward hacking and failure modes (Amodei et al 2016).
- AlphaProof (Hubert et al 2025) and the Lean 4 proof assistant (de Moura and Ullrich 2021).
- Estimating observer error rates without ground truth (Dawid and Skene 1979).
- When to stop testing software (Dalal and Mallows 1988).
- The square root rule for checkpoint spacing (Young 1974).
- Bayes rule in odds form.

## New results

<!-- results:begin -->
- [Optimizing a biased reward loses at most twice the bias](../RESULTS.md#optimizing_a_biased_reward) (Proposition 42.1, page 312; proved): A policy trained on a reward model whose error is uniformly bounded by epsilon loses at most twice epsilon in true reward, and the bound is attained. New in this book.
- [Learning from a noisy but even handed verifier](../RESULTS.md#learning_from_a_noisy_verifier) (Proposition 42.2, page 316; proved): A verifier whose pass rates depend only on correctness gives an affine transform of the exact objective, so the optimal policy is unchanged and learning is slower by the factor alpha minus zeta. New in this book.
- [Best of k candidates with an exact verifier, optimal batch size](../RESULTS.md#best_of_k_candidates) (Proposition 42.5, page 320; proved): Generating several candidates and keeping one that verifies succeeds with probability one minus (1-p)^k, and treating the batch size as continuous gives a closed form for the batch size that maximizes expected net value. New in this book.
- [Checking every step turns exponential work into linear work](../RESULTS.md#checks_turn_exponential_work_into_linear_work) (Proposition 42.6, page 321; proved): For a long task whose steps fail silently, checking each step reduces the expected work from exponential in the number of steps to linear, and a square root rule gives the best spacing of costly checks. New in this book.
<!-- results:end -->

## Key terms

verification, verifiable rewards, RLVR, reward model, human feedback, reward hacking, false pass rate, noisy verifier, best of k, rejection sampling, generate and verify, checkpoint interval, optimal stopping of testing, software faults, Poisson thinning, likelihood ratio, posterior odds, triage, active learning, sycophancy, proof assistant, AlphaProof, Lean, horizon, exponential to linear

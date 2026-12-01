# Chapter 43. Recursive Self Improvement

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 43. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

Can a system improve itself without limit, and what governs how fast? This chapter treats recursive self improvement and the intelligence explosion (Good 1965) with simple mathematics. A growth model dC/dt = a C^k gives power law, exponential or finite time blow up growth according to the returns k. A bottleneck argument in the form of Amdahl's law bounds the speedup of a research loop by the share that cannot be accelerated, typically verification. With an exact evaluator, self improvement is policy iteration, which is monotone and converges to the optimum of its environment. With a noisy evaluator, naively accepting changes that look better can make a system steadily worse, while a Bayes threshold gives positive expected gain. A model trained only on its own output collapses (model collapse), and a fresh anchor of real data prevents it. The thesis is that a self improving system is only as good as the verifier in its loop. The chapter also discusses Gödel machines (Schmidhuber 2007).

## From the literature

- The intelligence explosion (Good 1965).
- Amdahl's law (Amdahl 1967).
- Policy iteration and its convergence (see Sutton and Barto 2018).
- Model collapse, including the collapse of a normal model refitted to its own samples (Shumailov et al 2024).
- Proof searching self modifying machines, the Gödel machine (Schmidhuber 2007).
- AlphaZero training curves (Silver et al 2018).

## New results

<!-- results:begin -->
- [Expected gain of self modification with a noisy evaluator and the Bayes acceptance threshold](../RESULTS.md#gain_from_one_generation) (Proposition 43.4, page 335; proved): When most self modifications are harmful and the evaluation is noisy, accepting whatever looks better can make a system worse on average, while a Bayes threshold always gives a positive expected gain. New in this book.
<!-- results:end -->

## Key terms

recursive self improvement, intelligence explosion, singularity, growth regimes, finite time blow up, Amdahl's law, bottleneck, policy iteration, noisy evaluator, Bayes acceptance threshold, shrinkage, winner's curse, model collapse, self training, synthetic data, Gödel machine, verifier, reward hacking, self play, human verification

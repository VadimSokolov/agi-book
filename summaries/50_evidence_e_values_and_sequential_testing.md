# Chapter 50. Evidence, E Values and Sequential Testing

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 50. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

How can evidence about an AI system be monitored as data arrive without inflating the error rate? The chapter contrasts p values, Bayes factors and e values. An e variable is a nonnegative statistic with expectation at most one under the null, so rejecting when it exceeds 1/alpha is a level alpha test by Markov's inequality; an e process is a test martingale, the wealth of a gambler betting against the null, and Ville's inequality bounds the chance that wealth ever reaches 1/alpha. A coin example shows that the growth of wealth under the alternative is governed by the Kelly fraction and that betting twice Kelly leaves expected log wealth flat. It argues that a Bayes factor for a simple null with a proper prior under the alternative is a test martingale, so Bayesian monitoring is safe under optional stopping. A simulation of repeated z tests gives type I error of about 5, 14, 25, 43 and 46 percent for 1, 5, 20, 100 and 400 looks, against below 5 percent for a mixture e process. It recommends monitoring with Bayes factors or mixture e processes, confidence sequences, and deployment by expected utility. No theorems are stated.

## From the literature

Markov's inequality and Ville's inequality for nonnegative supermartingales (Ville 1939). Testing by betting, e processes and test martingales. Bayes factors as likelihood ratios of prior predictive distributions and Lindley's paradox (Lindley 1957). The Kelly criterion (Kelly 1956). Confidence sequences valid at all times.

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

e values, e process, test martingale, testing by betting, Ville inequality, Markov inequality, optional stopping, sequential testing, anytime valid inference, confidence sequence, Bayes factor, p value, type I error inflation, Kelly criterion, betting strategy, Lindley paradox, A/B testing, expected utility

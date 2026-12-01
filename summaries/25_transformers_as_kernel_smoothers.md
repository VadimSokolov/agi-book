# Chapter 25. Transformers as Kernel Smoothers

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 25. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

This chapter shows that softmax attention in a transformer is Nadaraya Watson kernel regression. The question is what a transformer computes in context and why. With a Gaussian kernel, attention with scores q transpose k over h squared minus half the key norm over h squared is exactly Nadaraya Watson regression with bandwidth h, and the attention temperature plays the role of a squared bandwidth. The chapter reads attention, positional encodings, multi head layers and feedforward layers (as key value memories) through kernel smoothing and local regression. Statistical consequences are the curse of dimensionality, boundary bias, variance and effective sample size of a smoother, quadratic cost and random feature remedies, and bandwidth selection by leave one out cross validation. It then treats in context linear regression: stacked linear attention layers perform gradient descent steps, converge to least squares under a step size condition, and early stopping acts like a ridge penalty, so a finite depth can match the Bayes ridge predictor. It closes with a Bayesian interpretation of Nadaraya Watson as a local constant posterior mean.

## From the literature

The transformer and softmax attention (Vaswani and coauthors 2017), the Nadaraya Watson estimator (Nadaraya 1964, Watson 1964), kernel views of attention (Tsai and coauthors 2019), in context learning of linear regression (Garg and coauthors 2022), and linear attention as gradient descent in context (von Oswald and coauthors 2023).

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

transformer, attention, softmax attention, Nadaraya Watson, kernel smoother, kernel regression, bandwidth, temperature, in context learning, linear attention, gradient descent, Neumann series, ridge regression, early stopping, positional encoding, feedforward layer as memory, local linear regression, effective sample size

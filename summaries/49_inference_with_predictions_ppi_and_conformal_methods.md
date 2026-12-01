# Chapter 49. Inference with Predictions: PPI and Conformal Methods

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 49. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

How can cheap AI predictions be used in statistical inference without losing validity? The chapter shows that treating model predictions as data gives narrow, confidently wrong intervals: with 5000 predictions a bias of 0.1 drives the coverage of a nominal 95 percent interval to nearly zero. It presents the prediction powered estimator of a mean, the average prediction on a large unlabeled sample plus a rectifier estimated on a small labeled sample, which is unbiased for any predictor, with variance equal to the prediction variance over N plus the residual variance over n, smaller than the classical variance when predictions are good. It explains the estimator as a control variate and a survey sampling difference estimator, and the authors' extension to informative labeling with inverse probability weighted rectifiers in Horvitz Thompson or Hajek form, plus a Bayesian reading. It presents split conformal prediction with finite sample marginal coverage under exchangeability, a polynomial fit simulation with heteroskedastic noise, conformalized quantile regression, and the limits: coverage is marginal not conditional, and exchangeability fails under shift, where likelihood ratio weights help. No theorems are stated.

## From the literature

Prediction powered inference (Angelopoulos, Bates, Fannjiang, Jordan and Zrnic 2023). Conformal prediction and the split conformal coverage guarantee (Vovk, Gammerman and Shafer 2005). Control variates, difference estimators and the Horvitz Thompson estimator. The authors' extension of prediction powered inference with inverse probability weighting (Datta and Polson 2025) is cited as their own paper, with no labeled result in this chapter.

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

prediction powered inference, PPI, rectifier, imputing labels, biased predictions, confidence intervals, control variate, difference estimator, survey sampling, inverse probability weighting, Horvitz Thompson, Hajek, informative labeling, conformal prediction, split conformal, conformalized quantile regression, exchangeability, marginal coverage, distribution shift, weighted conformal

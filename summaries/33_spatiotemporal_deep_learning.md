# Chapter 33. Spatiotemporal Deep Learning

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 33. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

This chapter looks at deep learning for spatiotemporal data, using road traffic prediction. Traffic flows freely until density passes a critical level, then congestion propagates backward. The chapter presents the Lighthill Whitham Richards model, a conservation law for density with a flow density relation, and its kinematic waves and shocks, which suggest predictors: speeds at neighboring sensors in both directions at several lags. A ridge regression on lagged neighbor speeds illustrates the idea. The authors' deep learning model for short term prediction on Chicago's Interstate 55 combines a sparse linear selection of sensors and lags with a stack of nonlinear layers that captures breakdowns. The general architecture has a spatial component (convolution, graph network, attention) and a temporal component (recurrent network, temporal convolution, attention). Physics informed networks add partial differential equation residuals to the loss, and a complementary statistical route uses generative AI to test physics laws. The lesson is that architectures encoding locality, sparsity and causality learn from less data.

## From the literature

The Lighthill Whitham Richards kinematic wave theory of traffic flow (Lighthill and Whitham 1955, Richards 1956), physics informed neural networks, and convolutional, recurrent and graph architectures for spatiotemporal data. The deep traffic model is the authors' work (Polson and Sokolov 2017), with an extension by Dixon and coauthors (2019) and a generative AI test of physics laws (Nareklishvili, Polson and Sokolov 2025).

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

spatiotemporal deep learning, traffic flow prediction, Lighthill Whitham Richards model, kinematic wave, conservation law, shock wave, loop detector, sparse regression, physics informed neural network, deep learning for traffic, space time model, congestion, ridge regression, Interstate 55

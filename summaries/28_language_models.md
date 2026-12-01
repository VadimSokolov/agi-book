# Chapter 28. Language Models

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 28. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

This chapter gives a statistical view of language models. A language model assigns probabilities to token sequences by the chain rule and is trained by maximum likelihood, equivalently by minimizing next token cross entropy, with quality reported as perplexity. The chapter checks Zipf's law on the text of the book, develops n gram models with additive smoothing as a Bayesian posterior mean under a Dirichlet prior, with hierarchical Pitman Yor priors giving interpolated Kneser Ney smoothing, and shows the bias variance tradeoff in context length through held out perplexity of character n gram models. It treats decoding: temperature as the temperature of a Boltzmann distribution, greedy decoding as the zero temperature limit, top k and nucleus sampling, and entropy as a function of temperature. It reviews why next token prediction is enough (compression, implicit Bayesian inference, scaling laws), the limits of such models, and decision theoretic decoding by minimum Bayes risk and search with a verifier. It connects the model to the mixture predictor of the AGI chapters.

## From the literature

Zipf's law, n gram language models and smoothing, hierarchical Pitman Yor language model (Teh 2006), the transformer (Vaswani and coauthors 2017), neural scaling laws (Kaplan and coauthors 2020, Hoffmann and coauthors 2022), minimum Bayes risk decoding, and the AlphaZero recipe of learned prior with search.

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

language model, next token prediction, perplexity, cross entropy, Zipf's law, n gram model, additive smoothing, Dirichlet prior, Kneser Ney, Pitman Yor, temperature, nucleus sampling, top k sampling, greedy decoding, minimum Bayes risk decoding, scaling laws, compression, large language model, LLM

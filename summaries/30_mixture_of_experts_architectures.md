# Chapter 30. Mixture of Experts Architectures

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 30. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

This chapter treats mixture of experts (MoE) architectures statistically. A gating network with a softmax divides the input space among expert submodels, and the prediction is a gate weighted average. The latent assignment makes EM natural: the E step computes responsibilities, the M step fits each expert by weighted maximum likelihood and the gate by multinomial logistic regression, possibly with Polya Gamma augmentation. The chapter shows the gate has the form of attention, so router weights are a kernel, and studies sparse routing with top k gates, the decoupling of total and active parameters, the Switch Transformer and Mixtral, and load balancing. Router collapse is simulated, the auxiliary balancing loss is read as a Dirichlet prior on mixing proportions, and a full Bayesian treatment with Gibbs sampling is described. It discusses why experts help (local modeling, specialization) and uses of experts in recommendation, vision, reinforcement learning and regime switching forecasting.

## From the literature

Adaptive mixtures of local experts (Jacobs, Jordan, Nowlan and Hinton 1991), hierarchical mixtures of experts fitted by EM (Jordan and Jacobs 1994), sparsely gated mixture of experts layers (Shazeer and coauthors 2017), GShard (Lepikhin and coauthors 2021), Switch Transformer (Fedus, Zoph and Shazeer 2022), Mixtral (Jiang and coauthors 2024), and auxiliary loss free load balancing (Wang and coauthors 2024).

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

mixture of experts, MoE, gating network, router, softmax gate, sparse MoE, top k routing, load balancing, auxiliary loss, router collapse, EM algorithm, responsibilities, Switch Transformer, Mixtral, Dirichlet prior, Polya Gamma, hierarchical mixture of experts, conditional computation

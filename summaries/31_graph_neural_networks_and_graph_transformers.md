# Chapter 31. Graph Neural Networks and Graph Transformers

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 31. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

This chapter covers graph neural networks and graph transformers. The question is how to learn representations of nodes in data that live on graphs. It starts with the Florentine marriage network of Padgett and Ansell and betweenness centrality, which explains the rise of the Medici. A message passing layer updates each node from its neighbors, and the graph convolutional network uses the symmetrically normalized adjacency matrix with self loops. Too many layers cause oversmoothing, where node representations converge to a common vector. A stochastic block model experiment shows semi supervised node classification with few labels. The graph Laplacian, its eigenvectors as Fourier modes, and the Fiedler vector give spectral views and positional encodings for graph transformers, which add attention biases that depend on graph distance. The chapter gives a Bayesian view: a Gaussian Markov random field with precision tau L plus epsilon I is a smoothness prior whose posterior mean is a graph smoother, linking message passing to Bayesian smoothing.

## From the literature

Betweenness centrality and the Medici analysis (Padgett and Ansell 1993), graph convolutional networks (Kipf and Welling 2017), the stochastic block model, spectral graph theory and the graph Laplacian, oversmoothing in deep message passing, and Gaussian Markov random fields.

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

graph neural network, GNN, graph convolutional network, GCN, message passing, graph transformer, positional encoding, graph Laplacian, Fiedler vector, spectral clustering, oversmoothing, stochastic block model, semi supervised node classification, betweenness centrality, Gaussian Markov random field, Florentine families

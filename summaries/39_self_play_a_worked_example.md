# Chapter 39. Self Play: A Worked Example

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 39. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

This chapter builds a complete self play learner for tic tac toe small enough to run in seconds. A tabular value function is trained by the temporal difference TD(0) rule with epsilon greedy moves, and the learner reaches zero losses against a random player after about 1250 self play games without seeing an expert game. The chapter explains why self play works, as a relative of fictitious play converging toward minimax play in two player zero sum perfect information games, and describes failure modes (early loss of exploration, narrow opponent pools) and defenses (Dirichlet root noise, populations of opponents as in AlphaStar). It adds MCTS with UCT and studies the sensitivity of play to the exploration constant, then gives the AlphaZero loop in miniature, with the table of 5478 legal positions standing in for a network. Lessons that transfer to chess and Go: values are learned from the end of the game backward, and generalization is what lets the method scale.

## From the literature

- Temporal difference learning, TD(0) (Sutton 1988).
- Samuel's checkers program (Samuel 1959).
- TD Gammon (Tesauro 1995).
- Fictitious play and minimax value of zero sum games.
- AlphaZero (Silver et al 2018).

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

self play, tic tac toe, temporal difference learning, TD(0), TD Gammon, value function, epsilon greedy, fictitious play, minimax, zero sum game, Monte Carlo tree search, UCT exploration constant, AlphaZero in miniature, exploration, opponent pool, AlphaStar

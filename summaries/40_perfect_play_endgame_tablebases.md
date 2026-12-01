# Chapter 40. Perfect Play: Endgame Tablebases

<!-- cite:begin -->
From *AGI: Algorithms, Learning and Architectures* by Nick Polson and Vadim Sokolov (2026), chapter 40. Cite as Polson and Sokolov (2026), *AGI: Algorithms, Learning and Architectures*, edition 1, https://doi.org/10.5281/zenodo.24721640. Book page: https://vsokolov.org/books/agi_book/. Source: https://github.com/VadimSokolov/agi-book.
<!-- cite:end -->

This chapter shows how chess endgames are solved exactly. Endgame tablebases give, for every legal position with a few pieces, the result with best play and the distance to mate, computed by retrograde analysis, which is the Bellman recursion or value iteration run backward on a finite game graph from checkmate. For king and queen against king the authors compute about 144,508 winning positions with White to move and a maximum distance to mate of ten moves, and map mean distance to mate by the Black king's square (the defender lasts longest in the center). Tablebases up to seven pieces exist, an eight piece table is beyond current storage, and exact dynamic programming scales with the state space while learned value functions scale with pattern complexity. The chapter contrasts distance to mate with probability of winning (Leela Chess Zero) and game theoretic value with expected utility against a fallible opponent, and uses tablebases as ground truth for calibrating learned evaluations on studies such as Plaskett's puzzle.

## From the literature

- Exact solution of chess endgames by retrograde analysis (tablebases).
- Learned value functions in AlphaZero (Silver et al 2018).
- Endgame studies as tests of engines (Maharaj et al 2022).

## New results

<!-- results:begin -->
No new results of this chapter are catalogued.
<!-- results:end -->

## Key terms

endgame tablebase, retrograde analysis, king and queen against king, KQK, distance to mate, dynamic programming, value iteration, perfect play, game theoretic value, probability of winning, expected utility, Leela Chess Zero, Plaskett's puzzle, exact value function, seven piece tablebase

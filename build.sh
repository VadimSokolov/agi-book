#!/bin/sh
cd "$(dirname "$0")"
pdflatex -interaction=nonstopmode main.tex > /tmp/log1.txt 2>&1
makeindex -q -s aibook.ist main.idx
pdflatex -interaction=nonstopmode main.tex > /tmp/log1.txt 2>&1
pdflatex -interaction=nonstopmode main.tex > /tmp/log1.txt 2>&1

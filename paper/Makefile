.PHONY: all clean

all: main.pdf

main.pdf: main.tex references.bib figures/*.png
	latexmk -pdf -interaction=nonstopmode main.tex

clean:
	latexmk -C main.tex

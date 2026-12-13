# Monte Carlo option pricing: project workbook (LaTeX)

## Compile
    latexmk -pdf main.tex        # or: pdflatex main.tex  (run twice)
Works on Overleaf too: upload the folder (or the zip) as a new project.

## Where things are
- `main.tex` – settings (your name, reveal check values) and the order of stages
- `stages/0X-*.tex` – one file per stage; write your answers here
- `preamble.sty` – styles and commands; you should not need to edit it
- `figures/` – save `convergence.pdf` and `barrier.pdf` here from Python
- `code/` – optional place for your scripts if you keep them with the workbook

## Writing answers
    \begin{answer}
    Your text, with maths like $\Prob(S_T > K) = N(d_2)$.
    \end{answer}
- Table cells: `\ans{9.4242}`  (empty `\ans{}` prints a blank)
- Ticking a checklist item: `\item[$\boxtimes$] ...`
- Code in an answer: `\begin{lstlisting} ... \end{lstlisting}`
- Reveal the key: set `\showcheckvaluestrue` in `main.tex`

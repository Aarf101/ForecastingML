"""Construit le rapport final et les slides LaTeX (LuaLaTeX) depuis les preuves AWS.

    python docs/build_latex.py report     # make report-final -> output/pdf/rapport_final.pdf
    python docs/build_latex.py slides     # make slides       -> output/pdf/slides.pdf
    python docs/build_latex.py all

Le texte du rapport vient de build_final_report.sections() (aussi exporté en
docs/rapport_final.md) ; chiffres et graphiques sont relus dans
docs/evidence/. Les squelettes et le thème « Rayon » sont dans docs/latex/.
Palette des graphiques validée (dataviz) : modèle #D9482B, ancien modèle
#3D63B8, baseline grise tiretée #8A8F98 sur fond #F5F1EA.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_final_report as content  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LATEX = ROOT / 'docs/latex'
BUILD = ROOT / 'output/latex'
PDF = ROOT / 'output/pdf'
DASHBOARD = ROOT / 'docs/evidence/dashboard_2026-12-06.png'
MONTHS = ['janv.', 'févr.', 'mars', 'avr.', 'mai', 'juin', 'juil.', 'août', 'sept.', 'oct.', 'nov.', 'déc.']

_SPECIAL = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '$': r'\$', '#': r'\#', '_': r'\_',
            '{': r'\{', '}': r'\}', '~': r'\textasciitilde{}', '^': r'\textasciicircum{}',
            '→': r'\ensuremath{\rightarrow}', '⇄': r'\ensuremath{\rightleftarrows}',
            '≤': r'\ensuremath{\leq}', '±': r'\ensuremath{\pm}', '×': r'\ensuremath{\times}',
            '−': r'\ensuremath{-}', '\u202f': r'\,'}
_PATH = re.compile(r'((?:docs|infra|src|reports)/[\w./*\-]*[\w*])')


def tex(text) -> str:
    """Échappe un texte brut pour LaTeX."""
    # « -- » deviendrait un tiret demi-cadratin (ligature) : options CLI conservées.
    return ''.join(_SPECIAL.get(ch, ch) for ch in str(text)).replace('--', '-{}-')


def tex_rich(text: str) -> str:
    """Échappe et compose les chemins du dépôt en chasse fixe, sécables aux « / »."""
    parts = _PATH.split(text)
    out = []
    for i, part in enumerate(parts):
        if i % 2:
            out.append(r'\texttt{' + tex(part).replace('/', r'/\allowbreak{}') + '}')
        else:
            out.append(tex(part))
    return ''.join(out)


def fr(value, digits=3):
    return f'{value:.{digits}f}'.replace('.', ',')


def pct(value, digits=1):
    return f'{value:.{digits}%}'.replace('.', ',').replace('%', ' %')


def tpct(value, digits=1):
    """Pourcentage déjà échappé pour LaTeX."""
    return tex(pct(value, digits))


def count_tests(default: int) -> int:
    """Nombre de tests collectés par pytest ; valeur de la preuve si la collecte échoue."""
    try:
        out = subprocess.run([sys.executable, '-m', 'pytest', '--collect-only', '-q', '-p', 'no:warnings'],
                             cwd=ROOT, capture_output=True, text=True, timeout=300).stdout
        found = re.search(r'(\d+) tests? collected', out)
        if found:
            return int(found.group(1))
        per_file = re.findall(r'^\S+\.py: (\d+)$', out, flags=re.M)  # sortie -qq : un total par fichier
        return sum(map(int, per_file)) or default
    except (OSError, subprocess.SubprocessError):
        return default


def facts(ev: dict, bt: dict) -> dict:
    """Macros \\factXxx : tous les chiffres affichés, lus dans les preuves."""
    m, prev, data = ev['metrics']['mean'], ev['previous'], ev['data']
    s = bt['summary']
    gain = (m['baseline_wape'] - m['test_wape']) / m['baseline_wape']
    wins = sum(v['test_wape'] < v['baseline_wape'] for v in ev['metrics']['by_horizon'].values())
    y, mo, d = (int(x) for x in ev['date'].split('-'))
    months_long = ['janvier', 'février', 'mars', 'avril', 'mai', 'juin', 'juillet', 'août',
                   'septembre', 'octobre', 'novembre', 'décembre']
    return {
        'Wape': fr(m['test_wape']), 'Base': fr(m['baseline_wape']),
        'Gain': '−' + pct(gain), 'Wins': wins,
        'Cov': pct(m['test_coverage_80'], 0), 'OldCov': pct(prev['coverage_80'], 0),
        'OldWape': fr(prev['test_wape']), 'OldV': prev['version'],
        'V': ev['training']['model_package_version'], 'Rows': ev['inference']['forecast_rows'],
        'Series': data['series'], 'Store': data['store'],
        'StartYear': data['start'][:4], 'EndYear': data['end'][:4],
        'DataRows': f"{data['rows']:,}".replace(',', ' '),
        'TrainMin': round(ev['training']['duration_min']), 'InferMin': round(ev['inference']['duration_min']),
        'Tests': ev['tests'], 'DateLong': f'{d} {months_long[mo - 1]} {y}',
        'BtFolds': s['folds'], 'BtWon': s['folds_won'], 'BtGainMean': pct(s['gain_vs_baseline_mean']),
        'BtGainMin': pct(s['gain_vs_baseline_min']), 'BtGainMax': pct(s['gain_vs_baseline_max']),
        'BtCov': pct(s['test_coverage_80_mean']),
    }


def facts_tex(values: dict) -> str:
    return '\n'.join(rf'\newcommand{{\fact{k}}}{{{tex(v)}}}' for k, v in values.items()) + '\n'


def _spread(labels: list[tuple[float, str]], gap: float) -> list[tuple[float, str]]:
    """Écarte verticalement des étiquettes directes trop proches."""
    labels = sorted(labels)
    for i in range(1, len(labels)):
        if labels[i][0] - labels[i - 1][0] < gap:
            labels[i] = (labels[i - 1][0] + gap, labels[i][1])
    return labels


def chart_horizon(ev: dict) -> str:
    """WAPE test par horizon : modèle actif, ancien modèle, baseline saisonnière."""
    by_h, old = ev['metrics']['by_horizon'], ev['previous'].get('by_horizon') or {}
    hs = sorted(by_h, key=int)
    model = [(int(h), by_h[h]['test_wape']) for h in hs]
    base = [(int(h), by_h[h]['baseline_wape']) for h in hs]
    prev = [(int(h), old[h]) for h in hs if h in old]
    lo = min(v for _, v in model + base + prev)
    hi = max(v for _, v in model + base + prev)
    coords = lambda pts: ' '.join(f'({h},{v:.4f})' for h, v in pts)
    series = [('signal', 'line width=1.6pt, mark=*, mark size=1.3pt', model, f"modèle v{ev['training']['model_package_version']}")]
    if prev:
        series.append(('prior', 'line width=1.1pt', prev, f"v{ev['previous']['version']} (1 an)"))
    series.append(('baseline', 'line width=1.1pt, dash pattern=on 3pt off 2pt', base, 'baseline'))
    labels = _spread([(pts[-1][1], f'{color}|{name}') for color, _, pts, name in series], (hi - lo) * 0.09)
    lines = [r'\begin{tikzpicture}', r'\begin{axis}[rayonchart, scale only axis,',
             r'  width=\dimexpr\linewidth-30mm\relax, height=\chartheight,',
             r'  xmin=1, xmax=16, xtick={1,4,8,12,16}, xticklabel={J+\pgfmathprintnumber{\tick}},',
             f'  ymin={lo - 0.005:.3f}, ymax={hi + 0.005:.3f},',
             r'  yticklabel style={/pgf/number format/fixed, /pgf/number format/precision=2},',
             r'  legend style={at={(0,1.03)}, anchor=south west, draw=none, fill=none,'
             r' font=\sffamily\tiny, text=inksoft, legend columns=3, /tikz/every even column/.append style={column sep=3mm}},',
             r'  legend image post style={xscale=.6}]']
    for color, style, pts, name in series:
        lines.append(rf'\addplot[{color}, {style}] coordinates {{{coords(pts)}}};')
        lines.append(rf'\addlegendentry{{{tex(name)}}}')
    for y, tag in labels:
        color, name = tag.split('|')
        lines.append(rf'\node[anchor=west, font=\sffamily\tiny, text=inksoft] at (axis cs:16.3,{y:.4f}) '
                     rf'{{\textcolor{{{color}}}{{\rule[.4ex]{{2mm}}{{1pt}}}}\,{tex(name)}}};')
    lines += [r'\end{axis}', r'\end{tikzpicture}']
    return '\n'.join(lines) + '\n'


def chart_backtest(bt: dict) -> str:
    """Haltères par pli : baseline (gris creux) et modèle (vermillon), écart = gain."""
    folds = bt['folds']
    vals = [f['test_wape'] for f in folds] + [f['baseline_wape'] for f in folds]
    ticks = []
    for f in folds:
        y, mo, _ = f['history_end'].split('-')
        ticks.append(f'{MONTHS[int(mo) - 1]}\\\\{y}')
    lines = [r'\begin{tikzpicture}', r'\begin{axis}[rayonchart, scale only axis,',
             r'  width=\dimexpr\linewidth-12mm\relax, height=\chartheight,',
             f'  xmin=0.5, xmax={len(folds) + 0.5}, xtick={{1,...,{len(folds)}}},',
             f"  xticklabels={{{','.join('{' + t + '}' for t in ticks)}}}, xticklabel style={{align=center}},",
             f'  ymin={min(vals) - 0.02:.3f}, ymax={max(vals) + 0.02:.3f},',
             r'  yticklabel style={/pgf/number format/fixed, /pgf/number format/precision=2},',
             r'  legend style={at={(0,1.03)}, anchor=south west, draw=none, fill=none,'
             r' font=\sffamily\tiny, text=inksoft, legend columns=2, /tikz/every even column/.append style={column sep=3mm}}]']
    for i, f in enumerate(folds, 1):
        lines.append(rf"\draw[rule, line width=2.2pt, line cap=round] (axis cs:{i},{f['baseline_wape']:.4f}) -- (axis cs:{i},{f['test_wape']:.4f});")
    model = ' '.join(f"({i},{f['test_wape']:.4f})" for i, f in enumerate(folds, 1))
    base = ' '.join(f"({i},{f['baseline_wape']:.4f})" for i, f in enumerate(folds, 1))
    lines += [rf'\addplot[only marks, mark=*, mark size=2.1pt, signal, mark options={{draw=paper, line width=.6pt}}] coordinates {{{model}}};',
              r'\addlegendentry{modèle}',
              rf'\addplot[only marks, mark=o, mark size=2.1pt, baseline, line width=1pt] coordinates {{{base}}};',
              r'\addlegendentry{baseline}']
    for i, f in enumerate(folds, 1):
        gain = (f['baseline_wape'] - f['test_wape']) / f['baseline_wape']
        lines.append(rf"\node[below, font=\sffamily\tiny, text=inksoft] at (axis cs:{i},{f['test_wape']:.4f}) {{\ensuremath{{-}}{tpct(gain, 0)}}};")
    lines += [r'\end{axis}', r'\end{tikzpicture}']
    return '\n'.join(lines) + '\n'


def chart_history(ev: dict) -> str:
    """WAPE test (banc local) selon la longueur d'historique, baseline en référence."""
    ab = ev['ablation']
    bars = [('1 an', ab['one_year']['wape']), ('2 ans', ab['two_years']['wape']),
            ('3 ans', ab['three_years']['wape']), ('4,6 ans', ab['full_history']['wape'])]
    base = ab['baseline_wape']
    coords = ' '.join(f'({i},{v:.4f})' for i, (_, v) in enumerate(bars, 1))
    lines = [r'\begin{tikzpicture}', r'\begin{axis}[rayonchart, scale only axis,',
             r'  width=\dimexpr\linewidth-26mm\relax, height=\chartheight,',
             r'  ybar, bar width=7mm, bar shift=0pt, ymin=0, ymax=0.17, xmin=.4, xmax=4.6, ytick={0,0.05,0.10,0.15},',
             r'  yticklabel style={/pgf/number format/fixed, /pgf/number format/precision=2},',
             f"  xtick={{1,2,3,4}}, xticklabels={{{','.join('{' + tex(n) + '}' for n, _ in bars)}}},",
             r'  nodes near coords={\pgfmathprintnumber[fixed, precision=3]{\pgfplotspointmeta}},',
             r'  every node near coord/.append style={font=\sffamily\tiny, text=white, anchor=north, yshift=-1pt}]',
             rf'\addplot[fill=inksoft!55, draw=none, rounded corners=1pt] coordinates {{{coords}}};',
             rf'\addplot[fill=signal, draw=none, rounded corners=1pt] coordinates {{(4,{bars[-1][1]:.4f})}};',
             rf'\draw[baseline, line width=1pt, dash pattern=on 3pt off 2pt] (axis cs:.4,{base:.4f}) -- (axis cs:4.6,{base:.4f})'
             rf' node[anchor=west, font=\sffamily\tiny, text=inksoft, align=left] {{baseline\\{fr(base)}}};',
             r'\end{axis}', r'\end{tikzpicture}',
             r'\par{\tiny\color{muted}WAPE test, banc local sur le même découpage ; le modèle retenu est en vermillon.}']
    return '\n'.join(lines) + '\n'


HYPERPARAMS = [
    ('Stratégie', 'directe : un booster par horizon et par quantile, 16 \\ensuremath{\\times} 3 = 48'),
    ('Objectif', 'régression quantile 0,5 (P50) ; 0,1 et 0,9 (P10/P90)'),
    ('learning\\_rate', '0,05'),
    ('num\\_leaves', '63 \\quad{\\color{muted}(15 feuilles et lr 0,03 testés : rejetés)}'),
    ('min\\_child\\_samples', '40'),
    ('subsample / colsample', '0,8 / 0,8'),
    ('reg\\_lambda (L2)', '1'),
    ('Arbres', 'au plus 400, arrêt anticipé après 40 itérations sans gain'),
    ('Intervalles', 'calibration conforme (CQR) par horizon sur la validation'),
]


def extras(index: int, ev: dict, bt: dict) -> str:
    """Figures et tableaux insérés après le texte d'une section."""
    if index == 2:
        return (r'\par\medskip\noindent\includegraphics[width=\linewidth]{architecture.png}'
                r'\figcap{Architecture retenue : du CSV déposé sous uploads/ au dashboard et à l’agent.}')
    if index == 3:
        rows = '\n'.join(rf'{{\sffamily\small {a}}} & {b} \\' for a, b in HYPERPARAMS)
        return (r'\par\medskip\begin{minipage}[t]{.36\linewidth}\vspace{0pt}\resizebox{\linewidth}{!}{\boostergrid}'
                r'\figcap{48 boosters : 16 horizons \ensuremath{\times} P10/P50/P90.}\end{minipage}\hfill'
                r'\begin{minipage}[t]{.6\linewidth}\vspace{0pt}\footnotesize'
                r'\begin{tabularx}{\linewidth}{@{}l X@{}}\toprule' + '\n' + rows + '\n'
                r'\bottomrule\end{tabularx}\end{minipage}'
                r'\par\medskip{\renewcommand{\chartheight}{38mm}\input{chart_history}}'
                r'\figcap{Le levier décisif : la longueur d’historique.}')
    if index == 4:
        rows = []
        for f in bt['folds']:
            gain = (f['baseline_wape'] - f['test_wape']) / f['baseline_wape']
            rows.append(f"{f['history_end']} & {fr(f['test_wape'])} & {fr(f['baseline_wape'])} & "
                        f"\\ensuremath{{-}}{tpct(gain)} & {tpct(f['test_coverage_80'])} & {f['horizons_won']}/16 \\\\")
        return (r'\par\medskip{\renewcommand{\chartheight}{50mm}\input{chart_horizon}}'
                r'\figcap{WAPE test par horizon : modèle actif, ancien modèle (un an d’historique) et baseline saisonnière.}'
                r'\par\medskip\begin{minipage}[t]{.47\linewidth}\vspace{0pt}{\renewcommand{\chartheight}{40mm}'
                r'\input{chart_backtest}}\end{minipage}\hfill\begin{minipage}[t]{.5\linewidth}\vspace{4mm}\footnotesize'
                r'\begin{tabular}{@{}l r r r r r@{}}\toprule'
                r'\sffamily fin d’hist. & \sffamily modèle & \sffamily base & \sffamily gain & \sffamily couv. & \sffamily hor. \\ \midrule'
                + '\n' + '\n'.join(rows) + '\n' + r'\bottomrule\end{tabular}\end{minipage}'
                r'\figcap{Backtest à origines glissantes : six fenêtres de 28 jours, même entraînement.}')
    if index == 5:
        return (r'\par\medskip\begin{center}\resizebox{.92\linewidth}{!}{\agentdiagram}\end{center}'
                r'\figcap{Graphe LangGraph : le LLM choisit les outils, les outils lisent ; rien n’est écrit.}')
    return ''


def report_body(ev: dict, bt: dict) -> tuple[str, str]:
    body, summary = content.sections(ev)
    parts = []
    for i, (title, paragraphs) in enumerate(body, 1):
        heading = re.sub(r'^\d+\.\s*', '', title)
        parts.append(rf'\section{{{tex(heading)}}}')
        parts += [tex_rich(p) + '\n' for p in paragraphs]
        parts.append(extras(i, ev, bt))
    parts.append(r'\section*{Annexe — preuves et références}')
    for key, name in (('training', 'Entraînement'), ('inference', 'Inférence')):
        proof = ev[key]
        parts.append(rf"{{\sffamily\small {name} : \texttt{{{tex(proof['execution'])}}} — {tex(proof['status'])} — "
                     rf"{fr(proof['duration_min'], 1)} min}}\par")
    parts.append(r'{\sffamily\small Preuves détaillées : \texttt{docs/\allowbreak{}evidence/\allowbreak{}favorita\_2026-12-05.json}, '
                 r'\texttt{backtest\_favorita\_2026-12-06.json}, \texttt{agent\_live\_2026-12-06.*}, '
                 r'\texttt{dashboard\_2026-12-06.png}.}\par\medskip')
    refs = [('Kaggle — Store Sales, Time Series Forecasting (Favorita)',
             'https://www.kaggle.com/competitions/store-sales-time-series-forecasting'),
            ('LightGBM — paramètres et objectifs quantiles', 'https://lightgbm.readthedocs.io/en/stable/Parameters.html'),
            ('Romano et al. 2019 — Conformalized Quantile Regression', 'https://arxiv.org/abs/1905.03222'),
            ('LangGraph — graphes d’agents', 'https://langchain-ai.github.io/langgraph/'),
            ('AWS — SageMaker avec Step Functions', 'https://docs.aws.amazon.com/step-functions/latest/dg/connect-sagemaker.html'),
            ('AWS — écritures conditionnelles S3', 'https://docs.aws.amazon.com/AmazonS3/latest/userguide/conditional-writes.html')]
    parts.append(r'{\headfont\large\color{inksoft}Références}\par\smallskip\begin{enumerate}[leftmargin=6mm, itemsep=0pt]\footnotesize')
    parts += [rf'\item {tex(t)} \\ {{\footnotesize\color{{prior}}\url{{{u}}}}}' for t, u in refs]
    parts.append(r'\end{enumerate}')
    rows = '\n'.join(rf'{tex(a)} & {{\numfont\color{{ink}}{tex(b)}}} \\[1.2mm]' for a, b in summary)
    table = (r'{\headfont\color{signal}\small CHIFFRES CLÉS}\par\vspace{2mm}\sffamily\small'
             r'\begin{tabularx}{\linewidth}{@{}>{\color{inksoft}}X >{\raggedleft\arraybackslash}p{.52\linewidth}@{}}'
             + '\n' + rows + '\n' + r'\end{tabularx}\rmfamily')
    return '\n'.join(parts), table


def dashboard_crop(out: Path) -> None:
    """Haut de la capture du dashboard (KPI et une série), identifiants déjà masqués."""
    from PIL import Image
    with Image.open(DASHBOARD) as img:
        img.crop((310, 140, 1740, 830)).save(out)


def compile_tex(name: str) -> Path:
    # Sources copiées dans le dossier de build : TEXINPUTS masquerait les chemins propres à LuaTeX.
    for src in LATEX.glob('*.[st][te][xy]'):
        shutil.copyfile(src, BUILD / src.name)
    cmd = ['latexmk', '-lualatex', '-interaction=nonstopmode', '-halt-on-error', '-file-line-error',
           f'{name}.tex']
    result = subprocess.run(cmd, cwd=BUILD, capture_output=True, text=True)
    if result.returncode:
        log = (BUILD / f'{name}.log')
        tail = log.read_text(errors='replace')[-3000:] if log.exists() else result.stdout[-3000:]
        raise SystemExit(f'échec LuaLaTeX pour {name}.tex :\n{tail}')
    return BUILD / f'{name}.pdf'


def prepare(ev: dict, bt: dict) -> None:
    BUILD.mkdir(parents=True, exist_ok=True)
    (BUILD / 'facts.tex').write_text(facts_tex(facts(ev, bt)), encoding='utf-8')
    (BUILD / 'chart_horizon.tex').write_text(chart_horizon(ev), encoding='utf-8')
    (BUILD / 'chart_backtest.tex').write_text(chart_backtest(bt), encoding='utf-8')
    (BUILD / 'chart_history.tex').write_text(chart_history(ev), encoding='utf-8')


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('target', choices=['report', 'slides', 'all'])
    parser.add_argument('--evidence', type=Path, default=content.EVIDENCE)
    parser.add_argument('--backtest', type=Path, default=content.BACKTEST)
    parser.add_argument('--tests', type=int, help='nombre de tests affiché (défaut : collecte pytest)')
    args = parser.parse_args(argv)
    if not shutil.which('latexmk') or not shutil.which('lualatex'):
        raise SystemExit('LuaLaTeX et latexmk sont requis (TeX Live ou TinyTeX).')
    ev = json.loads(args.evidence.read_text(encoding='utf-8'))
    if ev['training']['status'] != 'SUCCEEDED' or ev['inference']['status'] != 'SUCCEEDED':
        raise SystemExit('ne pas exporter de livrable avant la réussite des workflows')
    bt = json.loads(args.backtest.read_text(encoding='utf-8'))
    ev['tests'] = args.tests or count_tests(ev['tests'])
    prepare(ev, bt)
    PDF.mkdir(parents=True, exist_ok=True)
    if args.target in ('report', 'all'):
        body, summary = report_body(ev, bt)
        (BUILD / 'body.tex').write_text(body, encoding='utf-8')
        (BUILD / 'summary.tex').write_text(summary, encoding='utf-8')
        shutil.copyfile(compile_tex('rapport'), PDF / 'rapport_final.pdf')
        content.write_markdown(ev)
        print(PDF / 'rapport_final.pdf')
    if args.target in ('slides', 'all'):
        dashboard_crop(BUILD / 'dashboard_crop.png')
        shutil.copyfile(compile_tex('slides'), PDF / 'slides.pdf')
        print(PDF / 'slides.pdf')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

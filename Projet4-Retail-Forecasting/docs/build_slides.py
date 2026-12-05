"""Génère docs/slides.pptx (5 slides) — soutenance finale, projet 4.

    python3 docs/build_slides.py     # ou : make slides

Les chiffres viennent de docs/evidence/favorita_2026-12-05.json ; le discours
associé est docs/soutenance_10min.md (docs/slides.md est un ancien plan archivé).
"""

from __future__ import annotations

import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
IMG = HERE / "diagrams" / "architecture.png"
EVIDENCE = HERE / "evidence" / "favorita_2026-12-05.json"

W, H, M = 13.333, 7.5, 0.62
FONT = "Calibri"

DARK = RGBColor(0x0D, 0x2B, 0x45)
INK = RGBColor(0x1F, 0x2A, 0x36)
GREY = RGBColor(0x5A, 0x6B, 0x7B)
MUTED = RGBColor(0x9F, 0xB4, 0xC9)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BG = RGBColor(0xF7, 0xF9, 0xFB)
ORANGE = RGBColor(0xE0, 0x8A, 0x00)
BLUE = RGBColor(0x15, 0x65, 0xC0)
PURPLE = RGBColor(0x5E, 0x35, 0xB1)
GREEN = RGBColor(0x2E, 0x7D, 0x32)
PINK = RGBColor(0xAD, 0x14, 0x57)


def textbox(slide, l, t, w, h, text, size=15, bold=False, color=INK,
            align=PP_ALIGN.LEFT, italic=False, anchor=MSO_ANCHOR.TOP, spacing=1.0):
    tb = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = spacing
    run = p.add_run()
    run.text = text
    f = run.font
    f.size, f.bold, f.italic, f.name = Pt(size), bold, italic, FONT
    f.color.rgb = color
    return tb


def rect(slide, l, t, w, h, fill, shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    sh = slide.shapes.add_shape(shape, Inches(l), Inches(t), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.fill.background()
    sh.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        sh.adjustments[0] = 0.12
    return sh


def blank(prs):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = BG
    return slide


def header(slide, title, kicker, idx):
    rect(slide, 0, 0, W, 1.04, DARK, shape=MSO_SHAPE.RECTANGLE)
    rect(slide, 0, 1.04, W, 0.05, ORANGE, shape=MSO_SHAPE.RECTANGLE)
    textbox(slide, M, 0.17, 10.5, 0.3, kicker.upper(), 10.5, True, MUTED)
    textbox(slide, M, 0.44, 11.3, 0.5, title, 24, True, WHITE)
    textbox(slide, W - 1.15, 0.46, 0.55, 0.35, f"{idx}/5", 11.5, False, MUTED, PP_ALIGN.RIGHT)


def footer(slide):
    textbox(slide, M, H - 0.40, 8.5, 0.28,
            "MIT 2026  ·  Projet 4  ·  Retail ML Forecasting", 9, False, GREY)


def rich(paragraph, text, size, color=INK):
    """Rend ``**gras**`` à l'intérieur d'une puce."""
    for i, part in enumerate(text.split("**")):
        if not part:
            continue
        run = paragraph.add_run()
        run.text = part
        run.font.size = Pt(size)
        run.font.name = FONT
        run.font.bold = i % 2 == 1
        run.font.color.rgb = color


def bullets(slide, l, t, w, h, heading, items, accent, size=14.5):
    textbox(slide, l, t, w, 0.3, heading, 14.5, True, accent)
    rect(slide, l, t + 0.36, 0.85, 0.04, accent, shape=MSO_SHAPE.RECTANGLE)
    tb = slide.shapes.add_textbox(Inches(l), Inches(t + 0.52), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(6.5)
        p.line_spacing = 1.05
        rich(p, "•  " + item, size)
    return tb


def kpi_strip(slide, top, entries):
    """Bandeau de 3 indicateurs : (valeur, libellé, couleur)."""
    bw, gap = 3.83, 0.27
    for i, (value, label, color) in enumerate(entries):
        left = M + i * (bw + gap)
        rect(slide, left, top, bw, 0.92, WHITE)
        rect(slide, left, top, 0.075, 0.92, color, shape=MSO_SHAPE.RECTANGLE)
        textbox(slide, left + 0.30, top + 0.14, bw - 0.45, 0.4, value, 20, True, color)
        textbox(slide, left + 0.30, top + 0.56, bw - 0.45, 0.28, label, 10.5, False, GREY)


def process_strip(slide, top, steps, accent):
    """Parcours utilisateur en N étapes : [(numéro, libellé)]."""
    n = len(steps)
    gap = 0.22
    bw = (W - 2 * M - gap * (n - 1)) / n
    for i, (num, label) in enumerate(steps):
        left = M + i * (bw + gap)
        rect(slide, left, top, bw, 0.98, WHITE)
        rect(slide, left, top, bw, 0.055, accent, shape=MSO_SHAPE.RECTANGLE)
        textbox(slide, left + 0.22, top + 0.15, 0.6, 0.3, num, 13, True, accent)
        textbox(slide, left + 0.22, top + 0.45, bw - 0.44, 0.45, label, 10.5, False, INK, spacing=1.0)


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def _facts():
    """Chiffres de la soutenance, tous lus dans la preuve AWS."""
    ev = json.loads(EVIDENCE.read_text(encoding="utf-8"))
    m, prev = ev["metrics"]["mean"], ev["previous"]
    gain = (m["baseline_wape"] - m["test_wape"]) / m["baseline_wape"]
    wins = sum(v["test_wape"] < v["baseline_wape"] for v in ev["metrics"]["by_horizon"].values())
    fr = lambda x, d=3: f"{x:.{d}f}".replace(".", ",")
    return {"ev": ev, "wape": fr(m["test_wape"]), "base": fr(m["baseline_wape"]),
            "gain": f"−{gain:.1%}".replace(".", ","), "wins": wins,
            "cov": f"{m['test_coverage_80']:.0%}", "old_cov": f"{prev['coverage_80']:.0%}",
            "old_wape": fr(prev["test_wape"]), "old_v": prev["version"],
            "v": ev["training"]["model_package_version"], "rows": ev["inference"]["forecast_rows"],
            "series": ev["data"]["series"], "train_min": round(ev["training"]["duration_min"]),
            "infer_min": round(ev["inference"]["duration_min"]), "tests": ev["tests"]}


def slide_1(prs, f):
    s = blank(prs)
    header(s, "Retail ML Forecasting — anticiper les ventes, rayon par rayon",
           "Projet 4 · soutenance finale", 1)

    bullets(s, M, 1.45, 6.25, 2.9, "Le besoin", [
        "Réassort aujourd'hui à l'expertise : aucune prévision chiffrée",
        "Rupture de stock → ventes perdues, clients mécontents",
        "Surstock → trésorerie immobilisée et démarques",
        "Objectif : prévoir J+1 à J+16 par (magasin, famille), **avec une fourchette P10/P90**",
    ], ORANGE)

    bullets(s, 7.15, 1.45, 5.5, 2.4, "Pour qui ?", [
        "Responsable approvisionnement → décisions de réassort",
        "Chef de rayon → priorisation des ruptures",
        "Direction → pilotage par KPI (WAPE, couverture, volumes)",
    ], BLUE)

    rect(s, 7.15, 3.35, 5.5, 1.22, RGBColor(0xE8, 0xF0, 0xFA))
    textbox(s, 7.38, 3.51, 5.05, 0.95,
            "L'application : un pipeline AWS de bout en bout, un dashboard Streamlit et un agent "
            "LangGraph qui explique les prévisions sans jamais les modifier.", 11.5, False, INK, spacing=1.1)

    kpi_strip(s, 4.90, [
        (f["gain"], "WAPE vs baseline saisonnière", ORANGE),
        ("16 jours", "horizons quotidiens", BLUE),
        (f"{f['series']}", "séries réelles Favorita (magasin 1)", PURPLE),
    ])
    textbox(s, M, 6.10, W - 2 * M, 0.4,
            f"Vérifié dans le Learner Lab : WAPE {f['wape']} contre {f['base']} pour la baseline, "
            f"meilleur sur {f['wins']}/16 horizons ; données réelles Kaggle Favorita.",
            13.5, True, DARK)
    footer(s)
    notes(s, "Constat terrain : le réassort se fait à l'expérience. L'objectif est une décision "
             "chiffrée, avec une fourchette de risque et pas seulement un chiffre moyen.")


def slide_2(prs, f):
    s = blank(prs)
    fill = s.background.fill
    fill.solid()
    fill.fore_color.rgb = WHITE  # le diagramme a un fond blanc : on l'harmonise
    header(s, "Une architecture AWS en 8 étapes, du CSV au dashboard",
           "Architecture retenue", 2)
    width = 11.95
    height = width * 1216 / 2470
    s.shapes.add_picture(str(IMG), Inches((W - width) / 2), Inches(1.18),
                         width=Inches(width), height=Inches(height))
    textbox(s, M, 1.18 + height + 0.04, W - 2 * M, 0.25,
            "CSV → Glue → Kafka EC2 → Firehose → S3 → Glue → SageMaker Pipelines → Batch Transform → "
            "Athena / Streamlit / agent LangGraph. Step Functions orchestre, EventBridge planifie (désactivé).",
            8.5, False, GREY)
    notes(s, "Deux workflows Step Functions : mensuel (entraînement) et quotidien (inférence). "
             "Chaque parent délègue à des sous-workflows lisibles ; erreurs journalisées et alarmes CloudWatch.")


def slide_3(prs, f):
    s = blank(prs)
    data = f["ev"]["data"]
    header(s, "Des ventes réelles et un protocole temporel sans fuite", "Les données", 3)

    bullets(s, M, 1.45, 5.95, 3.2, "Source", [
        "**Kaggle Store Sales – Favorita** (Équateur) : ventes journalières et promotions",
        f"**Périmètre lab** : magasin {data['store']} × {data['series']} familles, "
        f"{data['start'][:4]} → {data['end'][:4]}",
        "Même code pour les 54 magasins : seul le coût change",
    ], GREEN, size=15)

    bullets(s, 6.85, 1.45, 5.8, 3.6, "Signal et features", [
        "Cible : ventes à **J+h**, h = 1…16 (direct multi-horizon)",
        "Lags 1/7/14/21/28/35, moyennes et écarts-types glissants 7/14/28",
        "Promotion du jour, calendrier de l'origine et de la date cible",
        "Découpage **temporel purgé** : validation 56 jours, test 28 jours",
        "Doublons Kafka dédupliqués sur (magasin, article, date)",
    ], PURPLE, size=15)

    kpi_strip(s, 4.55, [
        (f"{data['rows']:,}".replace(",", " "), "lignes d'historique réel", GREEN),
        (f"{data['series']}", "séries magasin × famille", PURPLE),
        ("4,6 ans", "d'historique (2013–2017)", BLUE),
    ])

    rect(s, M, 5.72, W - 2 * M, 0.85, RGBColor(0xFD, 0xF0, 0xE6))
    textbox(s, M + 0.25, 5.86, W - 2 * M - 0.5, 0.6,
            "On prédit les ventes observées, pas la demande perdue pendant les ruptures. Les jours "
            "absents restent inconnus : aucune vente à zéro n'est inventée.",
            11, False, INK, spacing=1.05)
    footer(s)
    notes(s, "Passer d'un an à 4,6 ans d'historique a été le vrai levier : les arbres voient "
             "plusieurs saisons et plusieurs campagnes de promotion.")


def slide_4(prs, f):
    s = blank(prs)
    header(s, "Prévisions calibrées et agent LangGraph en lecture seule",
           "Fonctionnalités et services", 4)

    bullets(s, M, 1.45, 5.95, 3.9, "Fonctionnalités", [
        "J+1…J+16 : **médiane et P10/P90**, 48 boosters LightGBM",
        "Intervalles **calibrés (CQR)** sur la validation : 80 % visé",
        "Dashboard : prévu vs réalisé, dérives, risques de rupture, KPI Athena",
        "Agent LangGraph : 6 outils, 7 pas maximum, trace auditable",
    ], PINK, size=14.5)

    bullets(s, 6.85, 1.45, 5.8, 4.2, "Services mobilisés", [
        "Ingestion : **S3**, **Glue**, **Kafka sur EC2 + Firehose**",
        "ML : **SageMaker** Processing, Training, Pipelines, Registry, Batch Transform",
        "IA : **LangGraph + Qwen2.5 (Hugging Face) sur SageMaker**",
        "Restitution : **Streamlit sur notebook SageMaker**, **Athena**",
        "MLOps : **Step Functions**, **EventBridge**, **CloudWatch** (logs + alarmes)",
    ], BLUE, size=14)

    process_strip(s, 4.85, [
        ("1", "Import CSV + rejeu Kafka"),
        ("2", "Entraînement, évaluation, registre"),
        ("3", "Batch Transform + qualité"),
        ("4", "Manifeste actif, dashboard, agent"),
    ], PINK)
    footer(s)
    notes(s, "Le LLM ne calcule rien : il choisit des outils qui lisent les prévisions, la qualité, "
             "les documents et le modèle SageMaker actif. Il ne peut citer que les chiffres observés.")


def slide_5(prs, f):
    s = blank(prs)
    header(s, "Résultats vérifiés dans le Learner Lab et limites",
           "Validation et démonstration", 5)

    bullets(s, M, 1.45, 5.95, 3.0, "Ce qui a changé le modèle", [
        f"v{f['old_v']} (1 an) : WAPE {f['old_wape']}, **pas mieux que la baseline**",
        f"v{f['v']} (4,6 ans) : WAPE **{f['wape']}**, meilleur sur **{f['wins']}/16** horizons",
        f"Couverture P10/P90 : {f['old_cov']} → **{f['cov']}** (80 % visé), bande plus étroite",
        f"{f['rows']} prévisions publiées ; entraînement {f['train_min']} min, inférence {f['infer_min']} min",
    ], GREEN, size=15)

    bullets(s, 6.85, 1.45, 5.8, 2.6, "Limites à expliquer au jury", [
        "Un seul magasin pour le budget du lab",
        "Jours fériés équatoriens non fournis au modèle",
        "Demande perdue pendant les ruptures non reconstituée",
        "Model Monitor non déployé ; petit LLM, rapport court et vérifié",
    ], ORANGE, size=15)

    kpi_strip(s, 4.75, [
        (f["wape"], "WAPE — modèle actif", GREEN),
        (f["base"], "WAPE — baseline saisonnière", GREY),
        (f["gain"], "gain relatif vérifié", ORANGE),
    ])
    textbox(s, M, 6.02, W - 2 * M, 0.5,
            f"Démonstration : exécution Step Functions, dashboard Streamlit et agent. "
            f"{f['tests']} tests hors ligne ; preuves détaillées dans le rapport final.",
            11.5, True, DARK)
    footer(s)
    notes(s, "Lancer l'inférence en début d'exposé ; montrer le graphe Step Functions terminé, "
             "le dashboard et une question à l'agent. Terminer par les limites.")


def main() -> int:
    if not IMG.exists():
        raise SystemExit(f"{IMG} manquant — lancer d'abord : make diagram")
    facts = _facts()
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    for build in (slide_1, slide_2, slide_3, slide_4, slide_5):
        build(prs, facts)
    out = HERE / "slides.pptx"
    prs.save(out)
    print(f"[slides] {len(prs.slides._sldIdLst)} slides -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

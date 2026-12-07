"""Construit le rapport final depuis les preuves AWS Favorita, sans appel à un service."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'docs/evidence/favorita_2026-12-05.json'
BACKTEST = ROOT / 'docs/evidence/backtest_favorita_2026-12-06.json'
OUT = ROOT / 'output/pdf/rapport_final.pdf'
CHART = ROOT / 'docs/diagrams/wape_by_horizon.png'


def backtest_paragraph():
    """Résumé du backtest à origines glissantes, lu dans sa preuve JSON."""
    import json
    bt = json.loads(BACKTEST.read_text(encoding='utf-8'))
    s, folds = bt['summary'], bt['folds']
    worst = min(folds, key=lambda f: (f['baseline_wape'] - f['test_wape']) / f['baseline_wape'])
    return (f"Robustesse — backtest à origines glissantes (infra/sagemaker/backtest.py) : le même entraînement est "
            f"rejoué sur {s['folds']} fenêtres de test de 28 jours espacées de huit semaines, de novembre 2016 à "
            f"août 2017, période de Noël comprise. Le modèle bat la baseline sur {s['folds_won']} plis sur "
            f"{s['folds']} : WAPE moyen {num(s['test_wape_mean'], 3)} ± {num(s['test_wape_std'], 3)} contre "
            f"{num(s['baseline_wape_mean'], 3)} ± {num(s['baseline_wape_std'], 3)}, gain moyen "
            f"{pct(s['gain_vs_baseline_mean'])} (de {pct(s['gain_vs_baseline_min'])} à "
            f"{pct(s['gain_vs_baseline_max'])}). Couverture P10/P90 moyenne {pct(s['test_coverage_80_mean'])}. "
            f"Le pli le plus faible (fin {worst['history_end']}, {worst['horizons_won']} horizons gagnés sur 16) "
            "montre que l'avance sur la baseline varie selon la période.")


def pct(value):
    return f'{value:.1%}'.replace('.', ',')


def num(value, digits=4):
    return f'{value:.{digits}f}'.replace('.', ',')


def horizon_chart(evidence, path=CHART):
    """WAPE par horizon : modèle actif, ancien modèle et baseline saisonnière."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    by_h = evidence['metrics']['by_horizon']
    hs = sorted(by_h, key=int)
    fig, ax = plt.subplots(figsize=(7.2, 2.7), dpi=200)
    ax.plot([int(h) for h in hs], [by_h[h]['baseline_wape'] for h in hs], color='#8a99a8',
            lw=1.6, ls='--', label='Baseline saisonnière')
    old = evidence['previous'].get('by_horizon')
    if old:
        ax.plot([int(h) for h in hs], [old[h] for h in hs], color='#e08a00', lw=1.6,
                label=f"Ancien modèle v{evidence['previous']['version']} (1 an d'historique)")
    ax.plot([int(h) for h in hs], [by_h[h]['test_wape'] for h in hs], color='#1565c0', lw=2.2,
            marker='o', ms=3, label=f"Modèle actif v{evidence['training']['model_package_version']}")
    ax.set_xlabel('Horizon (jours)', fontsize=8)
    ax.set_ylabel('WAPE test', fontsize=8)
    ax.set_xticks(range(1, 17))
    ax.tick_params(labelsize=7)
    ax.grid(alpha=.25)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc='upper left', ncol=3)
    ax.set_ylim(0.09, max(0.18, ax.get_ylim()[1]))
    fig.tight_layout()
    fig.savefig(path, facecolor='white')
    plt.close(fig)
    return path


def sections(ev):
    """Les quatre points du rendu (pipeline, services, modèle, LLM), puis résultats et limites."""
    data, m, prev = ev['data'], ev['metrics']['mean'], ev['previous']
    train, infer = ev['training'], ev['inference']
    gain = (m['baseline_wape'] - m['test_wape']) / m['baseline_wape']
    wins = sum(v['test_wape'] < v['baseline_wape'] for v in ev['metrics']['by_horizon'].values())
    ablation = ev['ablation']
    return [
        ('1. Besoin et pipeline complet', [
            "Un responsable des achats doit savoir, chaque matin, combien chaque rayon d'un magasin va vendre "
            "dans les 16 prochains jours, avec une fourchette de risque. L'application prévoit les ventes "
            "observées de J+1 à J+16 par couple (magasin, famille de produits) et fournit une médiane P50 et une "
            "bande P10/P90. Elle ne passe aucune commande : elle éclaire une décision humaine.",
            f"Les données sont réelles : le fichier train.csv du concours Kaggle « Store Sales – Time Series "
            f"Forecasting » (Corporación Favorita, Équateur). Pour tenir dans le budget du Learner Lab, le parcours "
            f"utilise le magasin {data['store']} et ses {data['series']} familles, du {data['start']} au "
            f"{data['end']}, soit {f"{data['rows']:,}".replace(',', ' ')} lignes (date, magasin, famille, ventes, nombre d'articles en "
            f"promotion). Le même code accepte les 54 magasins : seul le coût change.",
            "Le parcours mensuel (Step Functions retail-csv-training) importe le CSV déposé sous uploads/ avec "
            "Glue, rejoue le dernier jour observé dans Kafka sur EC2, le relaie par Firehose vers S3 et vérifie "
            "la livraison avant de lancer l'ETL Glue. SageMaker Pipelines calcule alors les features, entraîne, "
            "évalue indépendamment, applique le seuil de qualité, inscrit le modèle au registre puis valide un "
            "Batch Transform candidat avant de publier le manifeste actif.",
            "Le parcours quotidien (retail-csv-inference) reçoit le CSV du nouveau jour, le fait passer par la "
            "même chaîne Kafka → Firehose → Glue, prépare les features sur l'historique actif, lance le Batch "
            "Transform du modèle actif puis la finalisation : contrôle qualité, KPI Athena et rapport IA "
            "facultatif, avant de remplacer le manifeste par une écriture conditionnelle S3.",
        ]),
        ('2. Services AWS et substitutions du Learner Lab', [
            "S3 est le lac unique : uploads/, raw/ (JSON.gz Firehose), curated/ (Parquet dédupliqué), "
            "modèles, prévisions immuables sous forecast/runs/, qualité, KPI et rapports. Glue (PySpark) assure "
            "l'import CSV et l'ETL ; le catalogue Glue et Athena exposent les KPI du lot actif.",
            "SageMaker couvre le cycle ML : Processing (features, évaluation indépendante), Training Job "
            "LightGBM, Pipelines avec ConditionStep, Model Registry, Batch Transform pour les 16 horizons et "
            "endpoint serverless temps réel (v14 déployé et invoqué le 5 décembre 2026 : P10/P50/P90 identiques "
            "au lot Batch Transform). Un HPO SageMaker est disponible mais ne promeut jamais un modèle "
            "automatiquement.",
            f"Step Functions orchestre chaque parcours : un workflow parent lisible délègue à des sous-workflows "
            f"synchrones (entrée, Kafka/Firehose, entraînement-publication, finalisation). Les appels Glue, "
            f"SageMaker et Step Functions réessaient trois fois les erreurs passagères d'API, jamais un job "
            f"démarré puis en échec. EventBridge déclenche le mensuel (1er du mois, 02:00 UTC) et le quotidien "
            f"(04:00 UTC) ; les deux règles restent désactivées pour préserver le crédit. CloudWatch reçoit les "
            f"erreurs des parents et une alarme par parcours. Durées mesurées : entraînement "
            f"{num(train['duration_min'], 1)} min, inférence {num(infer['duration_min'], 1)} min, "
            f"essentiellement le démarrage des machines Glue et SageMaker.",
            "Substitutions imposées par le lab : MSK est refusé, Kafka open-source tourne sur EC2 (piloté par "
            "SSM) ; Bedrock n'est pas accessible, le LLM Hugging Face est hébergé sur SageMaker comme le "
            "prévoit le sujet ; QuickSight est hors lab, le dashboard Streamlit tourne sur un notebook "
            "SageMaker. Tous les services passent par l'unique LabRole.",
        ]),
        ('3. Modèle et choix des hyperparamètres', [
            "Le modèle est un LightGBM global, partagé par toutes les séries, en stratégie directe : un booster "
            "par horizon (16), plus deux boosters quantiles P10 et P90 par horizon, soit 48 boosters. La "
            "stratégie directe évite d'accumuler les erreurs d'une prévision récursive. L'objectif du point "
            "central est la régression quantile à 0,5 (médiane), cohérente avec la métrique WAPE.",
            "Features disponibles à l'origine t uniquement : retards 1/7/14/21/28/35 jours, moyennes et "
            "écarts-types glissants 7/14/28 jours, maximum 14 jours, promotion du jour, calendrier de l'origine "
            "et de la date cible (jour de semaine, mois, saisonnalité annuelle). Les jours absents restent "
            "inconnus et ne sont jamais imputés à zéro. Le découpage est temporel et purgé : test sur les 28 "
            "dernières origines, validation sur les 56 précédentes, sans cible qui franchit une frontière.",
            "Hyperparamètres : learning rate 0,05, 63 feuilles, 40 exemples minimum par feuille, sous-échantillonnage "
            "0,8 des lignes et colonnes, régularisation L2 = 1, au plus 400 arbres avec arrêt anticipé après 40 "
            "itérations sans gain sur la validation. Des arbres plus petits (15 feuilles, learning rate 0,03) "
            f"ont été testés : WAPE {num(ablation['small_trees_full']['wape'])} contre "
            f"{num(ablation['full_history']['wape'])}, donc rejetés.",
            f"Le levier décisif a été l'historique. Le modèle v{prev['version']} n'avait vu qu'un an "
            f"(WAPE {num(prev['test_wape'])}, baseline {num(prev['baseline_wape'])} : pas de gain). Avec tout "
            f"l'historique du magasin (2013-2017), les arbres apprennent les saisonnalités et les effets de "
            f"promotion : WAPE {num(m['test_wape'])}. Un retard annuel (lag 364) n'apporte rien de plus "
            f"(WAPE {num(ablation['yearly_lag']['wape'])}) et n'a pas été retenu.",
            f"Les quantiles bruts couvraient seulement {pct(prev['coverage_80'])} des ventes pour 80 % visé. "
            "Une calibration conforme (CQR) calcule sur la validation, pour chaque horizon, la marge qui ramène "
            "la couverture au niveau nominal ; elle est stockée dans l'artefact et appliquée au serving comme à "
            "l'évaluation indépendante.",
        ]),
        ('4. Évaluation et résultats', [
            f"Sur les 16 horizons, le WAPE moyen test du modèle actif est {num(m['test_wape'])} contre "
            f"{num(m['baseline_wape'])} pour la baseline saisonnière (même jour de semaine, dernière valeur "
            f"connue), soit un gain de {pct(gain)}. Le modèle bat la baseline sur {wins} horizons sur 16. "
            f"RMSLE moyen {num(m['test_rmsle'])}, biais {pct(m['test_bias'])}.",
            f"La bande P10/P90 couvre {pct(m['test_coverage_80'])} des ventes du test pour 80 % nominal, avec "
            f"une largeur moyenne de {num(m['test_interval_width'], 1)} unités contre "
            f"{num(prev['interval_width'], 1)} pour l'ancien modèle : plus juste et plus étroite. Une couverture "
            "moyenne n'est pas une garantie série par série, et on ne somme pas des P90 quotidiens pour obtenir "
            "un P90 cumulé.",
            backtest_paragraph(),
            "L'étape Processing d'évaluation recharge les boosters et recalcule WAPE, RMSLE, couverture et "
            "pinball loss sur ses propres features ; le seuil (WAPE moyen ≤ 0,45) n'approuve que si ce recalcul "
            "est complet. La publication du manifeste deployment/active.json est conditionnelle (IfMatch) : une "
            "exécution concurrente ou une sortie invalide laisse l'ancien modèle actif.",
            f"Dernière vérification dans le lab ({ev['date']}) : entraînement {train['execution']} "
            f"{train['status']}, modèle v{train['model_package_version']} approuvé ; inférence "
            f"{infer['execution']} {infer['status']}, {infer['forecast_rows']} prévisions "
            f"({data['series']} séries × 16 jours) à partir du {infer['origin_date']}, contrôle qualité "
            f"{infer['quality_status']}.",
        ]),
        ('5. Intégration du LLM et de l’agent', [
            "Le LLM ne calcule aucune prévision. L'agent est un graphe LangGraph à deux nœuds (agent ⇄ outils) : "
            "le LLM choisit parmi six outils LangChain en lecture seule — volumes par horizon, qualité du lot, "
            "largeurs P10/P90, séries principales, recherche dans les documents et journaux internes, et "
            "prévision P10/P50/P90 d'une série demandée en temps réel à l'endpoint SageMaker du modèle actif "
            "(option --live-endpoint), avec repli tracé sur le lot Batch Transform si l'endpoint est absent. "
            "Exécution du 6 décembre 2026 avec le LLM du lab : prévision servie par l'endpoint "
            "(source « endpoint »), trace dans docs/evidence/agent_live_2026-12-06.*.",
            "Le graphe est borné (7 pas, limite de récursion), chaque appel d'outil est validé et tracé, et le "
            "rapport final ne peut citer que des chiffres présents dans les observations. Aucune action "
            "d'écriture ni commande n'est exposée. La trace JSON accompagne le rapport pour l'audit.",
            "Le modèle de langage est Qwen2.5-0.5B-Instruct servi par le conteneur Hugging Face sur un endpoint "
            "SageMaker (Bedrock inaccessible). Dans le parcours quotidien, ai_report=true produit le rapport "
            "avant publication ; l'endpoint n'est jamais créé implicitement, ce qui maîtrise le coût. En local, "
            "le même graphe fonctionne avec Ollama.",
        ]),
        ('6. Dashboard, exploitation et limites', [
            "Le dashboard Streamlit, hébergé sur le notebook SageMaker, lit le manifeste actif : prévu vs "
            "réalisé, bande P10/P90, signaux de dérive, liste des risques de rupture, KPI Athena, version du "
            "modèle, et un chat qui interroge l'agent sur le lot affiché. Vérifié dans un navigateur le "
            "6 décembre 2026 sur le lot v14 (capture docs/evidence/dashboard_2026-12-06.png).",
            f"Reproduction : make setup, make aws-workflows-up, dépôt du CSV sous uploads/, puis exécution de "
            f"retail-csv-training et retail-csv-inference depuis la console. La suite de {ev['tests']} tests "
            "tourne sans AWS, Docker ni Kafka réels.",
            "Limites : un seul magasin pour le budget ; la cible est la vente observée, pas la demande perdue "
            "pendant les ruptures ; les jours fériés équatoriens ne sont pas encore fournis au modèle ; Model "
            "Monitor n'est pas déployé ; le petit LLM impose un rapport court et vérifié. Après la démonstration, "
            "il faut arrêter l'instance EC2 Kafka, le notebook et tout endpoint.",
        ]),
    ], [
        ('WAPE moyen modèle (16 horizons)', num(m['test_wape'])),
        ('WAPE baseline saisonnière', num(m['baseline_wape'])),
        ('Gain relatif / horizons gagnés', f'{pct(gain)} / {wins} sur 16'),
        ('Couverture P10/P90 (80 % visé)', pct(m['test_coverage_80'])),
        ('Ancien modèle v%s (1 an)' % prev['version'],
         f"WAPE {num(prev['test_wape'])}, couverture {pct(prev['coverage_80'])}"),
        ('Données', f"Favorita magasin {data['store']}, {data['series']} familles, {data['start']} → {data['end']}"),
        ('Prévisions publiées', f"{infer['forecast_rows']} (origine {infer['origin_date']})"),
    ]


def write_markdown(ev):
    """Version Markdown du rapport (docs/rapport_final.md), même texte que les PDF."""
    body, _ = sections(ev)
    markdown = f"# Rapport final - Retail ML Forecasting\n\nValidation AWS du {ev['date']} (Favorita).\n\n"
    for title, paragraphs in body:
        markdown += '## ' + title + '\n\n' + '\n\n'.join(paragraphs) + '\n\n'
    (ROOT / 'docs/rapport_final.md').write_text(markdown.rstrip() + '\n', encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, default=EVIDENCE)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args(argv)
    ev = json.loads(args.evidence.read_text(encoding='utf-8'))
    if ev['training']['status'] != 'SUCCEEDED' or ev['inference']['status'] != 'SUCCEEDED':
        raise ValueError('ne pas exporter un rapport final avant la réussite des workflows')
    body, summary = sections(ev)
    chart = horizon_chart(ev)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    font = Path('/usr/share/fonts/truetype/dejavu')
    pdfmetrics.registerFont(TTFont('DejaVu', str(font / 'DejaVuSans.ttf')))
    pdfmetrics.registerFont(TTFont('DejaVu-Bold', str(font / 'DejaVuSans-Bold.ttf')))
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name='RetailBody', fontName='DejaVu', fontSize=10,
                              leading=15, spaceAfter=10, alignment=TA_LEFT))
    styles.add(ParagraphStyle(name='RetailTitle', fontName='DejaVu-Bold', fontSize=30,
                              leading=38, spaceAfter=22, textColor=colors.HexColor('#15394f')))
    styles.add(ParagraphStyle(name='RetailHeading', fontName='DejaVu-Bold', fontSize=17,
                              leading=23, spaceBefore=12, spaceAfter=14, textColor=colors.HexColor('#15394f')))
    styles.add(ParagraphStyle(name='RetailSmall', fontName='DejaVu', fontSize=8,
                              leading=12, spaceAfter=8))
    story = [Spacer(1, 24 * mm), Paragraph('Retail ML Forecasting', styles['RetailTitle']),
             Paragraph('Projet 4 - Rapport technique final', styles['RetailHeading']),
             Paragraph('Prévision des ventes J+1 à J+16 sur AWS Academy Learner Lab', styles['RetailBody']),
             Paragraph(f"Données réelles Favorita - validation AWS du {ev['date']}", styles['RetailBody']),
             Spacer(1, 12 * mm)]
    table = Table([[Paragraph(escape(a), styles['RetailBody']), Paragraph(escape(b), styles['RetailBody'])]
                   for a, b in summary], colWidths=[78 * mm, 93 * mm])
    table.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#eff4f7')),
                               ('VALIGN', (0, 0), (-1, -1), 'TOP'), ('LEFTPADDING', (0, 0), (-1, -1), 12),
                               ('TOPPADDING', (0, 0), (-1, -1), 8), ('BOTTOMPADDING', (0, 0), (-1, -1), 2)]))
    story += [table, PageBreak()]
    for title, paragraphs in body:
        story.append(Paragraph(escape(title), styles['RetailHeading']))
        for text in paragraphs:
            story.append(Paragraph(escape(text), styles['RetailBody']))
        if title.startswith('4.'):
            story += [Image(str(chart), width=174 * mm, height=174 * mm * 2.7 / 7.2),
                      Paragraph('WAPE test par horizon : modèle actif, ancien modèle et baseline saisonnière.',
                                styles['RetailSmall'])]
    story += [PageBreak(), Paragraph('Annexe - Architecture et preuves', styles['RetailHeading'])]
    path = ROOT / 'docs/diagrams/architecture.png'
    from PIL import Image as PILImage
    with PILImage.open(path) as img:
        w, h = img.size
    story += [Image(str(path), width=174 * mm, height=174 * mm * h / w), Spacer(1, 4 * mm)]
    for key in ('training', 'inference'):
        proof = ev[key]
        story.append(Paragraph(escape(f"{key} : {proof['execution']} - {proof['status']} - "
                                      f"{num(proof['duration_min'], 1)} min"), styles['RetailSmall']))
    story.append(Paragraph(escape(f'Preuves détaillées : {args.evidence.relative_to(ROOT)}'), styles['RetailSmall']))
    refs = [('Kaggle - Store Sales, Time Series Forecasting (Favorita)',
             'https://www.kaggle.com/competitions/store-sales-time-series-forecasting'),
            ('LightGBM - paramètres et objectifs quantiles', 'https://lightgbm.readthedocs.io/en/stable/Parameters.html'),
            ('Romano et al. 2019 - Conformalized Quantile Regression', 'https://arxiv.org/abs/1905.03222'),
            ('LangGraph - graphes d’agents', 'https://langchain-ai.github.io/langgraph/'),
            ('AWS - SageMaker avec Step Functions', 'https://docs.aws.amazon.com/step-functions/latest/dg/connect-sagemaker.html'),
            ('AWS - écritures conditionnelles S3', 'https://docs.aws.amazon.com/AmazonS3/latest/userguide/conditional-writes.html')]
    story += [Paragraph('Références', styles['RetailHeading'])]
    for title, url in refs:
        story.append(Paragraph(f'<link href="{url}" color="#155c90">{escape(title)}</link>', styles['RetailSmall']))

    def page(canvas, doc):
        canvas.setFont('DejaVu', 8)
        canvas.setFillColor(colors.HexColor('#526677'))
        canvas.drawString(18 * mm, 12 * mm, f"Projet 4 - Retail ML Forecasting | {ev['date']}")
        canvas.drawRightString(A4[0] - 18 * mm, 12 * mm, str(doc.page))
    doc = SimpleDocTemplate(str(args.out), pagesize=A4, rightMargin=18 * mm, leftMargin=18 * mm,
                            topMargin=18 * mm, bottomMargin=22 * mm,
                            title='Projet 4 - Retail ML Forecasting', author='Projet 4')
    doc.build(story, onFirstPage=page, onLaterPages=page)
    write_markdown(ev)
    print(args.out)


if __name__ == '__main__':
    main()

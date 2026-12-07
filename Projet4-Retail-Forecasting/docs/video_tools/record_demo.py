"""Enregistre la démo du dashboard local (frames CDP + journal d'événements).

Usage : <venv playwright>/bin/python docs/video_tools/record_demo.py <dossier_frames> <mask.js>
Prérequis : dashboard local sur http://localhost:8599 (python -m streamlit run ... --server.port 8599),
identifiants du lab valides, endpoint LLM retail-llm-hf existant, Google Chrome installé.
"""
import base64, json, sys, time
from pathlib import Path
from playwright.sync_api import sync_playwright

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
MASK = Path(sys.argv[2]).read_text()
W, H = 1440, 810

OVERLAY = r"""
(() => {
  const css = `
    [data-testid=stToolbar], [data-testid=stAppDeployButton], [data-testid=stDecoration],
    [data-testid=stStatusWidget] { visibility: hidden !important; }
    #__cur { position: fixed; z-index: 99999; width: 22px; height: 22px; margin: -11px 0 0 -11px;
      border-radius: 50%; background: rgba(217,72,43,.25); border: 2px solid #D9482B;
      pointer-events: none; transition: transform .12s; }
    #__cur.down { transform: scale(.7); background: rgba(217,72,43,.55); }
    #__cap { position: fixed; z-index: 99998; left: calc(50% + 150px); bottom: 118px; pointer-events: none; transform: translateX(-50%);
      max-width: 1040px; padding: 12px 22px 12px 18px; background: #14213D; color: #F5F1EA;
      border-left: 5px solid #D9482B; border-radius: 4px; font: 500 21px/1.35 'Lato', sans-serif;
      box-shadow: 0 6px 24px rgba(20,33,61,.28); opacity: 0; transition: opacity .35s; }
    #__cap b { color: #F2C14E; font-weight: 700; }
    #__cap.on { opacity: 1; }`;
  const boot = () => {
    if (document.getElementById('__cur')) return;
    const s = document.createElement('style'); s.textContent = css; document.head.appendChild(s);
    const c = document.createElement('div'); c.id = '__cur'; c.style.left = '720px'; c.style.top = '400px';
    document.body.appendChild(c);
    const k = document.createElement('div'); k.id = '__cap'; document.body.appendChild(k);
    addEventListener('mousemove', e => { c.style.left = e.clientX + 'px'; c.style.top = e.clientY + 'px'; }, true);
    addEventListener('mousedown', () => c.classList.add('down'), true);
    addEventListener('mouseup', () => c.classList.remove('down'), true);
    window.__cap = (t) => { if (!t) { k.classList.remove('on'); return; }
      k.classList.remove('on'); setTimeout(() => { k.innerHTML = t; k.classList.add('on'); }, 180); };
  };
  document.readyState === 'loading' ? document.addEventListener('DOMContentLoaded', boot) : boot();
})();
"""

frames, events = [], []
t_start = None


def mark(name):
    events.append({"t": time.time() - t_start, "event": name})


with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome")
    page = browser.new_page(viewport={"width": W, "height": H})
    page.add_init_script(MASK)
    page.add_init_script(OVERLAY)
    page.goto("http://localhost:8599/")
    page.wait_for_selector("text=Prévu vs réalisé", timeout=180000)
    time.sleep(4)
    page.evaluate("document.activeElement && document.activeElement.blur()")
    page.evaluate("() => { const h = document.querySelector('h1'); h.scrollIntoView({block:'start'}); }")
    time.sleep(1.5)

    cdp = page.context.new_cdp_session(page)

    def on_frame(ev):
        idx = len(frames)
        (OUT / f"f{idx:05d}.jpg").write_bytes(base64.b64decode(ev["data"]))
        frames.append({"i": idx, "ts": ev["metadata"]["timestamp"]})
        cdp.send("Page.screencastFrameAck", {"sessionId": ev["sessionId"]})

    cdp.on("Page.screencastFrame", on_frame)
    t_start = time.time()
    cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 92, "maxWidth": W, "maxHeight": H,
                                      "everyNthFrame": 1})

    def cap(text, hold):
        page.evaluate("t => window.__cap(t)", text)
        page.wait_for_timeout(int(hold * 1000))

    def glide(x, y, steps=30):
        page.mouse.move(x, y, steps=steps)

    def scroll_to(text, block="start"):
        page.evaluate("""([s, b]) => { const e = [...document.querySelectorAll('h1,h2,h3')]
            .find(x => x.innerText.includes(s)); e.scrollIntoView({behavior:'smooth', block:b}); }""",
                      [text, block])
        page.wait_for_timeout(1300)

    mark("start")
    page.evaluate("document.activeElement && document.activeElement.blur()")
    scroll_to("Prévision de la demande")
    page.wait_for_timeout(600)
    glide(700, 200)
    cap("Dashboard Streamlit : il lit le <b>lot actif</b> publié par le pipeline AWS (S3 + manifeste).", 5.5)
    glide(760, 175, 25)
    cap("Modèle actif <b>v14</b> · données réelles Kaggle Favorita · magasin 1, 33 familles, origine 15 août 2017.", 6)
    glide(90, 570, 35)
    cap("WAPE du test indépendant : <b>12,0 %</b> contre <b>14,5 %</b> pour la baseline saisonnière.", 6)
    glide(150, 330, 25)
    cap("16 horizons, J+1 à J+16 : 48 boosters LightGBM (P10, P50, P90 par horizon).", 5)

    scroll_to("Prévu vs réalisé")
    mark("series")
    cap("Une famille : 120 jours de ventes réelles, puis la prévision médiane J+1…J+16.", 3)
    box = page.locator("[data-testid=stSelectbox]").first.bounding_box()
    glide(box["x"] + 200, box["y"] + box["height"] - 18, 25)
    page.mouse.down(); page.mouse.up()
    page.wait_for_timeout(700)
    page.keyboard.type("DAIRY", delay=110)
    page.wait_for_timeout(500)
    page.keyboard.press("Enter")
    page.wait_for_timeout(2500)
    chart = page.locator("[data-testid=stPlotlyChart]").first.bounding_box()
    cap("Zoom sur les 16 jours prévus (glisser sur le graphique).", 1.2)
    y0 = chart["y"] + chart["height"] * 0.55
    glide(chart["x"] + chart["width"] * 0.70, y0, 30)
    page.mouse.down()
    page.mouse.move(chart["x"] + chart["width"] * 0.985, y0 + 10, steps=35)
    page.mouse.up()
    page.wait_for_timeout(1500)
    glide(chart["x"] + chart["width"] * 0.80, chart["y"] + chart["height"] * 0.45, 30)
    cap("Bande <b>P10/P90</b> calibrée (CQR) : 80 % visé, <b>78,6 %</b> mesuré sur le test.", 5)
    glide(chart["x"] + chart["width"] * 0.90, chart["y"] + chart["height"] * 0.5, 30)
    page.wait_for_timeout(1500)
    glide(chart["x"] + chart["width"] * 1.25, chart["y"] + chart["height"] * 0.45, 20)
    cap("Moyenne prévue contre moyenne réalisée sur 28 jours : un écart fort signale un pic ou une dérive.", 5)

    scroll_to("Top 10")
    mark("top10")
    glide(760, 420, 30)
    cap("Volumes prévus par famille sur les 16 jours, agrégés depuis le même lot.", 5)
    scroll_to("Séries à surveiller")
    glide(900, 330, 30)
    cap("Familles irrégulières à surveiller : aide à la décision, <b>aucune commande automatique</b>.", 5.5)

    scroll_to("Discuter avec", "start")
    mark("chat")
    cap("Agent LangGraph : le LLM choisit des <b>outils en lecture seule</b>, au plus 7 pas, trace auditable.", 4.5)
    inp = page.get_by_placeholder("Exemple")
    ib = inp.bounding_box()
    glide(ib["x"] + 220, ib["y"] + ib["height"] / 2, 30)
    page.mouse.down(); page.mouse.up()
    page.keyboard.type("Le modèle fait-il mieux que la baseline ?", delay=55)
    page.wait_for_timeout(600)
    page.keyboard.press("Enter")
    mark("chat_sent")
    cap("Question envoyée au LLM Qwen2.5 servi par un <b>endpoint SageMaker serverless</b>.", 1)
    page.wait_for_selector("[data-testid=stChatMessage] >> nth=1", timeout=240000)
    page.wait_for_function("!document.querySelector('[data-testid=stStatusWidget] [data-testid=stSpinner], "
                           "[data-testid=stChatMessage] [data-testid=stSpinner]')", timeout=240000)
    page.wait_for_timeout(800)
    mark("chat_done")
    page.evaluate("() => { const m = [...document.querySelectorAll('[data-testid=stChatMessage]')].pop();"
                  " m.scrollIntoView({behavior:'smooth', block:'center'}); }")
    page.wait_for_timeout(1200)
    cap("Réponse chiffrée tirée des outils (WAPE 11,99 % contre 14,46 %), sans prétendre à une cause.", 6)
    exp = page.locator("[data-testid=stChatMessage] [data-testid=stExpander] summary").last
    eb = exp.bounding_box()
    glide(eb["x"] + 120, eb["y"] + eb["height"] / 2, 25)
    page.mouse.down(); page.mouse.up()
    page.wait_for_timeout(900)
    page.evaluate("""() => { const s = [...document.querySelectorAll('[data-testid=stChatMessage] [data-testid=stExpander] summary')].pop();
        s.scrollIntoView({behavior:'smooth', block:'start'}); }""")
    page.wait_for_timeout(1000)
    cap("Observations et sources consultées : chaque chiffre est traçable.", 5)
    cap("", 0.6)
    mark("end")
    cdp.send("Page.stopScreencast")
    page.wait_for_timeout(300)
    answers = page.locator("[data-testid=stChatMessage]").all_inner_texts()
    browser.close()

(OUT / "frames.json").write_text(json.dumps({"frames": frames, "events": events, "answers": answers,
                                             "t_start_epoch": t_start}, ensure_ascii=False, indent=1))
print(json.dumps(events), len(frames))
print(answers)

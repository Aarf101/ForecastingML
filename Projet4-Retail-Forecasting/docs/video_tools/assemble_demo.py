"""Monte la vidéo de démo 2 min : diapositives légendées + capture du dashboard.

Usage : <venv playwright>/bin/python docs/video_tools/assemble_demo.py <dossier_frames> <dossier_diapos_png> <sortie.mp4>
Diapos : pdftoppm -png -scale-to-x 1440 -scale-to-y 810 output/pdf/slides.pdf <dossier>/s
"""
import json, subprocess, sys
from pathlib import Path
from playwright.sync_api import sync_playwright

REC = Path(sys.argv[1]); STILLS = Path(sys.argv[2]); OUT = Path(sys.argv[3])
TOTAL = 120.0
W, H = 1440, 810
WORK = REC.parent / "work"; WORK.mkdir(exist_ok=True)

CARD = """<html><body style="margin:0;width:%dpx;height:%dpx;overflow:hidden;background:#F5F1EA">
<img src="file://%s" style="width:%dpx;height:%dpx;display:block">
<div style="position:fixed;left:50%%;bottom:34px;transform:translateX(-50%%);max-width:1120px;
 padding:12px 22px 12px 18px;background:#14213D;color:#F5F1EA;border-left:5px solid #D9482B;border-radius:4px;
 font:500 21px/1.35 Lato,sans-serif;box-shadow:0 6px 24px rgba(20,33,61,.28)">%s</div></body></html>"""

cards = [
    ("s-1.png", 6.0, ""),
    ("s-3.png", 9.0, "Pipeline : CSV ou Kafka EC2 → Firehose → Glue → SageMaker Pipeline "
                     "(entraînement, évaluation, registre) → Batch Transform → S3 → dashboard."),
]
# Couverture et diapo résultats sans légende : leur propre texte suffit.
end_card = ("s-6.png", "")

with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome")
    pg = b.new_page(viewport={"width": W, "height": H})
    rendered = []
    for name, _dur, text in cards + [(end_card[0], 0, end_card[1])]:
        html = WORK / f"card_{name}.html"
        page_html = CARD % (W, H, (STILLS / name).resolve(), W, H, text)
        if not text:
            page_html = page_html.split("<div")[0] + "</body></html>"
        html.write_text(page_html)
        pg.goto(f"file://{html}")
        pg.wait_for_timeout(300)
        png = WORK / f"card_{name}"
        png = png.with_suffix(".jpg")
        pg.screenshot(path=str(png), type="jpeg", quality=95)
        rendered.append(png)
    b.close()

meta = json.loads((REC / "frames.json").read_text())
ev = {e["event"]: e["t"] for e in meta["events"]}
t0 = meta["t_start_epoch"]
frames = [(f["i"], f["ts"] - t0) for f in meta["frames"]]
cut_a, cut_b = ev["chat_sent"] + 2.5, ev["chat_done"] - 0.3
end_t = ev["end"]

kept = []
for idx, (i, t) in enumerate(frames):
    nxt = frames[idx + 1][1] if idx + 1 < len(frames) else end_t
    lo, hi = max(t, 0.0), min(nxt, end_t)
    segs = [(lo, min(hi, cut_a)), (max(lo, cut_b), hi)]
    dur = sum(max(0.0, e - s) for s, e in segs)
    if dur > 0:
        kept.append((i, dur))
dash = sum(d for _, d in kept)
intro = sum(d for _, d, _ in cards)
end_dur = TOTAL - intro - dash
assert end_dur >= 5, (dash, end_dur)
badge_at = intro + cut_a

lines = ["ffconcat version 1.0"]
for png, (_n, d, _t) in zip(rendered[:2], cards):
    lines += [f"file '{png}'", f"duration {d:.4f}"]
for i, d in kept:
    lines += [f"file '{(REC / f'f{i:05d}.jpg').resolve()}'", f"duration {d:.4f}"]
lines += [f"file '{rendered[2]}'", f"duration {end_dur:.4f}", f"file '{rendered[2]}'"]
(WORK / "list.txt").write_text("\n".join(lines) + "\n")
(WORK / "badge.txt").write_text("Attente de l'endpoint serverless (≈ 1 min) coupée au montage")

font = subprocess.run(["fc-match", "-f", "%{file}", "Lato:bold"], capture_output=True, text=True).stdout
vf = (f"scale={W}:{H}:force_original_aspect_ratio=decrease,pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=0xF5F1EA,"
      f"fps=30,format=yuv420p,"
      f"drawtext=fontfile='{font}':textfile='{WORK / 'badge.txt'}':fontsize=19:fontcolor=0x14213D:"
      f"box=1:boxcolor=0xF2C14E@0.95:boxborderw=10:x=(w-tw)/2+150:y=36:"
      f"enable='between(t,{badge_at:.2f},{badge_at + 3.2:.2f})'")
subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(WORK / "list.txt"),
                "-vf", vf, "-t", f"{TOTAL}", "-c:v", "libx264", "-preset", "slow", "-crf", "20",
                "-movflags", "+faststart", str(OUT)], check=True)
print(json.dumps({"intro": intro, "dashboard": round(dash, 2), "end": round(end_dur, 2),
                  "cut": [round(cut_a, 1), round(cut_b, 1)], "badge_at": round(badge_at, 1)}))

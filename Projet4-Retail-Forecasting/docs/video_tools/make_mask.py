"""Écrit le script navigateur qui masque bucket et compte AWS pendant l'enregistrement.

Usage : .venv/bin/python docs/video_tools/make_mask.py /chemin/hors/depot/mask.js
Le fichier produit contient les identifiants réels : ne jamais le committer.
"""
import argparse
import json

import boto3

from retail_forecast.config import SETTINGS

TEMPLATE = """(() => {
  const subs = %s;
  const fix = (root) => { if (!root) return;
    const w = document.createTreeWalker(root, NodeFilter.SHOW_TEXT); let n;
    while ((n = w.nextNode())) { let t = n.nodeValue;
      for (const [a, b] of subs) t = t.split(a).join(b);
      if (t !== n.nodeValue) n.nodeValue = t; } };
  new MutationObserver(() => fix(document.body)).observe(document, {subtree: true, childList: true, characterData: true});
  document.addEventListener('DOMContentLoaded', () => fix(document.body));
})();"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", help="fichier JS à écrire, hors du dépôt")
    args = parser.parse_args()
    account = boto3.client("sts").get_caller_identity()["Account"]
    subs = [["s3://" + SETTINGS.bucket, "s3://<bucket>"], [SETTINGS.bucket, "<bucket>"], [account, "<compte>"]]
    with open(args.output, "w", encoding="utf-8") as handle:
        handle.write(TEMPLATE % json.dumps(subs))


if __name__ == "__main__":
    main()

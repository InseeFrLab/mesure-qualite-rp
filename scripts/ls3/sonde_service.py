"""Le service de modeles repond-il VRAIMENT ? Deux appels legers, aucune image envoyee :
  1. la liste des modeles (le service et la cle marchent, gemma est connu) ;
  2. une toute petite question texte a gemma (1 mot de reponse) : le modele lui-meme repond.
Code de sortie 0 si les deux marchent ; 1 sinon.
Adresses : celles de ~/work/config_ls3/ls3.yaml et configs/lecture.yaml sur insee.fr (ou SONDE_URL).
Usage : /tmp/mqrp-venv/bin/python ~/work/outils_ls3/sonde_service.py [-v]
"""
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

bavard = "-v" in sys.argv
cle = os.environ.get("OPENAI_API_KEY", "")
if not cle:
    print("sonde : cle absente (OPENAI_API_KEY)")
    sys.exit(1)
candidats = [os.environ["SONDE_URL"]] if os.environ.get("SONDE_URL") else []
for f in [Path.home() / "work/config_ls3/ls3.yaml", Path.home() / "work/depot-gitlab/configs/lecture.yaml"]:
    if f.exists():
        candidats += re.findall(r"https?://[^\s\"'#]+", f.read_text())
bases = []
for u in candidats:
    u = u.rstrip("/")
    if "insee.fr" not in u or "mlflow" in u or "minio" in u or "nexus" in u:
        continue
    for fin in ("/chat/completions", "/models"):
        if u.endswith(fin):
            bases.append(u[: -len(fin)])


def appel(url, donnees=None):
    entetes = {"Authorization": f"Bearer {cle}"}
    corps = None
    if donnees is not None:
        entetes["Content-Type"] = "application/json"
        corps = json.dumps(donnees).encode()
    r = urllib.request.urlopen(urllib.request.Request(url, data=corps, headers=entetes), timeout=90)
    return r.status, json.loads(r.read().decode("utf-8", "replace"))


for base in dict.fromkeys(bases):
    try:
        statut, modeles = appel(base + "/models")
        noms = [m.get("id", "") for m in (modeles.get("data", modeles) if isinstance(modeles, dict) else modeles)
                if isinstance(m, dict)]
        gemma = next((n for n in noms if "gemma" in n.lower()), None)
        if bavard:
            print(f"  {base}/models : HTTP {statut}, {len(noms)} modeles, gemma : {gemma or 'absent'}")
        if not gemma:
            continue
        statut, rep = appel(base + "/chat/completions", {"model": gemma, "max_tokens": 3, "temperature": 0,
                                                       "messages": [{"role": "user", "content": "Reponds seulement : OK"}]})
        texte = str(rep.get("choices", [{}])[0].get("message", {}).get("content", ""))[:20]
        if bavard:
            print(f"  {base}/chat/completions : HTTP {statut}, reponse « {texte} »")
        if statut == 200 and texte.strip():
            print(f"sonde : service OK ({gemma} repond)")
            sys.exit(0)
    except Exception as e:  # noqa: BLE001
        if bavard:
            print(f"  {base} : {type(e).__name__} {str(e)[:150]}")
print(f"sonde : service INDISPONIBLE ({len(set(bases))} adresse(s) essayee(s))")
sys.exit(1)

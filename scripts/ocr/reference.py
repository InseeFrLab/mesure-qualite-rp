"""Reference d'un modele OCR BRUT (sans ajustement) sur les lignes de test du jeu OCR (LS12), sur processeur ou GPU.

Le modele vient de Nexus (script de l'equipe datascience download-hf-model-nexus.sh), dans /tmp/modeles/<nom>.
Les lignes et les images viennent du jeu OCR (jeux/ocr/lignes.csv, colonnes partie / image_s3 / texte / champ).
Mesure par champ : taux exact (intervalle de Wilson), CER, part de lectures vides ; meme normalisation que le banc HTR
(majuscules, sans accents) et memes regles que l'evaluation (chiffres egaux : "05" = "5").
Sorties (donnees reelles : restent sur LS3) : resultats/ocr_reference/<modele>/predictions.csv et mesure.csv, et un run
MLflow "ocr-reference-<modele>" (metriques par champ, mesure.csv, detail/predictions.csv).

Usage (dans le Jupyter, en arriere-plan) :
  python scripts/ocr/reference.py --modele microsoft/trocr-base-handwritten --threads 32
  options : --partie test | --limite 200 (essai court) | --batch 16 | --appareil cpu|cuda
"""
from __future__ import annotations

import argparse
import io
import math
import os
import re
import subprocess
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path

SCRIPT_NEXUS = Path.home() / "work/outils_ls3/datascience/download-hf-model-nexus.sh"


# ---------------------------------------------------------------- fonctions pures (testees)
def normaliser(texte) -> str:
    """Majuscules, sans accents, espaces simplifies (comme perception/banc_htr.py)."""
    t = unicodedata.normalize("NFKD", str(texte or "")).encode("ascii", "ignore").decode().upper()
    t = re.sub(r"[^A-Z0-9' -]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def distance(a: str, b: str) -> int:
    prec = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cour = [i]
        for j, y in enumerate(b, 1):
            cour.append(min(prec[j] + 1, cour[j - 1] + 1, prec[j - 1] + (x != y)))
        prec = cour
    return prec[-1]


def juste(lu: str, attendu: str) -> bool:
    return lu == attendu or (lu.isdigit() and attendu.isdigit() and int(lu) == int(attendu))


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return float("nan"), float("nan")
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(100 * (c - m), 1), round(100 * (c + m), 1)


def mesurer(t):
    """t : DataFrame champ, attendu, lu (deja normalises) -> une ligne par champ + TOUS."""
    import pandas as pd

    ok = [juste(a, b) for a, b in zip(t.lu, t.attendu)]
    t = t.assign(ok=ok, dist=[0 if o else distance(a, b) for o, a, b in zip(ok, t.lu, t.attendu)],
                 long=[max(len(b), 1) for b in t.attendu])
    lignes = []
    for champ, g in list(t.groupby("champ")) + [("TOUS", t)]:
        k, n = int(g.ok.sum()), len(g)
        bas, haut = wilson(k, n)
        lignes.append({"champ": champ, "n": n, "justes": k, "taux_pct": round(100 * k / n, 1) if n else None,
                       "ic_bas": bas, "ic_haut": haut, "cer_pct": round(100 * g.dist.sum() / g.long.sum(), 2),
                       "vides_pct": round(100 * (g.lu == "").mean(), 1)})
    return pd.DataFrame(lignes)


# ---------------------------------------------------------------- modele
def recuperer_modele(nom: str) -> Path:
    """Le modele de Nexus, par le script de l'equipe datascience (une seule fois par service)."""
    d = Path("/tmp/modeles") / nom
    if not (d / "config.json").exists():
        d.mkdir(parents=True, exist_ok=True)
        subprocess.run(["bash", str(SCRIPT_NEXUS), nom], cwd=d, check=True, stdout=subprocess.DEVNULL)
        (d / "model.tar.gz").unlink(missing_ok=True)
    if not (d / "tokenizer.json").exists() and (d / "vocab.json").exists() and (d / "merges.txt").exists():
        from tokenizers import ByteLevelBPETokenizer      # transformers 5 ne convertit plus vocab.json + merges.txt

        ByteLevelBPETokenizer.from_file(str(d / "vocab.json"), str(d / "merges.txt")).save(str(d / "tokenizer.json"))
    return d


def main(argv=None):
    import pandas as pd
    import torch
    from PIL import Image
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    from mesure_qualite.chaine import suivi_mlflow
    from mesure_qualite.chaine.etape import configuration, connexion

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modele", required=True)
    p.add_argument("--partie", default="test")
    p.add_argument("--limite", type=int, default=None)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--threads", type=int, default=32)
    p.add_argument("--appareil", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(argv)
    torch.set_num_threads(a.threads)

    fs, cfg = connexion(), configuration()
    racine = cfg["racine_complete"]
    t = pd.read_csv(io.BytesIO(fs.cat(f"{racine}/jeux/ocr/lignes.csv")), dtype=str).fillna("")
    t = t[t.partie == a.partie].reset_index(drop=True)
    if a.limite:
        t = t.groupby("champ").head(max(1, a.limite // t.champ.nunique())).reset_index(drop=True)
    print(f"[reference] {a.modele} | partie {a.partie} : {len(t)} lignes | {a.appareil}, {a.threads} threads, lots de {a.batch}")

    d = recuperer_modele(a.modele)
    proc = TrOCRProcessor.from_pretrained(str(d))
    modele = VisionEncoderDecoderModel.from_pretrained(str(d)).to(a.appareil).eval()

    lus, t0 = [], time.time()
    for i in range(0, len(t), a.batch):
        morceau = t.iloc[i:i + a.batch]
        images = [Image.open(io.BytesIO(fs.cat(u.replace("s3://", "")))).convert("RGB") for u in morceau.image_s3]
        with torch.no_grad():
            px = proc(images=images, return_tensors="pt").pixel_values.to(a.appareil)
            ids = modele.generate(px, max_new_tokens=40, num_beams=1)
        lus += proc.batch_decode(ids, skip_special_tokens=True)
        fait = i + len(morceau)
        if (i // a.batch) % 20 == 0 or fait == len(t):
            s = (time.time() - t0) / fait
            print(f"[reference] {fait}/{len(t)} | {s:.2f} s/ligne | reste environ {(len(t) - fait) * s / 60:.0f} min")

    t = t.assign(lu_brut=lus, lu=[normaliser(x) for x in lus], attendu=[normaliser(x) for x in t.texte])
    m = mesurer(t[["champ", "attendu", "lu"]])
    nom = suivi_mlflow.nom_mlflow(a.modele)
    sortie = f"{racine}/resultats/ocr_reference/{nom}"
    pred = t[["id", "cle", "champ", "lot", "texte", "lu_brut", "lu"]].to_csv(index=False).encode()
    fs.pipe(f"{sortie}/predictions.csv", pred)
    fs.pipe(f"{sortie}/mesure.csv", m.to_csv(index=False).encode())
    print(m.to_string(index=False))
    print(f"[reference] ecrit : {sortie}/ (mesure.csv, predictions.csv) | {(time.time() - t0) / 60:.0f} min")

    quand = datetime.now().isoformat(timespec="seconds")
    mesures = {}
    for x in m.itertuples():
        b = suivi_mlflow.nom_mlflow(x.champ)
        mesures.update({f"{b}.taux_pct": x.taux_pct, f"{b}.ic_bas": x.ic_bas, f"{b}.ic_haut": x.ic_haut,
                        f"{b}.cer_pct": x.cer_pct, f"{b}.vides_pct": x.vides_pct, f"{b}.n": x.n})
    mesures["secondes_par_ligne"] = (time.time() - t0) / max(len(t), 1)
    suivi_mlflow.envoyer(cfg, f"ocr-reference|{nom}|{a.partie}|{a.limite}|{quand}", f"ocr-reference-{nom}",
                         {"campagne": "LS12" if a.partie == "test" else a.partie, "chaine_etape": "ocr_reference",
                          "modele": a.modele, "ajuste": "non", "appareil": a.appareil},
                         {"modele": a.modele, "partie": a.partie, "limite": str(a.limite), "batch": a.batch,
                          "threads": a.threads, "max_new_tokens": 40, "num_beams": 1},
                         {k: float(v) for k, v in mesures.items() if v == v},
                         {"tableaux/mesure.csv": m.to_csv(index=False), "detail/predictions.csv": pred})


if __name__ == "__main__":
    sys.exit(main())

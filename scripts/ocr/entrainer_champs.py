"""Entrainer le MEME modele (entrainer_crnn.py, inchange) sur une partie des champs seulement, par ex. NOM et PRENOM.

Le jeu OCR est lu tel quel, puis filtre sur --champs avant l'entrainement (entrainement, validation et test). Tout le
reste est identique : reseau, reglages, partage LS1-10 / LS11 / LS12, reprise, MLflow (runs "ocr-maison-<nom>...").
But : savoir si un modele specialise lit mieux ces champs que le modele entraine sur les 7 champs.

Usage (depuis ~/work/depot-gitlab, PYTHONPATH=src) :
  python scripts/ocr/entrainer_champs.py --champs NOM,PRENOM --nom noms-prenoms-h64 --depart zero --threads 16
  (memes options que entrainer_crnn.py ; --limite 600 --epoques 1 pour un essai court qui n'ecrit rien)
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import entrainer_crnn as ec  # noqa: E402


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--champs" not in argv:
        raise SystemExit("donner --champs, par ex. --champs NOM,PRENOM")
    i = argv.index("--champs")
    champs = {c.strip().upper() for c in argv[i + 1].split(",") if c.strip()}
    del argv[i:i + 2]

    lire = pd.read_csv

    def lire_filtre(*a, **k):                      # seul le jeu OCR (colonnes champ + partie) est filtre
        t = lire(*a, **k)
        if {"champ", "partie"} <= set(t.columns):
            avant = len(t)
            t = t[t.champ.astype(str).str.upper().isin(champs)].reset_index(drop=True)
            print(f"[champs] jeu OCR filtre sur {sorted(champs)} : {len(t)} lignes sur {avant}")
        return t

    pd.read_csv = lire_filtre
    return ec.main(argv)


if __name__ == "__main__":
    sys.exit(main())

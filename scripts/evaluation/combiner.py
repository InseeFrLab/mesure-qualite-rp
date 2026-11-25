"""Combiner gemma et nos OCR sur le BI de LS12 (test) : quand ils different, qui croire ? Aucune lecture, n'ecrit rien.

Pour chaque champ (nom, prenom, jour, mois, annee, departement, commune), sur les MEMES lignes du test LS12 :
  - chaque lecteur seul : gemma (Fiqual produit par la chaine, apres consignes), notre OCR, TrOCR (si son test existe) ;
  - accord : part des lignes ou les deux lisent pareil (couverture) et justesse dans ce cas (fiabilite) ;
  - en cas de desaccord : qui a raison (gemma seul, OCR seul, aucun) ;
  - les regles : "si desaccord, croire gemma" / "si desaccord, croire l'OCR" / le meilleur des deux (plafond) ;
  - McNemar entre les deux regles.
Verite : le texte du jeu OCR (A ou B ; C exclu). Chaque comparaison : gemma contre UN OCR.

Usage (Jupyter, depuis ~/work/depot-gitlab, PYTHONPATH=src) :
  python scripts/evaluation/combiner.py --ocr zero-h64-bifl-lr1e4 [--trocr trocr-large-fr-bifl] [--lot 12]
"""
from __future__ import annotations

import argparse
import io
import sys
from math import comb
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ocr"))
from reference import juste, normaliser  # noqa: E402

COL = {"NOM": "NOM", "PRENOM": "PRENOM", "JNAI": "naissance.JOUR", "MNAI": "naissance.MOIS",
       "ANAI": "naissance.ANNEE", "DPNAI": "naissance.DEPARTEMENT", "CNAI": "naissance.COMMUNE"}


def p_exact(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def main(argv=None):
    from mesure_qualite.chaine.controle import Controle
    from mesure_qualite.chaine.etape import configuration, connexion
    from mesure_qualite.chaine.fiqual import Fiqual
    from mesure_qualite.lecture.verite import lire_fiqual

    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--ocr", default="zero-h64-bifl-lr1e4")
    a.add_argument("--trocr", default=None)
    a.add_argument("--lot", type=int, default=12)
    x = a.parse_args(argv)
    fs, cfg = connexion(), configuration()
    R = cfg["racine_complete"]

    jeu = pd.read_csv(io.BytesIO(fs.cat(f"{R}/jeux/ocr/lignes_bi_fl.csv")), dtype=str).fillna("")
    jeu = jeu[(jeu.partie == "test") & (jeu.document.isin(["", "BI"])) & jeu.champ.isin(COL)]
    lecteurs = {"OCR": f"{R}/resultats/ocr_maison/{x.ocr}/predictions.csv"}
    if x.trocr:
        lecteurs["TrOCR"] = f"{R}/resultats/ocr_trocr/{x.trocr}/predictions.csv"
    t = jeu[["id", "cle", "champ", "texte"]].copy()
    for nom, f in lecteurs.items():
        if not fs.exists(f):
            print(f"[combiner] {nom} : pas de predictions ({f}), ignore")
            continue
        p = pd.read_csv(io.BytesIO(fs.cat(f)), dtype=str).fillna("")
        t = t.merge(p[["id", "lu"]].rename(columns={"lu": nom}), on="id", how="left")

    c, f = Controle(x.lot, fs=fs, cfg=cfg), Fiqual(x.lot, fs=fs, cfg=cfg)
    cols = cfg["fiqual"]["colonnes"]
    col = lambda k: cols[k]["col"] if isinstance(cols[k], dict) else cols[k]  # noqa: E731
    prod = lire_fiqual([c.s3(f.fichier)], str(f.reglages().get("type_ligne", "3")))
    t["gemma"] = [prod[k][col(COL[ch])].strip() if k in prod and len(prod[k]) > col(COL[ch]) else None
                  for k, ch in zip(t.cle, t.champ)]
    t = t[t.gemma.notna()].copy()
    t["att"] = [normaliser(s) for s in t.texte]
    t = t[t.att != ""]
    print(f"[combiner] LS{x.lot:02d} test, BI : {len(t)} lignes avec gemma et la verite")

    ordre = ["JNAI", "MNAI", "ANAI", "DPNAI", "NOM", "PRENOM", "CNAI", "TOUS"]
    for nom in [n for n in lecteurs if n in t]:
        print(f"\n== gemma contre {nom} ({x.ocr if nom == 'OCR' else x.trocr})")
        print(f"{'champ':7s} {'n':>5s} | {'gemma':>6s} {nom:>6s} | {'accord':>6s} {'juste si':>8s} | "
              f"{'desaccord: G seul':>17s} {nom + ' seul':>10s} {'aucun':>6s} | {'si desacc. croire G':>19s} "
              f"{'croire ' + nom:>12s} {'plafond':>7s} | McNemar G/{nom}")
        for ch in ordre:
            g = t if ch == "TOUS" else t[t.champ == ch]
            g = g[g[nom].notna()]
            if not len(g):
                continue
            lg, lo, at = [normaliser(v) for v in g.gemma], [normaliser(v) for v in g[nom]], list(g.att)
            okg = pd.Series([juste(u, v) for u, v in zip(lg, at)])
            oko = pd.Series([juste(u, v) for u, v in zip(lo, at)])
            acc = pd.Series([u == v or (u.isdigit() and v.isdigit() and int(u) == int(v)) for u, v in zip(lg, lo)])
            n = len(g)
            d = ~acc
            bg, bo, aucun = int((okg & ~oko & d).sum()), int((~okg & oko & d).sum()), int((~okg & ~oko & d).sum())
            croire_g, croire_o = okg.mean(), (okg.where(acc, oko)).mean()
            plafond = (okg | oko).mean()
            fj = okg[acc].mean() if acc.any() else float("nan")
            print(f"{ch:7s} {n:5d} | {100 * okg.mean():5.1f}% {100 * oko.mean():5.1f}% | {100 * acc.mean():5.1f}% "
                  f"{100 * fj:7.1f}% | {bg:17d} {bo:10d} {aucun:6d} | {100 * croire_g:18.1f}% {100 * croire_o:11.1f}% "
                  f"{100 * plafond:6.1f}% | {bg} contre {bo}, p {p_exact(bg, bo):.4f}")
    print("\nLecture : 'si desacc. croire G' = gemma seul ; 'croire OCR' = l'OCR quand ils different ; "
          "plafond = si on choisissait toujours le bon. McNemar : gemma seul juste contre OCR seul juste, en desaccord.")


if __name__ == "__main__":
    sys.exit(main())

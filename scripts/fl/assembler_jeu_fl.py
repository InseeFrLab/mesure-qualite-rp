"""Rassemble le jeu OCR de la FL (jeu_ocr_fl, lot par lot) et cree le jeu commun BI + FL pour l'entrainement.

  jeux/ocr_fl/lignes.csv      : les lignes NOM / PRENOM de la FL, avec la partie (LS1-10 / LS11 / LS12, comme le BI)
  jeux/ocr/lignes_bi_fl.csv   : jeux/ocr/lignes.csv (BI, inchange) + les lignes FL ; colonne "document" = BI ou FL
Puis : python scripts/ocr/entrainer_crnn.py --jeu jeux/ocr/lignes_bi_fl.csv --nom <nouveau nom> ...
N'affiche que des comptes. Ecrit ces deux fichiers dans le bucket (le jeu du BI n'est pas modifie).

Usage (depuis ~/work/depot-gitlab, PYTHONPATH=src) :
  python scripts/fl/assembler_jeu_fl.py --lots 1-12
"""
from __future__ import annotations

import argparse
import io
import sys

import pandas as pd


def main(argv=None):
    from mesure_qualite.chaine.__main__ import lire_lots
    from mesure_qualite.chaine.etape import configuration, connexion
    from mesure_qualite.chaine.jeu_ocr_fl import assembler_fl

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lots", default="1-12")
    p.add_argument("--sortie-fl", default="jeux/ocr_fl/lignes.csv", help="les lignes FL (nouveau nom : l'ancien jeu reste)")
    p.add_argument("--sortie", default="jeux/ocr/lignes_bi_fl.csv", help="le jeu commun BI + FL")
    a = p.parse_args(argv)
    fs, cfg = connexion(), configuration()
    racine = cfg["racine_complete"]
    fl = assembler_fl(fs, cfg, lire_lots(a.lots))
    if fl.empty:
        raise SystemExit("[assembler_fl] aucun jeu FL : lancer d'abord jeu_ocr_fl --lot N")
    for chemin in (a.sortie_fl, a.sortie):
        if fs.exists(f"{racine}/{chemin}") and chemin not in ("jeux/ocr_fl/lignes.csv", "jeux/ocr/lignes_bi_fl.csv"):
            raise SystemExit(f"[assembler_fl] {chemin} existe deja : choisir un autre nom (rien n'est ecrit)")
    fs.pipe(f"{racine}/{a.sortie_fl}", fl.to_csv(index=False).encode())
    bi = pd.read_csv(io.BytesIO(fs.cat(f"{racine}/jeux/ocr/lignes.csv")), dtype=str).fillna("")
    bi["document"] = bi.get("document", "BI")
    bi.loc[bi.document == "", "document"] = "BI"
    tout = pd.concat([bi, fl], ignore_index=True)
    fs.pipe(f"{racine}/{a.sortie}", tout.to_csv(index=False).encode())
    print(tout.groupby(["partie", "document", "champ"]).size().unstack(fill_value=0).to_string())
    print(f"\n[assembler_fl] FL : {len(fl)} lignes -> {racine}/{a.sortie_fl}")
    print(f"[assembler_fl] BI + FL : {len(tout)} lignes -> {racine}/{a.sortie}")


if __name__ == "__main__":
    sys.exit(main())

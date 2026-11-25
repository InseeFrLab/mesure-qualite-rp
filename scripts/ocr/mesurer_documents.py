"""Nom et prenom sur LS12 (test), BI et FL separes puis ensemble, pour plusieurs modeles, sur les MEMES lignes.

Lit le jeu commun BI + FL (jeux/ocr/lignes_bi_fl.csv), garde la partie test (LS12) et les champs NOM / PRENOM,
relit les images avec chaque modele (meilleur.pt), puis donne par document (BI, FL, BI+FL) et par champ :
lignes justes, intervalle a 95 %, CER ; le prenom aussi apres la liste des prenoms (regle prudente de la chaine).
Puis, pour deux modeles, le test de McNemar sur les memes lignes (lignes ou l'un a raison et l'autre tort).
N'affiche que des taux et des comptes. N'ecrit rien (ni bucket, ni MLflow). Aucun choix n'est fait d'apres LS12.

Usage (depuis ~/work/depot-gitlab, PYTHONPATH=src) :
  python scripts/ocr/mesurer_documents.py --noms zero-h64-p100 zero-h64-bifl-lr1e4 --threads 8
"""
from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import entrainer_crnn as ec  # noqa: E402
from reference import mesurer, normaliser  # noqa: E402
from tester_listes import charger_modele, corriger_prenoms  # noqa: E402


def tableau(t: pd.DataFrame, nom: str) -> pd.DataFrame:
    morceaux = []
    for doc, g in [("BI", t[t.document == "BI"]), ("FL", t[t.document == "FL"]), ("BI+FL", t)]:
        m = mesurer(g)
        m = m[m.champ != "TOUS"] if doc != "BI+FL" else m
        morceaux.append(m.assign(document=doc))
    r = pd.concat(morceaux, ignore_index=True)
    r.insert(0, "modele", nom)
    return r[["modele", "document", "champ", "n", "justes", "taux_pct", "ic_bas", "ic_haut", "cer_pct"]]


def mcnemar(a: pd.Series, b: pd.Series) -> str:
    """a, b : justes (booleens) des deux modeles sur les memes lignes."""
    from math import comb

    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    n = n10 + n01
    if n == 0:
        return "aucun desaccord"
    chi2 = (n10 - n01) ** 2 / n
    k = min(n10, n01)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)   # test exact (binomial), bilateral
    return f"1er juste seul {n10}, 2e juste seul {n01} | chi2 {chi2:.2f} | p exact {p:.4f}" + (
        " -> difference significative" if p < 0.05 else " -> pas significatif")


def main(argv=None):
    from mesure_qualite.chaine.consignes import index_suppressions, lire_liste
    from mesure_qualite.chaine.etape import configuration, connexion
    from reference import juste

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--noms", nargs="+", default=["zero-h64-p100", "zero-h64-bifl-lr1e4"])
    p.add_argument("--jeu", default="jeux/ocr/lignes_bi_fl.csv")
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args(argv)
    torch.set_num_threads(a.threads)
    pd.set_option("display.width", 200)

    fs, cfg = connexion(), configuration()
    racine = cfg["racine_complete"]
    t = pd.read_csv(io.BytesIO(fs.cat(f"{racine}/{a.jeu}")), dtype=str).fillna("")
    t = t[(t.partie == "test") & t.champ.isin(["NOM", "PRENOM"])].copy()
    t["attendu"] = [normaliser(x) for x in t.texte]
    t = t[t.attendu != ""].reset_index(drop=True)
    t.loc[t.document == "", "document"] = "BI"
    print(f"[documents] test LS12 : {len(t)} lignes | " + ", ".join(
        f"{d} {c} {n}" for (d, c), n in t.groupby(['document', 'champ']).size().items()))

    mots = lire_liste(fs.cat(f"{racine}/{cfg['consignes']['listes']['PRENOM']}"))
    idx = index_suppressions(mots)

    tables, justes = [], {}
    for nom in a.noms:
        modele, hauteur, _ = charger_modele(fs, racine, nom)
        brutes = ec.telecharger(fs, t, "test")
        lus = ec.lire_tout(modele, [ec.image(brutes[i], hauteur) for i in t.id])
        brut = t.assign(lu=[normaliser(x) for x in lus])
        liste = corriger_prenoms(brut, mots, idx)
        tables.append(tableau(brut, nom))
        tables.append(tableau(liste[liste.champ == "PRENOM"], nom + " + liste").query("champ != 'TOUS'"))
        justes[nom] = pd.Series([juste(l, x) for l, x in zip(liste.lu, liste.attendu)])

    r = pd.concat(tables, ignore_index=True)
    ordre = {"BI": 0, "FL": 1, "BI+FL": 2}
    r = r.sort_values(["champ", "document", "modele"], key=lambda s: s.map(ordre) if s.name == "document" else s)
    print("\n== lignes justes sur LS12 (test), par document et par champ")
    print(r.to_string(index=False))

    if len(a.noms) >= 2:
        n1, n2 = a.noms[0], a.noms[-1]
        print(f"\n== McNemar, {n1} contre {n2} (memes lignes ; prenom avec la liste)")
        for doc in ["BI", "FL", "BI+FL"]:
            for champ in ["NOM", "PRENOM"]:
                m = ((t.document == doc) | (doc == "BI+FL")) & (t.champ == champ)
                print(f"   {doc:6s} {champ:6s} : {mcnemar(justes[n1][m], justes[n2][m])}")


if __name__ == "__main__":
    sys.exit(main())

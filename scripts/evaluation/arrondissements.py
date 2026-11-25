"""Regle des arrondissements (consignes C11 / C13, Paris Lyon Marseille) mesuree sur LS12 (test), avant / apres,
sur CNAI du BI : TrOCR (brut, avec les listes) et gemma (chaine). N'ecrit rien.

Usage (Jupyter, depuis ~/work/depot-gitlab, PYTHONPATH=src) :
  python scripts/evaluation/arrondissements.py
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
from tester_listes import code_dep, corriger_communes  # noqa: E402


def mcnemar(avant, apres):
    b1, b2 = int((avant & ~apres).sum()), int((~avant & apres).sum())
    n = b1 + b2
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b1, b2) + 1)) / 2 ** n)
    return b1, b2, p


def regle(valeur):
    from mesure_qualite.chaine.consignes import commune_arrondissement

    r = commune_arrondissement(valeur)
    return normaliser(r[0]) if r else valeur


def main(argv=None):
    from mesure_qualite.chaine.consignes import index_suppressions, lire_communes
    from mesure_qualite.chaine.controle import Controle
    from mesure_qualite.chaine.etape import configuration, connexion
    from mesure_qualite.chaine.fiqual import Fiqual
    from mesure_qualite.lecture.verite import lire_fiqual

    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--predictions", default="resultats/ocr_trocr/trocr-large-fr-bifl/predictions.csv")
    a.add_argument("--variante", default="dep_2_lettres")
    a.add_argument("--lot", type=int, default=12)
    x = a.parse_args(argv)
    fs, cfg = connexion(), configuration()
    R = cfg["racine_complete"]

    p = pd.read_csv(io.BytesIO(fs.cat(f"{R}/{x.predictions}")), dtype=str).fillna("")
    if "document" in p:
        p = p[p.document.isin(["BI", ""])]
    p = p[p.champ.isin(["CNAI", "DPNAI"])].copy()
    p["attendu"] = [normaliser(s) for s in p.texte]
    p["lu"] = [normaliser(s) for s in p.lu]

    lx = cfg["consignes"]["lieux"]
    communes = lire_communes(fs.cat(f"{R}/{lx['dictionnaires']}/{lx['communes']}"))
    par_dep = {}
    for lib, deps in communes.items():
        for d in deps:
            par_dep.setdefault(code_dep(d), []).append(lib)
    tous = (set(communes), index_suppressions(communes))

    c = p[p.champ == "CNAI"].copy()
    c = c[c.attendu != ""].reset_index(drop=True)
    plm = c.attendu.str.match(r"^(PARIS|LYON|MARSEILLE)\b")
    print(f"[arrondissements] LS12, CNAI du BI : {len(c)} lignes, dont {int(plm.sum())} Paris/Lyon/Marseille dans le Fiqual")

    def avec_listes(lu_cnai):
        t = p.copy()
        t.loc[t.champ == "CNAI", "lu"] = list(lu_cnai)
        t = corriger_communes(t, par_dep, tous, x.variante)
        return t[t.champ == "CNAI"]

    cn = p[p.champ == "CNAI"]
    brut = list(cn.lu)
    arr = [regle(v) for v in brut]
    l0, l1 = avec_listes(brut), avec_listes(arr)
    garde = cn.attendu != ""
    lectures = {"TrOCR brut": brut, "TrOCR + listes": list(l0.lu)}
    apres = {"TrOCR brut": arr, "TrOCR + listes": list(l1.lu)}
    lectures = {k: pd.Series(v, index=cn.index)[garde].reset_index(drop=True) for k, v in lectures.items()}
    apres = {k: pd.Series(v, index=cn.index)[garde].reset_index(drop=True) for k, v in apres.items()}

    # gemma (chaine, consignes actuelles) sur les memes lignes
    ct, f = Controle(x.lot, fs=fs, cfg=cfg), Fiqual(x.lot, fs=fs, cfg=cfg)
    cols = cfg["fiqual"]["colonnes"]
    k = cols["naissance.COMMUNE"]
    k = k["col"] if isinstance(k, dict) else k
    prod = lire_fiqual([ct.s3(f.fichier)], str(f.reglages().get("type_ligne", "3")))
    g = [normaliser(prod[cl][k]) if cl in prod and len(prod[cl]) > k else None for cl in c.cle]
    ok_g = pd.Series([v is not None for v in g])
    lectures["gemma"] = pd.Series([v or "" for v in g])
    apres["gemma"] = pd.Series([regle(v or "") for v in g])

    print(f"\n{'lecteur':15s} {'lignes':>6s} | {'tout avant':>10s} {'apres':>6s} | {'PLM avant':>9s} {'apres':>6s} "
          f"| modifiees | perd / gagne | p (McNemar)")
    for nom in lectures:
        m = ok_g if nom == "gemma" else pd.Series([True] * len(c))
        av = pd.Series([juste(u, v) for u, v in zip(lectures[nom], c.attendu)])[m]
        ap = pd.Series([juste(u, v) for u, v in zip(apres[nom], c.attendu)])[m]
        pl = plm[m]
        mod = int((lectures[nom][m] != apres[nom][m]).sum())
        b1, b2, pv = mcnemar(av, ap)
        print(f"{nom:15s} {int(m.sum()):6d} | {100 * av.mean():9.1f}% {100 * ap.mean():5.1f}% | "
              f"{100 * av[pl].mean():8.1f}% {100 * ap[pl].mean():5.1f}% | {mod:9d} | {b1:4d} / {b2:5d} | {pv:.4f}")


if __name__ == "__main__":
    sys.exit(main())

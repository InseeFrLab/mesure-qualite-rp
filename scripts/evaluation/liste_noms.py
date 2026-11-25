"""Le fichier des noms de l'Insee (ressources/listes/noms2008nat_txt.zip) peut-il aider pour le NOM ? Mesure sur LS12 (test).

Aucune lecture, n'ecrit rien. Sur les noms du test (BI et FL), avec les lectures deja faites de TrOCR (et de gemma pour le BI) :
  1. couverture : part des noms ATTENDUS presents dans le fichier (chaque mot de 2 lettres ou plus) ;
  2. signal de doute : taux de justes quand le nom lu est dans le fichier, et quand il n'y est pas ;
  3. arbitrage (BI) : quand TrOCR et gemma lisent deux noms differents et qu'UN SEUL est dans le fichier, on prend celui-la ;
     sinon on garde le lecteur de base ; compare au lecteur de base seul, avec McNemar ;
  4. correction forcee (la regle prudente des prenoms appliquee au nom) : noms rattrapes, et noms justes abimes.

Usage (Jupyter, depuis ~/work/depot-gitlab, PYTHONPATH=src) :
  python scripts/evaluation/liste_noms.py --predictions resultats/ocr_trocr/trocr-large-fr-bifl/predictions.csv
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


def p_exact(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def main(argv=None):
    from mesure_qualite.chaine.consignes import corriger, dans_liste, index_suppressions, lire_liste
    from mesure_qualite.chaine.controle import Controle
    from mesure_qualite.chaine.etape import configuration, connexion
    from mesure_qualite.chaine.fiqual import Fiqual
    from mesure_qualite.lecture.verite import lire_fiqual

    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--predictions", default="resultats/ocr_trocr/trocr-large-fr-bifl/predictions.csv")
    a.add_argument("--liste", default="ressources/listes/noms2008nat_txt.zip")
    a.add_argument("--lot", type=int, default=12)
    x = a.parse_args(argv)
    fs, cfg = connexion(), configuration()
    R = cfg["racine_complete"]

    mots = lire_liste(fs.cat(f"{R}/{x.liste}"))
    idx = index_suppressions(mots)
    print(f"[noms] fichier des noms : {len(mots)} mots")
    p = pd.read_csv(io.BytesIO(fs.cat(f"{R}/{x.predictions}")), dtype=str).fillna("")
    p = p[p.champ == "NOM"].copy()
    if "document" not in p:
        p["document"] = "BI"
    p.loc[p.document == "", "document"] = "BI"
    p["att"] = [normaliser(s) for s in p.texte]
    p["lu"] = [normaliser(s) for s in p.lu]
    p = p[p.att != ""]

    c, f = Controle(x.lot, fs=fs, cfg=cfg), Fiqual(x.lot, fs=fs, cfg=cfg)
    cols = cfg["fiqual"]["colonnes"]
    i = cols["NOM"]["col"] if isinstance(cols["NOM"], dict) else cols["NOM"]
    prod = lire_fiqual([c.s3(f.fichier)], str(f.reglages().get("type_ligne", "3")))
    p["gemma"] = [normaliser(prod[k][i]) if d == "BI" and k in prod and len(prod[k]) > i else None
                  for k, d in zip(p.cle, p.document)]

    for doc in ("BI", "FL"):
        t = p[p.document == doc].reset_index(drop=True)
        if not len(t):
            continue
        ok = pd.Series([juste(u, v) for u, v in zip(t.lu, t.att)])
        dl_att = pd.Series([dans_liste(v, mots) for v in t.att])
        dl_lu = pd.Series([dans_liste(u, mots) for u in t.lu])
        print(f"\n== {doc} : {len(t)} noms | TrOCR juste {100 * ok.mean():.1f} %")
        print(f"   1. noms attendus presents dans le fichier : {100 * dl_att.mean():.1f} %")
        print(f"   2. TrOCR juste quand le nom lu est dans le fichier : {100 * ok[dl_lu].mean():.1f} % ({int(dl_lu.sum())} noms) | "
              f"quand il n'y est pas : {100 * ok[~dl_lu].mean():.1f} % ({int((~dl_lu).sum())} noms)")
        cor = pd.Series([corriger(u, mots, idx) for u in t.lu])
        okc = pd.Series([juste(normaliser(u), v) for u, v in zip(cor, t.att)])
        change = cor.map(normaliser) != t.lu
        print(f"   4. correction forcee : {int(change.sum())} noms changes | rattrapes {int((~ok & okc).sum())} | "
              f"justes abimes {int((ok & ~okc).sum())} | resultat {100 * okc.mean():.1f} % (au lieu de {100 * ok.mean():.1f} %)")
        if doc == "BI":
            g = t[t.gemma.notna()].reset_index(drop=True)
            okg = pd.Series([juste(u, v) for u, v in zip(g.gemma, g.att)])
            okt = pd.Series([juste(u, v) for u, v in zip(g.lu, g.att)])
            dg = pd.Series([dans_liste(u, mots) for u in g.gemma])
            dt = pd.Series([dans_liste(u, mots) for u in g.lu])
            diff = pd.Series([u != v for u, v in zip(g.gemma, g.lu)])
            un_seul = diff & (dg ^ dt)
            for base, okb, autre in (("gemma", okg, okt), ("TrOCR", okt, okg)):
                arb = okb.copy()
                arb[un_seul & dt] = okt[un_seul & dt]
                arb[un_seul & dg] = okg[un_seul & dg]
                b1, b2 = int((okb & ~arb).sum()), int((~okb & arb).sum())
                print(f"   3. arbitrage par le fichier (base {base}) : {int(un_seul.sum())} desaccords tranches sur "
                      f"{int(diff.sum())} | {100 * okb.mean():.1f} % -> {100 * arb.mean():.1f} % | "
                      f"perdus {b1}, gagnes {b2}, p {p_exact(b1, b2):.4f}")


if __name__ == "__main__":
    sys.exit(main())

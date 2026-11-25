"""Les listes de l'Insee appliquees aux lectures DEJA FAITES d'un modele sur LS12 (test) : aucune lecture, n'ecrit rien.

  prenom  : la regle prudente de la chaine (un seul voisin a une lettre pres dans la liste des prenoms) ;
  commune : le dictionnaire des communes de la saisie, dans le departement lu par le MEME modele sur le meme bulletin,
            avec la variante choisie sur LS11 (run MLflow ocr-maison-...-listes, tag variante_commune ; sinon --variante).
Par document (BI, FL) et par champ : brut, avec les listes ; puis, sur le BI, gemma (chaine, consignes comprises)
contre le modele avec les listes, sur les memes lignes, avec McNemar.

Usage (Jupyter, depuis ~/work/depot-gitlab, PYTHONPATH=src) :
  python scripts/evaluation/listes_predictions.py --predictions resultats/ocr_trocr/trocr-large-fr-bifl/predictions.csv
"""
from __future__ import annotations

import argparse
import io
import sys
from math import comb
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ocr"))
from reference import juste, mesurer, normaliser  # noqa: E402
from tester_listes import code_dep, corriger_communes, corriger_prenoms  # noqa: E402

COL = {"NOM": "NOM", "PRENOM": "PRENOM", "JNAI": "naissance.JOUR", "MNAI": "naissance.MOIS",
       "ANAI": "naissance.ANNEE", "DPNAI": "naissance.DEPARTEMENT", "CNAI": "naissance.COMMUNE"}


def variante_ls11(defaut: str) -> str:
    try:
        import mlflow

        mlflow.set_experiment("fiqual-banc-essai")
        d = mlflow.search_runs(filter_string="tags.chaine_etape = 'ocr_listes'", order_by=["start_time DESC"], max_results=5)
        for v in d.get("tags.variante_commune", []):
            if isinstance(v, str) and v:
                return v
    except Exception:  # noqa: BLE001
        pass
    return defaut


def main(argv=None):
    from mesure_qualite.chaine.consignes import cle_lieu, index_suppressions, lire_communes, lire_liste  # noqa: F401
    from mesure_qualite.chaine.controle import Controle
    from mesure_qualite.chaine.etape import configuration, connexion
    from mesure_qualite.chaine.fiqual import Fiqual
    from mesure_qualite.lecture.verite import lire_fiqual

    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--predictions", default="resultats/ocr_trocr/trocr-large-fr-bifl/predictions.csv")
    a.add_argument("--variante", default=None, help="dep_1_lettre | dep_2_lettres | dep_puis_france | sans_departement")
    a.add_argument("--lot", type=int, default=12)
    x = a.parse_args(argv)
    fs, cfg = connexion(), configuration()
    R = cfg["racine_complete"]

    p = pd.read_csv(io.BytesIO(fs.cat(f"{R}/{x.predictions}")), dtype=str).fillna("")
    if "document" not in p:
        jeu = pd.read_csv(io.BytesIO(fs.cat(f"{R}/jeux/ocr/lignes_bi_fl.csv")), dtype=str, usecols=["id", "document"]).fillna("")
        p = p.merge(jeu, on="id", how="left").fillna("")
    p.loc[p.document == "", "document"] = "BI"
    p["attendu"] = [normaliser(s) for s in p.texte]
    p["lu"] = [normaliser(s) for s in p.lu]
    p = p[p.attendu != ""].reset_index(drop=True)

    r = cfg["consignes"]
    mots = lire_liste(fs.cat(f"{R}/{r['listes']['PRENOM']}"))
    idx = index_suppressions(mots)
    lx = r["lieux"]
    communes = lire_communes(fs.cat(f"{R}/{lx['dictionnaires']}/{lx['communes']}"))
    par_dep = {}
    for lib, deps in communes.items():
        for d in deps:
            par_dep.setdefault(code_dep(d), []).append(lib)
    tous = (set(communes), index_suppressions(communes))
    variante = x.variante or variante_ls11("dep_1_lettre")
    print(f"[listes] {x.predictions} : {len(p)} lignes | commune : variante {variante} (choisie sur LS11)")

    avec = p.copy()
    avec = corriger_prenoms(avec, mots, idx)
    bi = avec.document == "BI"
    avec.loc[bi] = corriger_communes(avec[bi], par_dep, tous, variante)

    lignes = []
    for doc in ("BI", "FL"):
        b, c = mesurer(p[p.document == doc][["champ", "attendu", "lu"]]), mesurer(avec[avec.document == doc][["champ", "attendu", "lu"]])
        for (x1, x2) in zip(b.itertuples(), c.itertuples()):
            lignes.append({"document": doc, "champ": x1.champ, "n": x1.n, "brut %": x1.taux_pct,
                           "avec listes %": x2.taux_pct, "gain": round(x2.taux_pct - x1.taux_pct, 1),
                           "CER brut": x1.cer_pct, "CER listes": x2.cer_pct})
    print("\n== LS12 (test) : brut et avec les listes")
    print(pd.DataFrame(lignes).to_string(index=False))

    # gemma sur les memes lignes du BI
    c, f = Controle(x.lot, fs=fs, cfg=cfg), Fiqual(x.lot, fs=fs, cfg=cfg)
    cols = cfg["fiqual"]["colonnes"]
    col = lambda k: cols[k]["col"] if isinstance(cols[k], dict) else cols[k]  # noqa: E731
    prod = lire_fiqual([c.s3(f.fichier)], str(f.reglages().get("type_ligne", "3")))
    g = avec[bi & avec.champ.isin(COL)].copy()
    g["gemma"] = [normaliser(prod[k][col(COL[ch])]) if k in prod and len(prod[k]) > col(COL[ch]) else None
                  for k, ch in zip(g.cle, g.champ)]
    g = g[g.gemma.notna()]
    print(f"\n== BI : gemma (chaine) contre le modele avec les listes, memes {len(g)} lignes")
    print(f"{'champ':7s} {'n':>5s} {'gemma':>7s} {'modele':>7s} | gemma seul juste / modele seul juste | p (McNemar exact)")
    for ch in ["JNAI", "MNAI", "ANAI", "DPNAI", "NOM", "PRENOM", "CNAI", "TOUS"]:
        h = g if ch == "TOUS" else g[g.champ == ch]
        if not len(h):
            continue
        og = pd.Series([juste(u, v) for u, v in zip(h.gemma, h.attendu)])
        om = pd.Series([juste(u, v) for u, v in zip(h.lu, h.attendu)])
        b1, b2 = int((og & ~om).sum()), int((~og & om).sum())
        n = b1 + b2
        pv = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b1, b2) + 1)) / 2 ** n)
        print(f"{ch:7s} {len(h):5d} {100 * og.mean():6.1f}% {100 * om.mean():6.1f}% | {b1:5d} / {b2:5d} | {pv:.4f}")


if __name__ == "__main__":
    sys.exit(main())

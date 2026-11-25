"""Indicateur IDENTITE et concentration des erreurs, par personne (BI), a partir du controle deja fait : aucune lecture.

Pour chaque lot : le Fiqual produit par la chaine compare au Fiqual recu, champ par champ, avec la meme verite que le
controle (A : Fiqual ; B : valeur arbitree ; C : divergence non arbitree, exclue). Une personne n'est comptee que si
TOUS ses champs d'identite sont juges (aucun en C).
  1. identite stricte  : nom, prenom, jour, mois, annee tous justes ; + sexe ; + lieu (departement, commune, pays)
     identite proche   : la date exacte, nom et prenom a 1 lettre pres ; sans le nom : prenom + date
  2. nombre de champs faux par personne (0, 1, 2, 3+) sur les champs d'identite et de lieu
  3. concentration : personnes avec 2 erreurs ou plus, observe contre attendu si les erreurs etaient independantes
     (meme taux d'erreur par champ, tirages independants) ; part des erreurs portee par les 10 % de personnes les plus touchees
  4. erreurs liees, deux a deux : taux d'erreur de B quand A est faux, contre quand A est juste (rapport)
  5. profil : nes en France / nes a l'etranger (pays de naissance rempli au Fiqual recu)
N'affiche que des taux et des comptes. N'ecrit rien.

Usage (Jupyter, depuis ~/work/depot-gitlab, PYTHONPATH=src) :
  python scripts/evaluation/identite.py --lots 1-6,12
"""
from __future__ import annotations

import argparse
import sys
from itertools import combinations

import pandas as pd

IDENTITE = {"NOM": "nom", "PRENOM": "prenom", "naissance.JOUR": "jour", "naissance.MOIS": "mois",
            "naissance.ANNEE": "annee"}
AUTRES = {"SEXE": "sexe", "naissance.DEPARTEMENT": "departement", "naissance.COMMUNE": "commune",
          "naissance.PAYS": "pays"}


def poisson_binomiale(p: list[float]) -> list[float]:
    """P(k erreurs) pour des erreurs independantes de probabilites p."""
    d = [1.0]
    for q in p:
        n = [0.0] * (len(d) + 1)
        for k, v in enumerate(d):
            n[k] += v * (1 - q)
            n[k + 1] += v * q
        d = n
    return d


def table_lot(lot, fs, cfg):
    import json

    from mesure_qualite.chaine.controle import Controle, distance, juger
    from mesure_qualite.chaine.fiqual import Fiqual
    from mesure_qualite.lecture.comparaison import normaliser
    from mesure_qualite.lecture.verite import lire_fiqual

    c = Controle(lot, fs=fs, cfg=cfg)
    recu = c.fiqual_recu()
    f = c.autre(Fiqual)
    if not recu or not fs.exists(f.manifeste_chemin):
        print(f"[identite] LS{lot:02d} : pas de Fiqual recu ou pas de Fiqual produit, lot ignore")
        return None
    colonnes = json.loads(fs.cat(f.manifeste_chemin))["comptes"]["colonnes_ecrites"]
    champs = {k: v for k, v in {**IDENTITE, **AUTRES}.items() if k in colonnes}
    manque = sorted(set(IDENTITE) - set(champs))
    if manque:
        print(f"[identite] LS{lot:02d} : champs d'identite absents du Fiqual produit {manque}, lot ignore")
        return None
    type_ligne = str(f.reglages().get("type_ligne", "3"))
    r, p = lire_fiqual([recu], type_ligne), lire_fiqual([c.s3(f.fichier)], type_ligne)
    sel = {k: colonnes[k] for k in champs}
    div = c.divergences(sel)
    erreurs = []
    juger(p, r, sel, div, normaliser, None, erreurs)
    faux = {(e["cle"], e["champ"]): distance(normaliser(e["produit"]), normaliser(e["attendu"])) for e in erreurs}
    i_pays = colonnes.get("naissance.PAYS", 21)
    lignes = []
    for cle in sorted(set(p) & set(r)):
        x = {"lot": lot, "cle": cle}
        for k, court in champs.items():
            if div.get((cle, k), "") is None:
                x[court] = None                       # C : non juge
            else:
                x[court] = (cle, k) not in faux
                x[court + "_ecart"] = faux.get((cle, k), 0)
        pays = r[cle][i_pays] if len(r[cle]) > i_pays else ""
        x["ne_etranger"] = bool(normaliser(pays))
        lignes.append(x)
    return pd.DataFrame(lignes)


def pct(k, n):
    return f"{100 * k / n:5.1f} %" if n else "   -  "


def rapport(t: pd.DataFrame, titre: str):
    from mesure_qualite.chaine.controle import wilson

    ident = list(IDENTITE.values())
    lieu = [c for c in ("departement", "commune", "pays") if c in t]
    tous = ident + [c for c in ("sexe",) if c in t] + lieu
    t = t.dropna(subset=tous).copy()
    n = len(t)
    if not n:
        print(f"\n== {titre} : aucune personne jugee sur tous les champs")
        return
    for c in tous:
        t[c] = t[c].astype(bool)
    print(f"\n== {titre} : {n} personnes jugees sur les {len(tous)} champs ({', '.join(tous)})")

    print("   taux par champ          : " + " | ".join(f"{c} {100 * t[c].mean():.1f}" for c in tous))
    ind = {
        "identite stricte (nom, prenom, date)": t[ident].all(axis=1),
        "  + sexe": t[ident + [c for c in ('sexe',) if c in t]].all(axis=1),
        "  + lieu (departement, commune, pays)": t[tous].all(axis=1),
        "identite proche (date exacte, nom et prenom a 1 lettre)": t[["jour", "mois", "annee"]].all(axis=1)
            & (t.nom | (t.nom_ecart <= 1)) & (t.prenom | (t.prenom_ecart <= 1)),
        "sans le nom (prenom + date)": t[["prenom", "jour", "mois", "annee"]].all(axis=1),
    }
    print("   indicateur                                              juste      IC 95 %")
    for nom, s in ind.items():
        k = int(s.sum())
        b, h = wilson(k, n)
        print(f"   {nom:55s} {pct(k, n)}   [{b} ; {h}]")
    p_ident = [1 - t[c].mean() for c in ident]
    print(f"   si les erreurs etaient independantes, identite stricte attendue : "
          f"{100 * poisson_binomiale(p_ident)[0]:.1f} %")

    nf = (~t[tous]).sum(axis=1)
    att = poisson_binomiale([1 - t[c].mean() for c in tous])
    print(f"\n   champs faux par personne (sur {len(tous)})     observe    attendu si independant")
    for k, lab in [(0, "0"), (1, "1"), (2, "2")]:
        print(f"   {lab:44s} {pct(int((nf == k).sum()), n)}    {100 * att[k]:5.1f} %")
    obs3, att3 = int((nf >= 3).sum()), sum(att[3:])
    print(f"   {'3 ou plus':44s} {pct(obs3, n)}    {100 * att3:5.1f} %")
    obs2, att2 = (nf >= 2).mean(), sum(att[2:])
    print(f"   -> 2 erreurs ou plus : {100 * obs2:.1f} % observe contre {100 * att2:.1f} % attendu : "
          f"{obs2 / att2 if att2 else float('nan'):.1f} fois le hasard")
    tri = nf.sort_values(ascending=False)
    top = max(1, round(0.10 * n))
    print(f"   les 10 % de personnes les plus touchees portent {100 * tri.head(top).sum() / max(nf.sum(), 1):.0f} % "
          f"des {int(nf.sum())} erreurs")

    print("\n   erreurs liees : taux d'erreur de B quand A est faux / quand A est juste (rapport ; > 1 = liees)")
    paires = [("nom", "prenom"), ("jour", "mois"), ("mois", "annee"), ("nom", "commune"), ("prenom", "commune"),
              ("commune", "departement"), ("commune", "pays"), ("departement", "pays"), ("nom", "annee")]
    for a_, b_ in paires:
        if a_ not in t or b_ not in t:
            continue
        fa, ja = t[~t[a_]], t[t[a_]]
        if len(fa) < 10:
            continue
        e1, e0 = 1 - fa[b_].mean(), 1 - ja[b_].mean()
        print(f"   {b_:11s} si {a_:11s} faux : {100 * e1:5.1f} %  | si juste : {100 * e0:5.1f} %  | "
              f"rapport {e1 / e0 if e0 else float('inf'):4.1f}  ({len(fa)} cas)")

    print("\n   profil                    personnes   identite stricte   2 erreurs ou plus")
    for lab, g in [("nes en France", t[~t.ne_etranger]), ("nes a l'etranger", t[t.ne_etranger])]:
        if len(g):
            k = int(g[ident].all(axis=1).sum())
            m = int(((~g[tous]).sum(axis=1) >= 2).sum())
            print(f"   {lab:25s} {len(g):9d}   {pct(k, len(g)):>16s}   {pct(m, len(g)):>16s}")


def main(argv=None):
    from mesure_qualite.chaine.__main__ import lire_lots
    from mesure_qualite.chaine.etape import configuration, connexion

    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--lots", default="1-6,12")
    x = a.parse_args(argv)
    fs, cfg = connexion(), configuration()
    morceaux = [t for t in (table_lot(l, fs, cfg) for l in lire_lots(x.lots)) if t is not None]
    if not morceaux:
        raise SystemExit("[identite] aucun lot comparable")
    tout = pd.concat(morceaux, ignore_index=True)
    for t in morceaux:
        rapport(t, f"LS{int(t.lot.iloc[0]):02d}")
    if len(morceaux) > 1:
        rapport(tout, "TOUS LES LOTS")


if __name__ == "__main__":
    sys.exit(main())

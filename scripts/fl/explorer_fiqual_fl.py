"""Quelles lignes du Fiqual recu concernent la feuille de logement, et comment sont-elles faites ? (que des comptes)

Pour un lot : le Fiqual recu le plus recent, ligne par ligne. Pour chaque type de ligne (1er champ) :
  - nombre de lignes, nombre de champs, nombre de lignes par cle (UT, numero) : 1 par feuille ? 1 par personne ?
  - part des cles qui ont aussi des images FL (TABA, LOG...) dans les zips du lot ;
  - pour chaque colonne : part remplie, FORME des valeurs (9 = chiffre, A = lettre, ex. "9999" ou "A+"),
    nombre de valeurs differentes ; la repartition n'est affichee QUE pour les codes (1 ou 2 chiffres).
Aucun nom, aucune valeur libre n'est affichee. DONNEES REELLES : rien n'est ecrit, tout reste sur LS3.

Usage (depuis ~/work/depot-gitlab, PYTHONPATH=src) :
  python scripts/fl/explorer_fiqual_fl.py --lot 12
"""
from __future__ import annotations

import argparse
import re
import sys
import zipfile
from collections import Counter, defaultdict


def forme(v: str) -> str:
    f = re.sub(r"[0-9]", "9", re.sub(r"[A-Za-zÀ-ÿ]", "A", v))
    f = re.sub(r"A{2,}", "A+", f)
    return f if len(f) <= 12 else f[:12] + "…"


def main(argv=None):
    from mesure_qualite.chaine.controle import Controle
    from mesure_qualite.chaine.etape import configuration, connexion
    from mesure_qualite.chaine.ingestion import Ingestion, suffixe
    from mesure_qualite.decoupage import stockage
    from mesure_qualite.lecture.verite import POS_CAB, POS_UT, cle, cle_image

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lot", type=int, default=12)
    a = p.parse_args(argv)
    fs, cfg = connexion(), configuration()
    c = Controle(a.lot, fs=fs, cfg=cfg)
    chemin = c.fiqual_recu()
    if not chemin:
        raise SystemExit(f"LS{a.lot:02d} : pas de Fiqual recu")
    lignes = [x.split("|") for x in stockage.lire_octets(chemin).decode("utf-8", "replace").splitlines() if x.strip()]
    print(f"[fiqual] LS{a.lot:02d} : {chemin.rsplit('/', 1)[-1]} : {len(lignes)} lignes")

    # les cles des images du lot, par type d'image (FL : TABA..., LOG ; BI)
    cles_images = defaultdict(set)
    for z in Ingestion(a.lot, fs=fs, cfg=cfg).entrees():
        with fs.open(z, "rb") as fz, zipfile.ZipFile(fz) as zz:
            for n in zz.namelist():
                cles_images[suffixe(n)].add(cle_image(n))
    print("[images] cles par type : " + ", ".join(f"{t} {len(v)}" for t, v in sorted(cles_images.items())))
    fl = cles_images.get("ADR", set()) | cles_images.get("LOG", set())

    par_type = defaultdict(list)
    for x in lignes:
        par_type[x[0]].append(x)
    for t, ls in sorted(par_type.items()):
        nchamps = Counter(len(x) for x in ls)
        cles = Counter(cle(x[POS_UT], x[POS_CAB]) for x in ls if len(x) > POS_CAB)
        par_cle = Counter(cles.values())
        avec_fl = sum(1 for k in cles if k in fl)
        avec_bi = sum(1 for k in cles if k in cles_images.get("BI", set()))
        print(f"\n== type {t!r} : {len(ls)} lignes | champs {dict(nchamps)} | {len(cles)} cles | lignes par cle {dict(sorted(par_cle.items()))}"
              f" | cles avec images FL {avec_fl} ({100 * avec_fl / max(1, len(cles)):.0f} %), avec BI {avec_bi}")
        largeur = max(nchamps)
        print(f"   {'col':>3s} {'rempli':>7s} {'differentes':>11s}  formes (les 3 plus frequentes)  | codes")
        for i in range(largeur):
            vals = [x[i].strip() for x in ls if len(x) > i]
            pleins = [v for v in vals if v]
            if not vals:
                continue
            formes = Counter(forme(v) for v in pleins).most_common(3)
            dist = Counter(pleins)
            codes = ""
            if pleins and all(re.fullmatch(r"\d{1,2}", v) for v in dist) and len(dist) <= 12:
                codes = " ".join(f"{k}:{n}" for k, n in sorted(dist.items()))
            print(f"   {i:>3d} {100 * len(pleins) / len(vals):6.1f}% {len(dist):>11d}  "
                  f"{', '.join(f'{f} ({n})' for f, n in formes):40s} | {codes}")


if __name__ == "__main__":
    sys.exit(main())

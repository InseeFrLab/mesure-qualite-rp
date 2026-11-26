"""Demo : VIDE l'espace demo, puis tire au hasard N bulletins individuels (BI) et N feuilles de logement (FL)
d'un vrai lot ; ecrit demo/selection/LSNN.json. Un nouveau tirage a chaque lancement.

    python scripts/demo/tirage_demo.py --lot 11 --bi 5 --fl 5 [--graine 123]

Les zips recus ne sont que lus. On ne supprime que sous <racine>/demo (refus sinon).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from mesure_qualite.chaine.etape import configuration, connexion      # noqa: E402
from mesure_qualite.chaine.ingestion import Ingestion, suffixe        # noqa: E402
from mesure_qualite.chaine.selection import chemin_selection          # noqa: E402
from mesure_qualite.lecture.verite import cle_image                   # noqa: E402

TYPES_FL = {"ADR", "IDE", "LOG", "TABA", "TABB", "TABC", "TABD"}      # les 7 images d'une feuille de logement


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lot", type=int, required=True)
    p.add_argument("--bi", type=int, default=5)
    p.add_argument("--fl", type=int, default=5)
    p.add_argument("--espace", default="demo")
    p.add_argument("--graine", type=int, default=None, help="pour refaire le meme tirage (sinon : au hasard)")
    a = p.parse_args()
    if a.espace != "demo":
        raise SystemExit("[tirage] refus : le tirage ne sert qu'a l'espace demo")
    fs, cfg = connexion(), configuration()
    ing = Ingestion(a.lot, fs=fs, cfg=cfg, espace=a.espace)
    base = ing.chemin_sortie("")
    if base != f"{ing.racine}/demo":
        raise SystemExit(f"[tirage] refus : dossier inattendu ({base})")

    graine = a.graine if a.graine is not None else int(time.time())
    hasard = random.Random(graine)
    bi, fl = [], {}
    for z in ing.entrees():
        with fs.open(z, "rb") as f, zipfile.ZipFile(f) as zz:
            for n in zz.namelist():
                nom = n.rsplit("/", 1)[-1]
                s = suffixe(nom)
                if s == "BI":
                    bi.append(nom)
                elif s in TYPES_FL:
                    fl.setdefault(cle_image(n), set()).add(s)
    completes = sorted(k for k, t in fl.items() if TYPES_FL <= t)
    choix_bi = sorted(hasard.sample(sorted(bi), min(a.bi, len(bi))))
    choix_fl = sorted(hasard.sample(completes, min(a.fl, len(completes))))

    if fs.exists(base):                                   # repartir de zero : l'ancien tirage et ses resultats
        n = len(fs.find(base))
        fs.rm(base, recursive=True)
        print(f"[tirage] espace demo vide ({n} fichiers de la demo precedente supprimes)")
    sel = {"lot": a.lot, "graine": graine, "date": time.strftime("%Y-%m-%d %H:%M:%S"), "BI": choix_bi, "FL": choix_fl}
    ing.ecrire(chemin_selection(ing), json.dumps(sel, ensure_ascii=False, indent=1).encode())
    print(f"[tirage] LS{a.lot:02d} : {len(choix_bi)} BI tires parmi {len(bi)}, {len(choix_fl)} FL tirees parmi {len(completes)} "
          f"(graine {graine}) -> {chemin_selection(ing).split('personnel_sensible/')[-1]}")


if __name__ == "__main__":
    main()

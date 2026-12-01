"""Notre OCR (modele maison, meilleur.pt) sur les noms et prenoms de la feuille de logement, compare a gemma et au Fiqual.

Pour les feuilles deja passees dans decoupe_fl / lecture_fl / consignes_fl (ex. les 50 de LS12) : chaque case NOM et
PRENOM des personnes inscrites est decoupee avec le gabarit (image recalee), lue par notre modele, puis :
  - OCR seul, gemma seul (valeur retenue par la chaine) : % d'accord avec le Fiqual ;
  - quand OCR et gemma lisent LA MEME CHOSE : part des cas, et % juste alors (les deux lecteurs sont de nature
    differente : ils ne font pas les memes erreurs) ;
  - quand ils different : qui a raison.
Comparaison sans accents ni signes (espace, tiret, apostrophe : consigne C4). La liste des prenoms (regle prudente
de la chaine) est appliquee a l'OCR. --marge : px autour de la case (negatif : a l'interieur, sans le cadre imprime).
N'affiche que des taux et des comptes. Rien n'est ecrit dans le bucket. DONNEES REELLES : tout reste sur LS3.

Usage (depuis ~/work/depot-gitlab, PYTHONPATH=src) :
  python scripts/fl/ocr_noms_fl.py --lot 12 --nom zero-h64-p100 --marge 4
"""
from __future__ import annotations

import argparse
import io
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ocr"))


def cle_c4(v: str) -> str:
    from reference import normaliser

    return " ".join(normaliser(v).replace("-", " ").replace("'", " ").split())


def main(argv=None):
    import torch
    from PIL import Image

    import entrainer_crnn as ec
    from tester_listes import charger_modele

    from mesure_qualite.chaine.consignes import corriger, index_suppressions, lire_liste
    from mesure_qualite.chaine.controle import Controle
    from mesure_qualite.chaine.etape import configuration, connexion
    from mesure_qualite.chaine.lecture_fl import SEP, ConsignesFL, DecoupeFL, gabarits_du_lot
    from mesure_qualite.decoupage import stockage
    from mesure_qualite.fl import controle as ct
    from mesure_qualite.fl.decoupes import decalee
    from mesure_qualite.lecture.verite import POS_CAB, POS_UT, cle

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lot", type=int, default=12)
    p.add_argument("--nom", default="zero-h64-p100", help="le modele : resultats/ocr_maison/<nom>/meilleur.pt")
    p.add_argument("--marge", type=int, default=4, help="px autour de la case (negatif : a l'interieur)")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--caler", action="store_true", help="cases calees sur les traits du tableau (la marge est ignoree)")
    a = p.parse_args(argv)
    torch.set_num_threads(a.threads)
    fs, cfg = connexion(), configuration()
    racine = cfg["racine_complete"]

    dec = DecoupeFL(a.lot, fs=fs, cfg=cfg)
    forme, gt, gl, pt, pl, _ = gabarits_du_lot(dec)
    idx = pd.read_csv(io.BytesIO(fs.cat(dec.index)), dtype=str).fillna("")
    personnes = idx[idx.element.str.startswith("P")]
    voulues = defaultdict(set)                                        # feuille -> numeros de personne decoupes
    for k, e in zip(personnes.cle, personnes.element):
        voulues[k].add(int(e[1:]))
    zones = defaultdict(dict)                                          # personne -> {NOM: (type, zone), PRENOM: ...}
    for t, v in gt["types"].items():
        for c in v["champs"]:
            n = c["id"].split("_", 1)[1] if "personne" in c else ""
            if n in ("NOM", "PRENOM"):
                zones[c["personne"]][n] = (t, c["zone"])
    print(f"[ocr_fl] LS{a.lot:02d} {forme} : {len(voulues)} feuilles, {len(personnes)} personnes | modele {a.nom} | marge {a.marge} px")

    modele, hauteur, epoque = charger_modele(fs, racine, a.nom)
    toutes = dec.feuilles(set(gt["types"]))
    images, cles, ouverts, cales = [], [], {}, Counter()
    for k in sorted(voulues):
        recales = {}
        for t in gt["types"]:
            if t not in toutes.get(k, {}):
                continue
            z, n = toutes[k][t]
            if z not in ouverts:
                ouverts[z] = zipfile.ZipFile(fs.open(z, "rb"))
            im = np.asarray(Image.open(io.BytesIO(ouverts[z].read(n))).convert("L"))
            v = gt["types"][t]
            page = pt[v["position_formulaire"]["page"] - 1]
            dx, dy, _ = ct.decalage(page, v["position_formulaire"], im)
            recales[t] = decalee(im, dx, dy)
        for pers in sorted(voulues[k]):
            for champ, (t, (x, y, w, h)) in zones[pers].items():
                if t not in recales:
                    continue
                im = recales[t]
                W, H = gt["types"][t]["reference"]["largeur"], gt["types"][t]["reference"]["hauteur"]
                if a.caler:
                    from mesure_qualite.chaine.jeu_ocr_fl import caler_sur_traits
                    x0, y0, x1, y1, nb = caler_sur_traits(im, int(x * W), int(y * H), int((x + w) * W), int((y + h) * H))
                    cales[nb] += 1
                else:
                    x0, y0 = max(0, int(x * W) - a.marge), max(0, int(y * H) - a.marge)
                    x1, y1 = min(im.shape[1], int((x + w) * W) + a.marge), min(im.shape[0], int((y + h) * H) + a.marge)
                b = io.BytesIO()
                Image.fromarray(im[y0:y1, x0:x1]).save(b, format="PNG")
                images.append(ec.image(b.getvalue(), hauteur))
                cles.append((f"{k}{SEP}P{pers:02d}", champ))
    if a.caler:
        print(f"[ocr_fl] cases calees : bords trouves sur un trait (0 a 4) -> {dict(sorted(cales.items()))}")
    lus = ec.lire_tout(modele, images)
    ocr = {kc: v for kc, v in zip(cles, lus)}
    liste = (cfg.get("consignes", {}).get("listes") or {}).get("PRENOM")
    if liste:
        mots = lire_liste(fs.cat(f"{racine}/{liste}"))
        ix = index_suppressions(mots)
        ocr = {kc: (corriger(v, mots, ix) if kc[1] == "PRENOM" else v) for kc, v in ocr.items()}

    f_cs = dec.autre(ConsignesFL).fichier
    sans_gemma = not fs.exists(f_cs)
    if sans_gemma:
        print(f"[ocr_fl] LS{a.lot:02d} : pas de lecture gemma de la FL, on mesure notre OCR seul contre le Fiqual")
    cs = (pd.DataFrame(columns=["cle", "sujet", "champ", "lu"]) if sans_gemma
          else pd.read_csv(io.BytesIO(fs.cat(f_cs)), dtype=str).fillna(""))
    gemma = {(k, c): v for k, s, c, v in zip(cs.cle, cs.sujet, cs.champ, cs.lu)
             if c in ("NOM", "PRENOM") and s.startswith(("fl_TAB", "fl_identite"))}
    lignes = [x.split("|") for x in stockage.lire_octets(Controle(a.lot, fs=fs, cfg=cfg).fiqual_recu()).decode("utf-8", "replace").splitlines()]
    cols = cfg["lecture_fl"]["personnes"]["colonnes"]
    num = int(cfg["lecture_fl"]["personnes"]["colonne_personne"])
    vrai = {}
    for x in lignes:
        if x and x[0] in cols and len(x) > num:
            kp = f"{cle(x[POS_UT], x[POS_CAB])}{SEP}P{int(x[num]):02d}"
            for champ in ("NOM", "PRENOM"):
                c = int(cols[x[0]][champ])
                vrai[(kp, champ)] = x[c] if len(x) > c else ""

    for champ in ("NOM", "PRENOM"):
        r = Counter()
        for (kp, c), o in ocr.items():
            if c != champ or (kp, c) not in vrai or not cle_c4(vrai[(kp, c)]):
                continue
            o, g, f = cle_c4(o), cle_c4(gemma.get((kp, c), "")), cle_c4(vrai[(kp, c)])
            r["n"] += 1
            r["ocr juste"] += o == f
            r["gemma juste"] += g == f
            if o == g:
                r["accord"] += 1
                r["accord et juste"] += o == f
            else:
                r["desaccord, ocr juste"] += o == f
                r["desaccord, gemma juste"] += g == f
                r["desaccord, aucun juste"] += (o != f and g != f)
        n, acc = r["n"], r["accord"]
        pc = lambda x, y: f"{100 * x / max(1, y):5.1f} %"                         # noqa: E731
        print(f"\n== {champ} ({n} personnes, Fiqual rempli)")
        print(f"   notre OCR seul                          {pc(r['ocr juste'], n)}")
        if sans_gemma:
            continue
        print(f"   gemma seul (valeur retenue)             {pc(r['gemma juste'], n)}")
        print(f"   OCR et gemma lisent la meme chose       {pc(acc, n)}  -> et alors justes : {pc(r['accord et juste'], acc)}")
        print(f"   ils different ({n - acc}) : OCR juste {r['desaccord, ocr juste']}, gemma juste {r['desaccord, gemma juste']}, "
              f"aucun {r['desaccord, aucun juste']}")
        print(f"   -> le meilleur des deux (choix parfait) {pc(r['accord et juste'] + r['desaccord, ocr juste'] + r['desaccord, gemma juste'], n)}")


if __name__ == "__main__":
    sys.exit(main())

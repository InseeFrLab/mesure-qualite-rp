"""Controle du gabarit des tableaux A a D de la feuille de logement (configs/gabarits/FL_2026_tableaux.yaml).

Pour un lot, on prend N images de chaque tableau dans les zips (en memoire, rien n'est ecrit), on les recale sur le
formulaire vierge (petit decalage x, y), puis on mesure l'encre dans chaque case du gabarit.
Si le gabarit tombe juste : la personne 1 a presque toujours un nom ; plus le numero de personne monte, moins c'est
rempli ; une personne avec un nom a une case M ou F cochee (une seule) et une annee.
N'affiche que des taux et des decalages en pixels. DONNEES REELLES : les images restent en memoire, sur LS3.

Usage (depuis ~/work/depot-gitlab, PYTHONPATH=src) :
  python scripts/fl/controler_gabarit_fl.py --lot 12 --images 200
"""
from __future__ import annotations

import argparse
import io
import statistics
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

GABARIT = Path(__file__).resolve().parents[2] / "configs" / "gabarits" / "FL_2026_tableaux.yaml"
FORMULAIRE = "ressources/formulaires/FL_2026_METRO.pdf"     # tableaux identiques en metropole et outre-mer
MARGE = 40                                                    # recherche du decalage : +/- 40 px
SEUIL_NOIR, RETRAIT = 128, 2                                 # encre = noir sur l'image, hors du trait imprime du vierge
SEUIL_IMPRIME = 225          # sur le vierge rendu, un trait fin vaut 113 a 183 (anti-crenelage), le fond gris 239, la case 255
SEUIL_REMPLI = {"texte": 0.01, "chiffre": 0.01, "nombre": 0.01, "case": 0.08}   # part d'encre pour dire "rempli" (case vide : 90e centile 4-5 %, cochee : 12-40 %)


def page_vierge(octets: bytes, numero: int, dpi: int) -> np.ndarray:
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(octets)
    return np.asarray(doc[numero - 1].render(scale=dpi / 72, grayscale=True).to_pil().convert("L"))


def decalage(page: np.ndarray, pos: dict, image: np.ndarray) -> tuple[int, int, float]:
    """Decalage (dx, dy) de l'image par rapport a sa place sur le formulaire vierge, et le score de correspondance."""
    import cv2
    x, y = pos["x"], pos["y"]
    h, w = image.shape
    x0, y0 = max(0, x - MARGE), max(0, y - MARGE)
    zone = page[y0:min(page.shape[0], y + h + MARGE), x0:min(page.shape[1], x + w + MARGE)]
    if zone.shape[0] < h or zone.shape[1] < w:
        return 0, 0, 0.0
    r = cv2.matchTemplate(zone, image, cv2.TM_CCOEFF_NORMED)
    _, s, _, (bx, by) = cv2.minMaxLoc(r)
    return (x - (x0 + bx)), (y - (y0 + by)), float(s)   # decalage du contenu de l'image vers le formulaire


def recaler_case(image: np.ndarray, vierge: np.ndarray, x0: int, y0: int, x1: int, y1: int, r: int = 6) -> tuple[int, int]:
    """Petit recalage LOCAL de la case (+/- r px) : le scan n'est pas deforme partout pareil, une case de 25 px
    decalee de 2 px fait entrer son cadre dans la mesure. On cale le cadre imprime du vierge sur celui de l'image."""
    import cv2
    m = 4
    if x0 - m - r < 0 or y0 - m - r < 0 or x1 + m + r > image.shape[1] or y1 + m + r > image.shape[0]:
        return 0, 0
    modele = (vierge[y0 - m:y1 + m, x0 - m:x1 + m] == 0).astype(np.float32)     # le cadre imprime (elargi)
    if modele.sum() == 0:
        return 0, 0
    zone = (image[y0 - m - r:y1 + m + r, x0 - m - r:x1 + m + r] < SEUIL_NOIR).astype(np.float32)
    res = cv2.matchTemplate(zone, modele, cv2.TM_CCORR)
    _, _, _, (bx, by) = cv2.minMaxLoc(res)
    return bx - r, by - r


def vierge_recale(page: np.ndarray, pos: dict, forme: tuple, dx: int, dy: int) -> np.ndarray:
    """Le formulaire vierge vu comme l'image (meme taille, meme decalage) : 0 la ou il y a du trait imprime (elargi), 255 ailleurs."""
    import cv2
    h, w = forme
    x0, y0 = pos["x"] - dx, pos["y"] - dy
    v = np.full((h, w), 255, np.uint8)
    a, b = max(0, -y0), max(0, -x0)
    morceau = page[max(0, y0):y0 + h, max(0, x0):x0 + w]
    v[a:a + morceau.shape[0], b:b + morceau.shape[1]] = morceau
    imprime = (v < SEUIL_IMPRIME).astype(np.uint8)                 # le trait imprime, elargi de 2 px de chaque cote
    return np.where(cv2.dilate(imprime, np.ones((5, 5), np.uint8)) > 0, 0, 255).astype(np.uint8)


def encre(image: np.ndarray, vierge: np.ndarray, zone: list[float], ref: dict, dx: int, dy: int) -> float:
    """Part de pixels d'encre ajoutee dans la case, apres recalage local : noir sur l'image, hors du trait imprime."""
    W, H = ref["largeur"], ref["hauteur"]
    x, y, w, h = zone
    X0, Y0 = int(x * W) + dx, int(y * H) + dy
    X1, Y1 = int((x + w) * W) + dx, int((y + h) * H) + dy
    lx, ly = recaler_case(image, vierge, X0, Y0, X1, Y1)
    x0, y0 = max(0, X0 + RETRAIT), max(0, Y0 + RETRAIT)
    x1, y1 = min(image.shape[1], X1 - RETRAIT), min(image.shape[0], Y1 - RETRAIT)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    im = image[y0 + ly:y1 + ly, x0 + lx:x1 + lx]
    vi = vierge[y0:y1, x0:x1]
    if im.shape != vi.shape:
        return 0.0
    return float(((im < SEUIL_NOIR) & (vi > 0)).mean())


def main(argv=None):
    from mesure_qualite.chaine.etape import configuration, connexion
    from mesure_qualite.chaine.ingestion import Ingestion, suffixe

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lot", type=int, default=12)
    p.add_argument("--images", type=int, default=200, help="images par tableau")
    a = p.parse_args(argv)

    g = yaml.safe_load(GABARIT.read_text(encoding="utf-8"))
    types = g["types"]
    fs, cfg = connexion(), configuration()
    page = page_vierge(fs.cat(f"{cfg['racine_complete']}/{FORMULAIRE}"), 2, g["dpi"])

    images = defaultdict(list)
    for z in Ingestion(a.lot, fs=fs, cfg=cfg).entrees():
        with fs.open(z, "rb") as fz, zipfile.ZipFile(fz) as zz:
            for n in zz.namelist():
                s = suffixe(n)
                if s in types and len(images[s]) < a.images:
                    images[s].append(np.asarray(Image.open(io.BytesIO(zz.read(n))).convert("L")))
        if all(len(images[t]) >= a.images for t in types):
            break

    print(f"[fl] LS{a.lot:02d} : gabarit {GABARIT.name}, {sum(len(v) for v in images.values())} images")
    print(f"\n== recalage : decalage des images par rapport au formulaire vierge (px)")
    print(f"{'type':5s} {'images':>6s} {'dx med':>7s} {'dy med':>7s} {'dx min-max':>11s} {'dy min-max':>11s} {'score med':>9s}")
    par_personne = defaultdict(lambda: defaultdict(list))   # personne -> mesure -> [0/1]
    for t, v in types.items():
        ims = images.get(t, [])
        if not ims:
            print(f"{t:5s} aucune image")
            continue
        dec = [decalage(page, v["position_formulaire"], im) for im in ims]
        dxs, dys, scs = [d[0] for d in dec], [d[1] for d in dec], [d[2] for d in dec]
        print(f"{t:5s} {len(ims):>6d} {statistics.median(dxs):>7.0f} {statistics.median(dys):>7.0f} "
              f"{min(dxs):>5d}-{max(dxs):<5d} {min(dys):>5d}-{max(dys):<5d} {statistics.median(scs):>9.2f}")
        champs = defaultdict(dict)
        for c in v["champs"]:
            if "personne" in c:
                champs[c["personne"]][c["id"].split("_", 1)[1]] = (c["zone"], c["genre"])
        for im, (dx, dy, _) in zip(ims, dec):
            vi = vierge_recale(page, v["position_formulaire"], im.shape, dx, dy)
            for pers, zs in champs.items():
                e = {k: encre(im, vi, z, v["reference"], dx, dy) for k, (z, _) in zs.items()}
                r = {k: e[k] > SEUIL_REMPLI[g] for k, (_, g) in zs.items()}
                m = par_personne[pers]
                m["nom"].append(r["NOM"])
                m["prenom"].append(r["PRENOM"])
                m["annee"].append(r["ANNEE"])
                m["une_case_MF"].append(r["SEXE_M"] != r["SEXE_F"])
                if not (r["NOM"] or r["PRENOM"]):              # personne vide : la case devrait etre vide
                    m["vide_encre_M"].append(e["SEXE_M"])
                    m["vide_encre_F"].append(e["SEXE_F"])
                else:
                    m["inscrit_encre_M"].append(e["SEXE_M"])
                    m["inscrit_encre_F"].append(e["SEXE_F"])
                if r["NOM"] or r["PRENOM"]:                     # parmi les personnes inscrites
                    m["inscrit_avec_MF"].append(r["SEXE_M"] != r["SEXE_F"])
                    m["inscrit_MF_les_deux"].append(r["SEXE_M"] and r["SEXE_F"])
                    m["inscrit_avec_annee"].append(r["ANNEE"])
                    m["inscrit_encre_nom"].append(e["NOM"])

    def pc(x):
        return f"{100 * sum(x) / len(x):5.1f}" if x else "    -"

    print(f"\n== par personne : % d'images ou la case contient de l'encre")
    print(f"{'pers':>4s} {'nom':>6s} {'prenom':>6s} {'annee':>6s} {'M ou F':>6s} | {'inscrits':>8s} {'avec M/F':>8s} {'avec annee':>10s} {'M et F':>6s} {'encre nom':>9s}")
    for pers in sorted(par_personne):
        m = par_personne[pers]
        enc = f"{100 * statistics.median(m['inscrit_encre_nom']):8.1f}%" if m["inscrit_encre_nom"] else "        -"
        print(f"{pers:>4d} {pc(m['nom']):>6s} {pc(m['prenom']):>6s} {pc(m['annee']):>6s} {pc(m['une_case_MF']):>6s} | "
              f"{len(m['inscrit_avec_MF']):>8d} {pc(m['inscrit_avec_MF']):>8s} {pc(m['inscrit_avec_annee']):>10s} {pc(m['inscrit_MF_les_deux']):>6s} {enc}")
    print(f"\n== encre dans les cases M et F (mediane et 90e centile, en %) : vides = personnes sans nom")
    print(f"{'pers':>4s} {'vide M':>14s} {'vide F':>14s} | {'inscrit M':>14s} {'inscrit F':>14s}")

    def q(x):
        return f"{100 * float(np.median(x)):5.1f} / {100 * float(np.percentile(x, 90)):5.1f}" if x else "      -       "
    for pers in sorted(par_personne):
        m = par_personne[pers]
        print(f"{pers:>4d} {q(m['vide_encre_M']):>14s} {q(m['vide_encre_F']):>14s} | {q(m['inscrit_encre_M']):>14s} {q(m['inscrit_encre_F']):>14s}")
    print("\nLecture : si le gabarit est juste, 'avec M/F' (une seule case) et 'avec annee' sont proches de 100 % pour les inscrits,"
          "\net la colonne 'nom' baisse de la personne 1 a la personne 16.")


if __name__ == "__main__":
    sys.exit(main())

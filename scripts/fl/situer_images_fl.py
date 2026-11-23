"""Ou se trouve chaque type d'image de la feuille de logement (IDE, ADR, TABA..., LOG) dans le PDF vierge ?

Pour un lot, on prend quelques images de chaque type dans les zips (en memoire, rien n'est ecrit), on les cherche
dans les pages du PDF vierge rendues a 200 dpi (la resolution des scans), metropole et outre-mer, et on affiche :
la page, la position (x, y) et la taille en pixels a 200 dpi, la qualite de la correspondance (0 a 1).
N'affiche que des nombres. DONNEES REELLES : les images restent en memoire, sur LS3.

Usage (depuis ~/work/depot-gitlab, PYTHONPATH=src) :
  python scripts/fl/situer_images_fl.py --lot 12 --par-type 5
"""
from __future__ import annotations

import argparse
import io
import statistics
import sys
import zipfile
from collections import defaultdict

import numpy as np
from PIL import Image

DPI = 200
FORMULAIRES = "ressources/formulaires"


def rendre_pdf(octets: bytes) -> list[np.ndarray]:
    """Les pages du PDF en niveaux de gris, a 200 dpi (pypdfium2, deja dans les dependances du projet)."""
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(octets)
    return [np.asarray(doc[i].render(scale=DPI / 72, grayscale=True).to_pil().convert("L")) for i in range(len(doc))]


def chercher(page: np.ndarray, image: np.ndarray, reduction: int = 4):
    """Meilleure position de l'image dans la page (correlation normalisee), a reduction puis affinee."""
    import cv2

    if image.shape[0] > page.shape[0] or image.shape[1] > page.shape[1]:
        return None
    ps = cv2.resize(page, (page.shape[1] // reduction, page.shape[0] // reduction), interpolation=cv2.INTER_AREA)
    im = cv2.resize(image, (image.shape[1] // reduction, image.shape[0] // reduction), interpolation=cv2.INTER_AREA)
    r = cv2.matchTemplate(ps, im, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(r)
    x, y = x * reduction, y * reduction                       # affinage a pleine resolution autour du point
    m = 2 * reduction
    x0, y0 = max(0, x - m), max(0, y - m)
    x1, y1 = min(page.shape[1], x + image.shape[1] + m), min(page.shape[0], y + image.shape[0] + m)
    r2 = cv2.matchTemplate(page[y0:y1, x0:x1], image, cv2.TM_CCOEFF_NORMED)
    _, score2, _, (dx, dy) = cv2.minMaxLoc(r2)
    return float(score2), x0 + dx, y0 + dy


def main(argv=None):
    from mesure_qualite.chaine.etape import configuration, connexion
    from mesure_qualite.chaine.ingestion import Ingestion, suffixe

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lot", type=int, default=12)
    p.add_argument("--par-type", type=int, default=5)
    a = p.parse_args(argv)

    fs, cfg = connexion(), configuration()
    racine = cfg["racine_complete"]
    types = cfg["ingestion"]["types_logement"]
    pdfs = {nom: rendre_pdf(fs.cat(f"{racine}/{FORMULAIRES}/FL_2026_{nom}.pdf")) for nom in ("METRO", "DOM")}
    for nom, pages in pdfs.items():
        print(f"[fl] PDF {nom} : {len(pages)} pages, " + ", ".join(f"{x.shape[1]}x{x.shape[0]}" for x in pages) + " px a 200 dpi")

    echantillon = defaultdict(list)
    for z in Ingestion(a.lot, fs=fs, cfg=cfg).entrees():
        with fs.open(z, "rb") as fz, zipfile.ZipFile(fz) as zz:
            for n in zz.namelist():
                s = suffixe(n)
                if s in types and len(echantillon[s]) < a.par_type:
                    echantillon[s].append(np.asarray(Image.open(io.BytesIO(zz.read(n))).convert("L")))
        if all(len(echantillon[t]) >= a.par_type for t in types):
            break

    print(f"\n[fl] LS{a.lot:02d} : {a.par_type} images par type, cherchees dans les deux PDF")
    print(f"{'type':5s} {'taille':>10s} | {'formulaire':10s} {'page':>4s} {'x':>6s} {'y':>6s} {'score':>6s} | {'ecart x,y':>10s}")
    for t in types:
        ims = echantillon.get(t, [])
        if not ims:
            print(f"{t:5s} aucune image")
            continue
        meilleurs = []
        for nom, pages in pdfs.items():
            for i, pg in enumerate(pages, 1):
                res = [chercher(pg, im) for im in ims]
                res = [r for r in res if r]
                if res:
                    meilleurs.append((statistics.median(r[0] for r in res), nom, i, res))
        if not meilleurs:
            print(f"{t:5s} plus grande que les pages")
            continue
        meilleurs.sort(reverse=True)
        sc, nom, i, res = meilleurs[0]
        xs, ys = [r[1] for r in res], [r[2] for r in res]
        autre = next((m for m in meilleurs if m[1] != nom), None)
        print(f"{t:5s} {ims[0].shape[1]:>4d}x{ims[0].shape[0]:<5d} | {nom:10s} {i:>4d} {int(statistics.median(xs)):>6d} "
              f"{int(statistics.median(ys)):>6d} {sc:6.2f} | {max(xs) - min(xs):>4d},{max(ys) - min(ys):<4d}"
              + (f"   (autre formulaire : {autre[0]:.2f})" if autre else ""))


if __name__ == "__main__":
    sys.exit(main())

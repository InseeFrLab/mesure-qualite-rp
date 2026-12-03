"""Le formulaire vierge (PDF) : pages en image, mots imprimes avec leur position, cases blanches, place des images.

Tout est en pixels a la resolution des scans (200 dpi), origine en haut a gauche.
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass

import numpy as np

DPI = 200


@dataclass(frozen=True)
class Mot:
    x: int
    y: int
    w: int
    h: int
    texte: str

    @property
    def xc(self) -> float:
        return self.x + self.w / 2

    @property
    def yc(self) -> float:
        return self.y + self.h / 2


def pages(octets: bytes, dpi: int = DPI) -> list[np.ndarray]:
    """Les pages du PDF en niveaux de gris (pypdfium2, dependance du projet)."""
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(octets)
    return [np.asarray(doc[i].render(scale=dpi / 72, grayscale=True).to_pil().convert("L")) for i in range(len(doc))]


def mots(octets: bytes, numero: int, dpi: int = DPI) -> list[Mot]:
    """Les morceaux de texte imprimes sur la page (numero a partir de 1), avec leur cadre en pixels."""
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(octets)
    p = doc[numero - 1]
    gauche, _, _, haut = p.get_cropbox()          # l'origine de la page n'est pas toujours (0, 0)
    k = dpi / 72
    tp = p.get_textpage()
    lettres = None
    res = []
    for i in range(tp.count_rects()):
        g, b, d, h = tp.get_rect(i)
        t = tp.get_text_bounded(g, b, d, h).strip()
        if not t:
            continue
        morceaux = [(g, d, t)]
        if " " in t:                              # etiquettes distinctes rendues en un seul morceau (ex. « F M ») : on les separe
            if lettres is None:
                lettres = [(tp.get_charbox(j), tp.get_text_range(j, 1)) for j in range(tp.count_chars())]
            morceaux = separer(g, b, d, h, lettres) or morceaux
        for g2, d2, t2 in morceaux:
            res.append(Mot(round((g2 - gauche) * k), round((haut - h) * k), round((d2 - g2) * k), round((h - b) * k), t2))
    return res


def separer(g: float, b: float, d: float, h: float, lettres: list, ecart: float = 1.5) -> list[tuple[float, float, str]]:
    """Coupe un morceau de texte la ou deux lettres voisines sont separees de plus de `ecart` fois la hauteur du texte :
    ce sont alors des etiquettes distinctes (« M » et « F » devant deux cases), pas les mots d'une phrase.
    On ne coupe que si chaque partie est une courte etiquette (3 lettres au plus) : une ligne de texte justifiee reste entiere.
    Renvoie [(gauche, droite, texte)] de gauche a droite, ou [] s'il n'y a rien a couper."""
    dedans = sorted(((c[0], c[2], t) for c, t in lettres
                     if t.strip() and g - 0.5 <= (c[0] + c[2]) / 2 <= d + 0.5 and b - 0.5 <= (c[1] + c[3]) / 2 <= h + 0.5))
    if len(dedans) < 2:
        return []
    groupes = [[dedans[0]]]
    for x in dedans[1:]:
        if x[0] - groupes[-1][-1][1] > ecart * (h - b):
            groupes.append([])
        groupes[-1].append(x)
    if len(groupes) < 2 or any(len(gr) > 3 for gr in groupes):     # seulement de courtes etiquettes (M, F, OUI, NON, 1, 2)
        return []
    return [(gr[0][0], gr[-1][1], "".join(x[2] for x in gr)) for gr in groupes]


def boites(image: np.ndarray, largeur_max: float = 0.5) -> list[tuple[int, int, int, int]]:
    """Les cases blanches (rectangles a remplir) : composantes blanches presque rectangulaires, ni minuscules ni geantes."""
    import cv2

    blanc = (image >= 250).astype(np.uint8)
    _, _, st, _ = cv2.connectedComponentsWithStats(blanc, 4)
    res = []
    for x, y, w, h, a in st[1:]:
        if a > 250 and 15 < w < image.shape[1] * largeur_max and 15 < h < 80 and a > 0.9 * w * h:
            res.append((int(x), int(y), int(w), int(h)))
    return res


def lignes(bs: list[tuple[int, int, int, int]], tolerance: int = 30) -> list[list[tuple[int, int, int, int]]]:
    """Les cases regroupees par ligne (centre vertical proche), chaque ligne triee de gauche a droite."""
    res: list[list] = []
    for b in sorted(bs, key=lambda b: b[1] + b[3] / 2):
        c = b[1] + b[3] / 2
        if res and abs(c - res[-1][0]) < tolerance:
            res[-1][1].append(b)
        else:
            res.append([c, [b]])
    return [sorted(x[1]) for x in res]


def chercher(page: np.ndarray, image: np.ndarray, reduction: int = 4):
    """Meilleure place de l'image dans la page (correlation normalisee), a reduction puis affinee : (score, x, y)."""
    import cv2

    if image.shape[0] > page.shape[0] or image.shape[1] > page.shape[1]:
        return None
    ps = cv2.resize(page, (page.shape[1] // reduction, page.shape[0] // reduction), interpolation=cv2.INTER_AREA)
    im = cv2.resize(image, (image.shape[1] // reduction, image.shape[0] // reduction), interpolation=cv2.INTER_AREA)
    _, _, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(ps, im, cv2.TM_CCOEFF_NORMED))
    x, y, m = x * reduction, y * reduction, 2 * reduction
    x0, y0 = max(0, x - m), max(0, y - m)
    x1, y1 = min(page.shape[1], x + image.shape[1] + m), min(page.shape[0], y + image.shape[0] + m)
    _, s, _, (dx, dy) = cv2.minMaxLoc(cv2.matchTemplate(page[y0:y1, x0:x1], image, cv2.TM_CCOEFF_NORMED))
    return float(s), x0 + dx, y0 + dy


def situer(formulaires: dict[str, list[np.ndarray]], images: list[np.ndarray]) -> dict:
    """Ou se trouvent ces images (un meme type) : le formulaire et la page au meilleur score median, la place mediane.

    Renvoie {formulaire, page, x, y, largeur, hauteur, score, score_autre, ecart_x, ecart_y}.
    """
    essais = []
    for nom, pgs in formulaires.items():
        for i, pg in enumerate(pgs, 1):
            r = [c for c in (chercher(pg, im) for im in images) if c]
            if r:
                essais.append((statistics.median(c[0] for c in r), nom, i, r))
    if not essais:
        return {}
    essais.sort(key=lambda e: e[0], reverse=True)
    score, nom, page, r = essais[0]
    autre = next((e[0] for e in essais if e[1] != nom), None)
    xs, ys = [c[1] for c in r], [c[2] for c in r]
    return {"formulaire": nom, "page": page, "x": int(statistics.median(xs)), "y": int(statistics.median(ys)),
            "largeur": int(statistics.median(im.shape[1] for im in images)),
            "hauteur": int(statistics.median(im.shape[0] for im in images)),
            "score": round(score, 3), "score_autre": None if autre is None else round(autre, 3),
            "ecart_x": max(xs) - min(xs), "ecart_y": max(ys) - min(ys)}

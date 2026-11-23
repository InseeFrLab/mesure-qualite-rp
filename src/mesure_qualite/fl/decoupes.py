"""Les decoupes de la feuille de logement donnees au lecteur (gemma) : une par question, une par personne.

- Page logement : une decoupe par question (Q1 a Q13, ou Q14 outre-mer) = tout le cadre de la question (titre,
  libelles, cases et leurs codes imprimes). Les cadres sont trouves sur le PDF vierge : du numero de la question
  jusqu'au numero suivant de la meme colonne.
- Tableaux A-D : une decoupe par personne = la ligne de la personne, avec l'en-tete des colonnes colle au-dessus ;
  et une decoupe IDENTITE (N01...) : la meme, coupee apres la colonne Prenom (~900 px au lieu de ~2650 : le lecteur
  reduit les grandes images, le nom ecrit a la main y devenait 3 fois plus petit).
  Une ligne sans ecriture (nom et prenom vides) n'est pas decoupee : ce n'est pas une lecture, seulement « vide ou non ».
Chaque image du scanner est d'abord recalee sur le vierge (decalage x, y), comme pour le controle du gabarit.
"""
from __future__ import annotations

import io

import numpy as np

from . import controle as ct
from .formulaire import boites, mots, pages
from .logement import numeros_de_question

MARGE = 12          # px autour d'un cadre de question


def blocs_questions(octets: bytes, position: dict, dpi: int = 200) -> dict[str, list[int]]:
    """Q01... -> [x, y, w, h] du cadre de la question, en px de l'image LOG (reference du gabarit)."""
    X, Y, W, H, n = position["x"], position["y"], position["largeur"], position["hauteur"], position["page"]
    image = pages(octets, dpi)[n - 1][Y:Y + H, X:X + W]
    ms = [m for m in mots(octets, n, dpi) if X <= m.xc <= X + W and Y <= m.yc <= Y + H]
    qs = numeros_de_question(ms)
    cols = sorted({q.x // 300 for q in qs})
    gauche = {c: min(q.x for q in qs if q.x // 300 == c) - X for c in cols}
    bs = boites(image)
    res = {}
    for i, c in enumerate(cols):
        x0 = gauche[c] - MARGE
        x1 = (gauche[cols[i + 1]] - 2 * MARGE) if i + 1 < len(cols) else \
            max(b[0] + b[2] for b in bs if b[0] >= gauche[c]) + 45            # + le petit code a droite de la case
        liste = sorted((q for q in qs if q.x // 300 == c), key=lambda q: q.y)
        for j, q in enumerate(liste):
            y0 = q.y - Y - MARGE
            if j + 1 < len(liste):
                y1 = liste[j + 1].y - Y - MARGE
            else:                                                             # derniere question : jusqu'a sa derniere case
                dedans = [b for b in bs if x0 <= b[0] <= x1 and b[1] >= y0]
                y1 = max(b[1] + b[3] for b in dedans) + 2 * MARGE if dedans else min(H, y0 + 300)
            res[f"Q{int(q.texte):02d}"] = [int(max(0, x0)), int(max(0, y0)), int(min(W, x1) - max(0, x0)), int(min(H, y1) - max(0, y0))]
    return res


def lignes_personnes(gab_tableaux: dict) -> tuple[dict, dict]:
    """(personne -> (type, y0, y1) de sa ligne), (type -> hauteur de l'en-tete), en px de l'image du tableau."""
    lignes, entete = {}, {}
    for t, v in gab_tableaux["types"].items():
        H = v["reference"]["hauteur"]
        rangs = {}
        for c in v["champs"]:
            if "personne" in c:
                y, h = c["zone"][1] * H, c["zone"][3] * H
                a, b = rangs.get(c["personne"], (1e9, 0))
                rangs[c["personne"]] = (min(a, y), max(b, y + h))
        ordre = sorted(rangs.items(), key=lambda kv: kv[1][0])
        pas = (ordre[1][1][0] - ordre[0][1][0]) if len(ordre) > 1 else 90
        for p, (a, b) in ordre:
            bord = (pas - (b - a)) / 2                                        # la moitie de l'espace entre deux lignes
            lignes[p] = (t, int(max(0, a - bord)), int(min(H, b + bord)))
        entete[t] = int(max(0, ordre[0][1][0] - (pas - (ordre[0][1][1] - ordre[0][1][0])) / 2))
    return lignes, entete


def jpeg(a: np.ndarray, qualite: int = 90) -> bytes:
    from PIL import Image

    b = io.BytesIO()
    Image.fromarray(a).save(b, format="JPEG", quality=qualite)
    return b.getvalue()


def decalee(image: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """L'image recalee : nouvelle[y, x] = image[y + dy, x + dx] (comme encre() dans controle) ; bords en blanc."""
    h, w = image.shape
    res = np.full_like(image, 255)
    y0, y1, x0, x1 = max(0, dy), min(h, h + dy), max(0, dx), min(w, w + dx)
    if y1 > y0 and x1 > x0:
        res[y0 - dy:y1 - dy, x0 - dx:x1 - dx] = image[y0:y1, x0:x1]
    return res


class DecoupeurFL:
    def __init__(self, gab_tableaux: dict, gab_logement: dict, pages_tableaux: list[np.ndarray],
                 pages_logement: list[np.ndarray], blocs: dict[str, list[int]]):
        self.gt, self.vl, self.pt, self.blocs = gab_tableaux, gab_logement["types"]["LOG"], pages_tableaux, blocs
        self.page_log = pages_logement[self.vl["position_formulaire"]["page"] - 1]
        self.lignes, self.entete = lignes_personnes(gab_tableaux)
        self.zones = {}
        self.fin_identite = {}                                       # type -> x de fin de la colonne Prenom (+ marge)
        for t, v in gab_tableaux["types"].items():
            W = v["reference"]["largeur"]
            fins = [(c["zone"][0] + c["zone"][2]) * W for c in v["champs"] if c["id"].endswith("_PRENOM")]
            self.fin_identite[t] = int(min(W, max(fins) + 25)) if fins else W
            for c in v["champs"]:
                if "personne" in c and c["id"].split("_", 1)[1] in ("NOM", "PRENOM"):
                    self.zones.setdefault(c["personne"], []).append(c)

    def decouper(self, images: dict[str, np.ndarray], qualite: int = 85) -> dict[str, bytes]:
        """{ "Q01": jpeg, ..., "P01": jpeg ... } pour une feuille."""
        res = {}
        ref, pos = self.vl["reference"], self.vl["position_formulaire"]
        im = ct.a_la_taille(images["LOG"], ref)
        dx, dy, _ = ct.decalage(self.page_log, pos, im)
        im = decalee(im, dx, dy)
        for q, (x, y, w, h) in self.blocs.items():
            res[q] = jpeg(im[y:y + h, x:x + w], qualite)
        recales = {}
        for t, v in self.gt["types"].items():
            page = self.pt[v["position_formulaire"]["page"] - 1]
            dx, dy, _ = ct.decalage(page, v["position_formulaire"], images[t])
            vi = ct.vierge_recale(page, v["position_formulaire"], images[t].shape, dx, dy)
            recales[t] = (images[t], vi, dx, dy, v["reference"])
        for p, (t, y0, y1) in sorted(self.lignes.items()):
            im, vi, dx, dy, ref = recales[t]
            if not any(ct.encre(im, vi, c["zone"], ref, dx, dy) > ct.SEUIL_REMPLI["texte"] for c in self.zones.get(p, [])):
                continue                                                      # ligne vide : rien a lire
            d = decalee(im, dx, dy)
            ligne = np.vstack([d[:self.entete[t]], d[y0:y1]])
            res[f"P{p:02d}"] = jpeg(ligne, qualite)
            res[f"N{p:02d}"] = jpeg(ligne[:, :self.fin_identite[t]], qualite)
        return res

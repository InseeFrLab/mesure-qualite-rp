"""Lire une feuille de logement avec ses gabarits : les cases a cocher (a l'encre, sans gemma) et qui est inscrit.

Regle des cases (reglee sur LS12, 1re moitie ; verifiee sur la 2e : 98,5 % juste ; LS02 outre-mer : 95,2 %) :
  - une case est marquee si son encre depasse 1,5 % ; on lit la plus encree si elle fait 3 fois la 2e ;
  - plusieurs cases marquees -> consigne C9 : la modalite (code) la plus elevee parmi les cases marquees ;
  - aucune case marquee -> vide.
Sexe (tableaux) : une seule case M ou F -> 1 ou 2 ; aucune ou les deux -> vide (la consigne passe alors par le prenom).
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from . import controle as ct

SEUIL_CASE, ECART = 0.015, 3.0


def lire_case(encres: dict[str, float], seuil: float = SEUIL_CASE, ecart: float = ECART) -> str:
    marquees = {k: x for k, x in encres.items() if x > seuil}
    if not marquees:
        return ""
    tri = sorted(marquees.items(), key=lambda kv: kv[1], reverse=True)
    if len(tri) == 1 or tri[0][1] >= ecart * tri[1][1]:
        return tri[0][0]
    return max(marquees, key=lambda k: int(k) if k.isdigit() else -1)          # consigne C9


class LecteurFL:
    """Lit une feuille : images {TABA, TABB, TABC, TABD, LOG} -> reponses et personnes."""

    def __init__(self, gab_tableaux: dict, gab_logement: dict, pages_tableaux: list[np.ndarray],
                 pages_logement: list[np.ndarray], seuil: float = SEUIL_CASE, ecart: float = ECART):
        self.gt, self.gl, self.pt, self.seuil, self.ecart = gab_tableaux, gab_logement, pages_tableaux, seuil, ecart
        self.vl = gab_logement["types"]["LOG"]
        self.page_log = pages_logement[self.vl["position_formulaire"]["page"] - 1]
        self.cases, self.chiffres = defaultdict(list), defaultdict(list)
        for c in self.vl["champs"]:
            g = f"Q{c['question']:02d}" + (f"_L{c['ligne']}" if c.get("ligne") else "")
            (self.cases if c["genre"] == "case" else self.chiffres)[g].append(c)
        self.personnes = {}
        for t, v in gab_tableaux["types"].items():
            for c in v["champs"]:
                if "personne" in c:
                    self.personnes.setdefault(c["personne"], (t, {}))[1][c["id"].split("_", 1)[1]] = c

    @property
    def questions(self) -> list[str]:
        return sorted(self.cases)

    def lire(self, images: dict[str, np.ndarray]) -> dict:
        res = {"questions": {}, "chiffres_ecrits": {}, "personnes": {}}
        ref, pos = self.vl["reference"], self.vl["position_formulaire"]
        im = ct.a_la_taille(images["LOG"], ref)
        dx, dy, score = ct.decalage(self.page_log, pos, im)
        vi = ct.vierge_recale(self.page_log, pos, im.shape, dx, dy)
        res["score_logement"] = round(score, 3)
        for g, cs in self.cases.items():
            enc = {c["id"].rsplit("_", 1)[1]: ct.encre(im, vi, c["zone"], ref, dx, dy) for c in cs}
            res["questions"][g] = lire_case(enc, self.seuil, self.ecart)
        for g, cs in self.chiffres.items():
            res["chiffres_ecrits"][g] = any(ct.encre(im, vi, c["zone"], ref, dx, dy) > ct.SEUIL_REMPLI["chiffre"] for c in cs)
        recales = {}
        for t, v in self.gt["types"].items():
            page = self.pt[v["position_formulaire"]["page"] - 1]
            dx, dy, _ = ct.decalage(page, v["position_formulaire"], images[t])
            recales[t] = (images[t], ct.vierge_recale(page, v["position_formulaire"], images[t].shape, dx, dy), dx, dy, v["reference"])
        for p, (t, cs) in sorted(self.personnes.items()):
            im, vi, dx, dy, ref = recales[t]
            e = {k: ct.encre(im, vi, c["zone"], ref, dx, dy) for k, c in cs.items() if k in ("NOM", "PRENOM", "SEXE_M", "SEXE_F", "ANNEE")}
            inscrit = e["NOM"] > ct.SEUIL_REMPLI["texte"] or e["PRENOM"] > ct.SEUIL_REMPLI["texte"]
            if not inscrit:
                continue
            m, f = e["SEXE_M"] > ct.SEUIL_REMPLI["case"], e["SEXE_F"] > ct.SEUIL_REMPLI["case"]
            res["personnes"][p] = {"tableau": t[-1], "sexe": ("1" if m else "2") if m != f else "",
                                   "annee_ecrite": e["ANNEE"] > ct.SEUIL_REMPLI["chiffre"]}
        return res

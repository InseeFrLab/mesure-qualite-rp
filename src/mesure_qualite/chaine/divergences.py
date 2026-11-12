"""Etape 1 bis : le fichier des divergences recu (tous les lots) mis au format attendu, pour un lot.

Lit le fichier recu sans le modifier, garde le lot, ecrit un Excel avec VARIABLE, NOM_IMAGE, VALEUR_PAD,
VALEUR_PMQ (vide si absente du fichier recu), VALEUR_ATTENDUE et les autres colonnes d'origine.
"""
from __future__ import annotations

import io
import re

import pandas as pd

from .etape import Etape


def lire_csv(octets: bytes) -> pd.DataFrame:
    for enc in ("utf-8", "latin-1"):
        for sep in (";", ",", "\t", "|"):
            try:
                d = pd.read_csv(io.BytesIO(octets), sep=sep, encoding=enc, dtype=str).fillna("")
            except Exception:
                continue
            if d.shape[1] > 5:
                return d
    raise SystemExit("[divergences] format du fichier recu non reconnu")


class Divergences(Etape):
    nom = "divergences"
    limitable = False
    bloquante = False

    def entrees(self) -> list[str]:
        f = self.reglages().get("fichier_recu", "")
        if not f:
            raise SystemExit("[divergences] 'chaine.divergences.fichier_recu' absent de la configuration")
        return [self.chemin(f)]

    def executer(self):
        recu = self.entrees()[0]
        taille_avant = self.fs.info(recu)["size"]
        d = lire_csv(self.fs.cat(recu))
        d.columns = [re.sub(r"[\s\-]+", "_", c.strip().upper()) for c in d.columns]
        col = self.reglages().get("colonne_lot", "LS").upper()
        d = d[d[col].str.strip().str.lstrip("0") == str(self.lot)].copy()
        if "VALEUR_PMQ" not in d.columns:
            d["VALEUR_PMQ"] = ""
        sortie = self.chemin_sortie(self.reglages()["sortie"])
        if not self.essai:
            tampon = io.BytesIO()
            d.to_excel(tampon, index=False)
            self.ecrire(sortie, tampon.getvalue())
            print(f"[divergences] ecrit : {sortie}")
        arbitrees = int((d["VALEUR_ATTENDUE"].str.strip() != "").sum()) if "VALEUR_ATTENDUE" in d.columns else 0
        comptes = {"divergences": len(d), "arbitrees": arbitrees, "sortie": sortie,
                   "par_variable": d["VARIABLE"].str.upper().value_counts().head(20).to_dict() if "VARIABLE" in d.columns else {}}
        controles = {"fichier recu intact": self.fs.info(recu)["size"] == taille_avant,
                     "colonnes attendues presentes": {"VARIABLE", "NOM_IMAGE", "VALEUR_PAD", "VALEUR_ATTENDUE"} <= set(d.columns),
                     "au moins une divergence pour ce lot": len(d) > 0}
        print(f"[divergences] LS{self.lot:02d} : {len(d)} divergences, dont {arbitrees} arbitrees")
        return comptes, controles

"""Etape 4 : le fichier au format Fiqual : une ligne de type 3 par bulletin individuel.

Les colonnes lues sont placees selon "fiqual.colonnes" ; les autres restent vides tant que le dessin
d'enregistrement n'est pas repris. A cote : a_verifier.csv (illisible, vide, ou hors de la liste).
"""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from .consignes import Consignes, norm
from .etape import Etape


def ut_et_numero(scan: str) -> tuple[str, str]:
    """'.../0407_9761_5300000184_BI.jpg' -> ('9761', '5300000184'), tels qu'ecrits dans le nom du fichier."""
    m = Path(str(scan)).stem.split("_")
    if m and not m[-1].isdigit():
        m = m[:-1]
    if len(m) < 2:
        raise ValueError(f"nom de scan inattendu : {scan}")
    return m[-2], m[-1]


def ligne(ut: str, numero: str, valeurs: dict[int, str], nb: int, pos_ut: int, pos_cab: int,
          type_ligne: str = "3", sep: str = "|") -> str:
    c = [""] * max(nb, pos_ut + 1, pos_cab + 1, *(i + 1 for i in valeurs))
    c[0], c[pos_ut], c[pos_cab] = type_ligne, ut, numero
    for i, v in valeurs.items():
        c[i] = str(v).replace(sep, " ").strip()
    return sep.join(c)


class Fiqual(Etape):
    nom = "fiqual"

    def entrees(self) -> list[str]:
        con = self.autre(Consignes)
        return [con.manifeste_chemin, con.fichier]

    @property
    def fichier(self) -> str:
        return f"{self.sortie}/{self.reglages()['nom_fichier'].format(lot=self.lot)}"

    def executer(self):
        from ..lecture.verite import POS_CAB, POS_UT

        r = self.reglages()
        t = pd.read_csv(io.BytesIO(self.fs.cat(self.autre(Consignes).fichier)), dtype=str, keep_default_na=False)
        colonnes = {k: int(v) for k, v in r["colonnes"].items()}
        listes = set((self.cfg.get("consignes", {}).get("listes") or {}))
        lignes, a_verifier = [], []
        for scan, d in t.groupby("scan", sort=True):
            ut, numero = ut_et_numero(scan)
            valeurs = {}
            for champ, lu, dl in zip(d.champ, d.lu, d.dans_liste):
                if champ not in colonnes:
                    continue
                v = norm(lu)
                raison = "illisible" if v == "ILLISIBLE" else "vide" if v in ("", "VIDE") else \
                    "hors liste" if champ in listes and dl != "True" else ""
                if raison:
                    a_verifier.append({"cle": d.cle.iloc[0], "scan": scan, "champ": champ, "lu": v, "raison": raison})
                if r.get("abstentions_en_blanc", True) and v in ("VIDE", "ILLISIBLE"):
                    v = ""
                valeurs[colonnes[champ]] = v
            lignes.append(ligne(ut, numero, valeurs, int(r.get("nb_colonnes", 76)), POS_UT, POS_CAB,
                                str(r.get("type_ligne", "3")), r.get("separateur", "|")))
        av = pd.DataFrame(a_verifier, columns=["cle", "scan", "champ", "lu", "raison"])
        if not self.essai:
            self.ecrire(self.fichier, ("\n".join(lignes) + "\n").encode("utf-8"))
            self.ecrire(f"{self.sortie}/a_verifier.csv", av.to_csv(index=False).encode())
            print(f"[fiqual] ecrit : {self.fichier} ({len(lignes)} lignes)")
        manquants = sorted(set(colonnes) - set(t.champ))
        comptes = {"lignes": len(lignes), "fichier": self.fichier, "a_verifier": len(av),
                   "a_verifier_par_raison": av.raison.value_counts().to_dict(), "colonnes": colonnes}
        print(f"[fiqual] {len(lignes)} bulletins | a verifier : {len(av)} {comptes['a_verifier_par_raison']}")
        controles = {"une ligne par bulletin": len(lignes) == t.scan.nunique(),
                     "tous les champs places ont ete lus": not manquants}
        return comptes, controles

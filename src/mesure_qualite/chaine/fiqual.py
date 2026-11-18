"""Etape 4 : le fichier au format Fiqual : une ligne de type 3 par bulletin individuel.

"fiqual.colonnes" place chaque champ lu : CHAMP ou sujet.CHAMP (quand deux sujets ont un champ du meme nom),
-> un numero de colonne, ou {col, largeur} (zeros devant), {col, drapeaux: n} (cases cochees -> n chiffres 0/1),
{col, codes: {TEXTE: code}}. Les autres colonnes restent vides tant que le dessin d'enregistrement n'est pas repris.
A cote : a_verifier.csv (illisible, vide, ou hors de la liste).
"""
from __future__ import annotations

import io
import re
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


def spec(v) -> dict:
    return dict(v) if isinstance(v, dict) else {"col": int(v)}


def colonnes_de(cfg_colonnes: dict) -> dict[str, dict]:
    return {k: spec(v) for k, v in (cfg_colonnes or {}).items()}


def cle_colonne(colonnes: dict, sujet: str, champ: str) -> str | None:
    if f"{sujet}.{champ}" in colonnes:
        return f"{sujet}.{champ}"
    return champ if champ in colonnes else None


def formater(v: str, s: dict, abstentions_en_blanc: bool = True) -> str:
    """Une valeur deja passee par les consignes -> ce qui s'ecrit dans la colonne."""
    v = norm(v)
    n = int(s.get("drapeaux", 0) or 0)
    if v in ("", "VIDE", "ILLISIBLE"):
        if n and v != "ILLISIBLE":
            return "0" * n
        return "" if abstentions_en_blanc else v
    if s.get("codes"):
        v = str({norm(k): c for k, c in s["codes"].items()}.get(v, v))
    if n:
        cochees = set(re.findall(r"\d", v))
        return "".join("1" if str(i) in cochees else "0" for i in range(1, n + 1))
    if s.get("largeur") and v.isdigit():
        return v.zfill(int(s["largeur"]))
    return v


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
        colonnes = colonnes_de(r["colonnes"])
        doublons = [c for c, n in pd.Series([s["col"] for s in colonnes.values()]).value_counts().items() if n > 1]
        if doublons:
            raise SystemExit(f"[fiqual] colonnes attribuees deux fois : {doublons}")
        listes = set((self.cfg.get("consignes", {}).get("listes") or {}))
        blanc = r.get("abstentions_en_blanc", True)
        lignes, a_verifier, ecrites = [], [], set()
        for scan, d in t.groupby("scan", sort=True):
            ut, numero = ut_et_numero(scan)
            valeurs = {}
            for sujet, champ, lu, dl in zip(d.sujet, d.champ, d.lu, d.dans_liste):
                k = cle_colonne(colonnes, sujet, champ)
                if k is None:
                    continue
                v = norm(lu)
                raison = "illisible" if v == "ILLISIBLE" else "vide" if v in ("", "VIDE") else \
                    "hors liste" if champ in listes and dl != "True" else ""
                if raison in ("illisible", "hors liste"):
                    a_verifier.append({"cle": d.cle.iloc[0], "scan": scan, "sujet": sujet, "champ": champ,
                                       "lu": v, "raison": raison})
                valeurs[colonnes[k]["col"]] = formater(v, colonnes[k], blanc)
                ecrites.add(k)
            lignes.append(ligne(ut, numero, valeurs, int(r.get("nb_colonnes", 76)), POS_UT, POS_CAB,
                                str(r.get("type_ligne", "3")), r.get("separateur", "|")))
        av = pd.DataFrame(a_verifier, columns=["cle", "scan", "sujet", "champ", "lu", "raison"])
        if not self.essai:
            self.ecrire(self.fichier, ("\n".join(lignes) + "\n").encode("utf-8"))
            self.ecrire(f"{self.sortie}/a_verifier.csv", av.to_csv(index=False).encode())
            print(f"[fiqual] ecrit : {self.fichier} ({len(lignes)} lignes)")
        non_lues = sorted(set(colonnes) - ecrites)
        comptes = {"lignes": len(lignes), "fichier": self.fichier, "a_verifier": len(av),
                   "a_verifier_par_raison": av.raison.value_counts().to_dict(),
                   "colonnes_ecrites": {k: colonnes[k]["col"] for k in sorted(ecrites)},
                   "colonnes_non_lues": non_lues}
        print(f"[fiqual] {len(lignes)} bulletins | {len(ecrites)} champs places, {len(non_lues)} pas encore lus "
              f"| a verifier : {len(av)} {comptes['a_verifier_par_raison']}")
        controles = {"une ligne par bulletin": len(lignes) == t.scan.nunique(), "au moins un champ place": bool(ecrites)}
        return comptes, controles

    def pieces_mlflow(self) -> dict:
        """Le Fiqual produit et les valeurs a verifier (donnees reelles : restent dans le MLflow de LS3)."""
        res = {}
        if self.fs.exists(self.fichier):
            res["detail/" + self.fichier.rsplit("/", 1)[-1]] = self.fs.cat(self.fichier)
        if self.fs.exists(f"{self.sortie}/a_verifier.csv"):
            res["detail/a_verifier.csv"] = self.fs.cat(f"{self.sortie}/a_verifier.csv")
        return res

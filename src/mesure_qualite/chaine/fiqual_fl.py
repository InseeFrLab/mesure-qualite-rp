"""Etape 4 bis : les lignes des FEUILLES DE LOGEMENT au format Fiqual.

Une ligne par logement (type 1 en metropole, 2 en outre-mer) et une ligne par personne inscrite (types A a D), ecrites
a partir des valeurs apres consignes (etape consignes_fl). Les colonnes sont celles de la configuration lecture_fl
(les memes que pour la comparaison). Les colonnes qu'on ne lit pas (adresse, identification du logement) restent vides.

Sorties, dans resultats/LSNN/fiqual_fl/ :
  FIQUAL_LSNN_chaine_FL.txt       : les lignes des feuilles de logement (logement, puis ses personnes)
  FIQUAL_LSNN_chaine_complet.txt  : ces lignes, suivies des lignes des bulletins individuels (etape fiqual)
Le fichier de l'etape fiqual (bulletins seuls) n'est pas modifie.
"""
from __future__ import annotations

import io
from collections import Counter

import pandas as pd

from .etape import Etape
from .fiqual import Fiqual, ligne, ut_et_numero
from .lecture_fl import SEP, ConsignesFL, DecoupeFL, reglages_du_lot


def construire(lu: pd.DataFrame, idx: pd.DataFrame, r: dict, propre, bruts: dict, longueurs: dict, pos_ut: int, pos_cab: int,
               sep: str = "|", largeur_personne: int = 2) -> tuple[list[str], dict]:
    """Les lignes Fiqual des feuilles de logement. lu : consignes_fl (cle, sujet, champ, lu) ; idx : index des decoupes FL.
    bruts : cle -> (ut, numero) tels qu'ecrits dans le nom de l'image ; longueurs : type de ligne -> nombre de colonnes."""
    forme = idx.formulaire.iloc[0] if len(idx) else ""
    type_ligne, cols = str(r["type_ligne"][forme]), r["colonnes"][forme]
    chiffres = (r.get("colonnes_chiffres") or {}).get(forme, {})
    cols_p, col_num = r["personnes"]["colonnes"], int(r["personnes"]["colonne_personne"])
    lus = {(k, s.removeprefix("fl_"), c): propre(v) for k, s, c, v in zip(lu.cle, lu.sujet, lu.champ, lu.lu)}
    personnes = {}
    for k, e, t in zip(idx.cle, idx.element, idx.tableau):
        if str(e).startswith("P"):
            personnes.setdefault(k, {})[e] = str(t)
    lignes, c = [], Counter()

    def nb(tp: str, valeurs: dict) -> int:
        return int(longueurs.get(tp) or (max([pos_ut, pos_cab, *valeurs]) + 1))

    for k in sorted(set(idx.cle)):
        ut, numero = bruts.get(k) or tuple(k.split("_", 1))
        v = {}
        for q, col in cols.items():                                   # Q01 ou Q11_L3, comme dans la comparaison
            qq, champ = (q.split("_")[0], q.split("_")[1]) if "_L" in q else (q, "CODE")
            v[int(col)] = lus.get((k, qq, champ), "")
        for q, col in chiffres.items():
            v[int(col)] = next((lus[(k, q, ch)] for ch in ("ANNEE", "NOMBRE") if (k, q, ch) in lus), "")
        lignes.append(ligne(ut, numero, v, nb(type_ligne, v), pos_ut, pos_cab, type_ligne, sep))
        c[type_ligne] += 1
        for e, t in sorted(personnes.get(k, {}).items()):
            tp = t[-1] if t.startswith("TAB") else ""
            if tp not in cols_p:
                c["personne sans tableau connu"] += 1
                continue
            kp = f"{k}{SEP}P{e[1:]}"
            vp = {int(col): lus.get((kp, "identite", ch), lus.get((kp, f"TAB{tp}", ch), "")) for ch, col in cols_p[tp].items()}
            if not any(vp.values()):
                c["ligne de personne vide, non ecrite"] += 1
                continue
            vp[col_num] = f"{int(e[1:]):0{largeur_personne}d}"
            lignes.append(ligne(ut, numero, vp, nb(tp, vp), pos_ut, pos_cab, tp, sep))
            c[tp] += 1
    return lignes, dict(c)


class FiqualFL(Etape):
    nom = "fiqual_fl"
    bloquante = False

    def entrees(self) -> list[str]:
        con = self.autre(ConsignesFL)
        return [con.manifeste_chemin, con.fichier]

    def reglages(self) -> dict:
        return {**self.cfg.get("lecture_fl", {}), **(self.cfg.get("fiqual_fl") or {})}

    @property
    def fichier(self) -> str:
        return f"{self.sortie}/FIQUAL_LS{self.lot:02d}_chaine_FL.txt"

    @property
    def complet(self) -> str:
        return f"{self.sortie}/FIQUAL_LS{self.lot:02d}_chaine_complet.txt"

    def executer(self):
        from ..decoupage import stockage
        from ..lecture.comparaison import normaliser
        from ..lecture.verite import POS_CAB, POS_UT
        from .controle import Controle

        r = self.reglages()
        sep = (self.cfg.get("fiqual") or {}).get("separateur", "|")
        lu = pd.read_csv(io.BytesIO(self.fs.cat(self.autre(ConsignesFL).fichier)), dtype=str).fillna("")
        idx = pd.read_csv(io.BytesIO(self.fs.cat(self.autre(DecoupeFL).index)), dtype=str).fillna("")

        def propre(v: str) -> str:
            v = normaliser(v)
            if v.replace(" ", "").isdigit():                  # chiffres ecrits case par case : "0 4" -> "04" (consigne)
                v = v.replace(" ", "")
            return "" if v in ("VIDE", "NONE", "NULL", "ILLISIBLE") else v

        # le numero de la feuille tel qu'il est ecrit dans le nom de l'image (avec ses zeros)
        bruts = {k: ut_et_numero(v["LOG"][1]) for k, v in self.autre(DecoupeFL).feuilles({"LOG"}).items() if "LOG" in v}
        # nombre de colonnes par type de ligne : configuration, sinon la forme du Fiqual recu du lot, sinon le minimum
        longueurs, source = dict(r.get("nb_colonnes") or {}), "configuration"
        if not longueurs:
            recu = Controle(self.lot, fs=self.fs, cfg=self.cfg).fiqual_recu()
            if recu:
                tailles = {}
                for x in stockage.lire_octets(recu).decode("utf-8", "replace").splitlines():
                    p = x.split(sep)
                    tailles.setdefault(p[0], Counter())[len(p)] += 1
                longueurs, source = {t: n.most_common(1)[0][0] for t, n in tailles.items()}, "forme du Fiqual recu"
            else:
                source = "minimum (derniere colonne ecrite)"
        forme = idx.formulaire.iloc[0] if len(idx) else ""
        r, origine = reglages_du_lot(self, r, forme)                 # colonnes du formulaire du lot, ecrites ou deduites
        lignes, c = construire(lu, idx, r, propre, bruts, {str(k): v for k, v in longueurs.items()}, POS_UT, POS_CAB, sep,
                               int(r.get("largeur_personne", 2)))
        type_ligne = str(r["type_ligne"][forme])
        bi = []
        f_bi = self.autre(Fiqual).fichier
        if self.fs.exists(f_bi):
            bi = [x for x in self.fs.cat(f_bi).decode("utf-8", "replace").splitlines() if x]
        if not self.essai:
            self.ecrire(self.fichier, ("\n".join(lignes) + "\n").encode("utf-8"))
            self.ecrire(self.complet, ("\n".join(lignes + bi) + "\n").encode("utf-8"))
            print(f"[fiqual_fl] ecrit : {self.fichier} ({len(lignes)} lignes) et {self.complet} ({len(lignes) + len(bi)} lignes)")
        feuilles = int(idx.cle.nunique())
        comptes = {"formulaire": forme, "feuilles": feuilles, "lignes_fl": len(lignes), "lignes_bi": len(bi), "par_type": c,
                   "nb_colonnes": {t: longueurs[t] for t in sorted(longueurs) if t in c} or source, "nb_colonnes_source": source,
                   "reglages_formulaire": origine, "colonnes_logement": {**r["colonnes"][forme], **{f"{q}_ECRIT": c_ for q, c_ in
                                                                                         r["colonnes_chiffres"].get(forme, {}).items()}},
                   "fichier": self.fichier, "complet": self.complet}
        print(f"[fiqual_fl] LS{self.lot:02d} {forme} : {feuilles} feuilles | lignes par type {c} | colonnes : {source} | "
              f"complet : {len(lignes)} lignes FL + {len(bi)} lignes BI")
        return comptes, {"une ligne par feuille de logement": c.get(type_ligne, 0) == feuilles,
                         "toutes les personnes ont un tableau connu": c.get("personne sans tableau connu", 0) == 0,
                         "le fichier des bulletins est present": bool(bi)}

"""Etape 3 : les consignes de saisie du PMQ appliquees aux lectures (lecture/saisie.py, inchange),
puis les listes de l'Insee avec la regle prudente : un mot absent de la liste n'est remplace que
s'il a UN SEUL voisin a une lettre pres dans la liste ; sinon il est garde tel quel.

Sortie : resultats/LSNN/consignes/consignes.csv : cle, scan, sujet, champ, lu_brut, lu_consigne, lu, dans_liste, corrige.
"""
from __future__ import annotations

import io
import re
import unicodedata
import zipfile
from collections import defaultdict

import pandas as pd

from .etape import Etape
from .lecture import Lecture

ABSTENTIONS = ("", "VIDE", "ILLISIBLE")


# ---- listes de l'Insee (fonctions pures, testees) ----
def norm(s) -> str:
    s = "" if s is None or (isinstance(s, float) and pd.isna(s)) else str(s)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().upper().strip()
    return re.sub(r"\s+", " ", s)


def lire_liste(octets: bytes) -> dict[str, float]:
    """{mot: frequence} a partir d'un zip Insee (colonne du mot, colonnes numeriques = effectifs)."""
    z = zipfile.ZipFile(io.BytesIO(octets))
    interne = next(n for n in z.namelist() if n.lower().endswith((".csv", ".txt")))
    brut = z.read(interne)
    df = None
    for enc in ("utf-8", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(brut), sep=None, engine="python", encoding=enc, dtype=str)
            break
        except UnicodeDecodeError:
            continue
    cols = list(df.columns)
    connus = [c for c in cols if c.upper() in ("PRENOM", "PREUSUEL", "NOM")]
    col_mot = connus[0] if connus else cols[0]
    num = [c for c in cols if c != col_mot and pd.to_numeric(df[c], errors="coerce").notna().mean() > 0.9
           and c.upper() not in ("SEXE", "PERIODE", "ANNAIS", "DPT", "REG")]
    df["_f"] = df[num].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1) if num else 1
    df["_m"] = df[col_mot].map(norm)
    df = df[df._m.str.match(r"^[A-Z][A-Z' -]*$") & ~df._m.str.startswith(("AUTRES", "_"))]
    mots: dict[str, float] = defaultdict(float)
    for m, f in df.groupby("_m")["_f"].sum().items():   # les prenoms composes comptent aussi mot par mot
        for w in re.split(r"[ '-]+", m):
            if len(w) >= 2:
                mots[w] += f
    return dict(mots)


def index_suppressions(mots) -> dict[str, set]:
    idx: dict[str, set] = defaultdict(set)
    for w in mots:
        idx[w].add(w)
        for i in range(len(w)):
            idx[w[:i] + w[i + 1:]].add(w)
    return idx


def distance1(a: str, b: str) -> bool:
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    if len(a) > len(b):
        a, b = b, a
    return any(b[:i] + b[i + 1:] == a for i in range(len(b)))


def corriger_mot(w: str, mots, idx) -> str:
    """Regle prudente : remplace seulement s'il y a un voisin unique a une lettre pres."""
    if len(w) < 3 or w in mots or not w.isalpha():
        return w
    cand = set(idx.get(w, set()))
    for i in range(len(w)):
        cand |= idx.get(w[:i] + w[i + 1:], set())
    cand = sorted(c for c in cand if distance1(w, c))
    return cand[0] if len(cand) == 1 else w


def corriger(texte, mots, idx) -> str:
    t = norm(texte)
    if t in ABSTENTIONS:
        return t
    return re.sub(r"[A-Z]+", lambda m: corriger_mot(m.group(0), mots, idx), t)


def dans_liste(texte, mots) -> bool:
    t = norm(texte)
    return t not in ABSTENTIONS and all(w in mots for w in re.findall(r"[A-Z]+", t) if len(w) >= 2)


class Consignes(Etape):
    nom = "consignes"

    def entrees(self) -> list[str]:
        lec = self.autre(Lecture)
        return [lec.manifeste_chemin, lec.fichier]

    def reglages(self) -> dict:
        return {**self.cfg["consignes"], "annee_collecte": self.cfg.get("annee_collecte")}

    @property
    def fichier(self) -> str:
        return f"{self.sortie}/consignes.csv"

    def executer(self):
        from ..lecture.saisie import au_format_fiqual
        from ..lecture.sujets import sujet

        lec = pd.read_csv(io.BytesIO(self.fs.cat(self.autre(Lecture).fichier)), dtype=str, keep_default_na=False)
        collecte = int(self.cfg.get("annee_collecte") or 2026)
        morceaux = []
        for nom, d in lec.groupby("sujet"):
            f = au_format_fiqual(d[["cle", "champ", "lu"]].copy(), sujet(nom), collecte)
            f = f.merge(d[["cle", "scan"]].drop_duplicates("cle"), on="cle", how="left").assign(sujet=nom)
            morceaux.append(f)
        t = pd.concat(morceaux, ignore_index=True)
        t["lu_consigne"] = t["lu"].fillna("")
        t["dans_liste"], t["corrige"] = "", False
        comptes = {"lignes": len(t), "bulletins": int(t.cle.nunique())}
        for champ, liste in (self.reglages().get("listes") or {}).items():
            mots = lire_liste(self.fs.cat(self.chemin(liste)))
            idx = index_suppressions(mots)
            m = t.champ == champ
            t.loc[m, "lu"] = t.loc[m, "lu_consigne"].map(lambda v: corriger(v, mots, idx))
            t.loc[m, "corrige"] = t.loc[m, "lu"] != t.loc[m, "lu_consigne"].map(norm)
            t.loc[m, "dans_liste"] = t.loc[m, "lu"].map(lambda v: str(dans_liste(v, mots)))
            comptes[champ] = {"liste": liste, "mots_liste": len(mots), "corriges": int(t.loc[m, "corrige"].sum()),
                              "dans_liste": int((t.loc[m, "dans_liste"] == "True").sum()), "lignes": int(m.sum())}
            print(f"[consignes] {champ} : {comptes[champ]['corriges']} corriges par la liste, "
                  f"{comptes[champ]['dans_liste']}/{int(m.sum())} dans la liste")
        colonnes = ["cle", "scan", "sujet", "champ", "lu_brut", "lu_consigne", "lu", "dans_liste", "corrige"]
        if not self.essai:
            self.ecrire(self.fichier, t[colonnes].to_csv(index=False).encode())
            print(f"[consignes] ecrit : {self.fichier}")
        controles = {"chaque lecture a sa valeur": len(t) == len(lec),
                     "aucun bulletin sans scan": bool(t.scan.notna().all() and (t.scan != "").all())}
        return comptes, controles

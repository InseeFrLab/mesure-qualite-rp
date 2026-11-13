"""Etape 3 : les consignes de saisie du PMQ appliquees aux lectures, en trois couches :
  1. lecture/saisie.py (inchange) pour les sujets qui y ont des regles (identite, sexe, naissance, adresse) ;
  2. pour les autres, des regles PAR TYPE de champ (configs/chaine.yaml, consignes.regles) :
     cases -> le code de la case (chiffre lu, ou libelle -> code d'apres l'aide du champ ; plusieurs cases -> regle
     du champ, "max" par defaut), lieu -> commune(), departement -> departement(), pays -> pays(valeur, departement) ;
  3. les filtres du questionnaire (consignes.filtres) : un champ est mis a blanc si la question devait etre sautee ;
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


# ---- regles par type de champ et filtres (fonctions pures, testees) ----
def modalites(aide: str) -> list[tuple[str, str]]:
    """'1 marie, 2 pacse, 3 concubinage...' -> [('1', 'MARIE'), ('2', 'PACSE'), ...] (libelles de l'aide du champ)."""
    return [(c, l.strip()) for c, l in re.findall(r"(\d+)\s+(?:SI\s+)?([A-Z][A-Z' ]*)", norm(aide))]


def code_case(valeur, mods: list[tuple[str, str]], plusieurs: str = "max") -> str:
    """Ce que le modele a rendu pour une question a cases -> le code de la case.
    '1 MARIE' -> '1' ; 'VIDE VIDE 3' -> '3' ; 'MARIE' -> '1' (par le libelle) ; '05 07' -> '07' si plusieurs=max."""
    v = norm(valeur)
    if v in ABSTENTIONS:
        return v
    nums = re.findall(r"\d+", v)
    if len(nums) == 1:
        return nums[0]
    if len(nums) > 1:
        if plusieurs == "premier":
            return nums[0]
        if plusieurs == "a_verifier":
            return "ILLISIBLE"
        return max(nums, key=int)
    mots = re.sub(r"\bVIDE\b", " ", v).split()
    texte = " ".join(mots)
    cand = {c for c, l in mods if texte and (l == texte or l.startswith(texte) or texte in l.split())}
    return cand.pop() if len(cand) == 1 else v


def appliquer_regles(t: pd.DataFrame, champs: dict, regles: dict, fonctions: dict) -> pd.DataFrame:
    """t : cle, sujet, champ, lu. champs : (sujet, champ) -> (type, aide). Modifie "lu" des sujets sans regle propre."""
    deja = set(regles.get("sujets_deja_traites") or [])
    par_type = regles.get("par_type") or {}
    plusieurs = regles.get("plusieurs_cases") or {}
    pays = regles.get("pays") or {}
    t = t.copy()
    valeurs = {(k, c): v for k, c, v in zip(t.cle, t.champ, t.lu)}
    nouveaux = []
    for k, s, c, v in zip(t.cle, t.sujet, t.champ, t.lu):
        if s in deja or (s, c) not in champs:
            nouveaux.append(v)
            continue
        typ, aide = champs[(s, c)]
        if c in pays:
            nouveaux.append(fonctions["pays"](v, fonctions["departement"](valeurs.get((k, pays[c]), ""))))
            continue
        regle = par_type.get(typ)
        if regle == "code":
            nouveaux.append(code_case(v, modalites(aide), plusieurs.get(c, "max")))
        elif regle in fonctions:
            nouveaux.append(fonctions[regle](v))
        else:
            nouveaux.append(norm(v))
    t["lu"] = nouveaux
    return t


def appliquer_filtres(t: pd.DataFrame, filtres: dict) -> tuple[pd.DataFrame, int]:
    """filtres : champ -> {autre_champ: [valeurs admises]}. Le champ est mis a blanc si la condition n'est pas remplie."""
    if not filtres:
        return t, 0
    t = t.copy()
    valeurs = {(k, c): norm(v) for k, c, v in zip(t.cle, t.champ, t.lu)}
    blancs = 0
    nouveaux = []
    for k, c, v in zip(t.cle, t.champ, t.lu):
        cond = filtres.get(c)
        if cond and not all(valeurs.get((k, a), "").lstrip("0") in {str(x).lstrip("0") for x in admis}
                            for a, admis in cond.items()) and norm(v) not in ("", "VIDE"):
            nouveaux.append("")
            blancs += 1
        else:
            nouveaux.append(v)
    t["lu"] = nouveaux
    return t, blancs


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
        from ..lecture import saisie
        from ..lecture.saisie import au_format_fiqual
        from ..lecture.sujets import sujet

        lec = pd.read_csv(io.BytesIO(self.fs.cat(self.autre(Lecture).fichier)), dtype=str, keep_default_na=False)
        collecte = int(self.cfg.get("annee_collecte") or 2026)
        morceaux = []
        for nom, d in lec.groupby("sujet"):
            f = au_format_fiqual(d[["cle", "champ", "lu"]].copy(), sujet(nom), collecte)
            if "lu_brut" not in f.columns:                  # sujet sans consigne particuliere : recopie
                f["lu_brut"] = f["lu"]
            f = f.merge(d[["cle", "scan"]].drop_duplicates("cle"), on="cle", how="left").assign(sujet=nom)
            morceaux.append(f)
        t = pd.concat(morceaux, ignore_index=True)
        t["lu"] = t["lu"].fillna("")
        champs = {(n, c.nom): (c.type, c.aide) for n in t.sujet.unique() for c in sujet(n).champs}
        fonctions = {"commune": saisie.commune, "departement": saisie.departement, "pays": saisie.pays}
        t = appliquer_regles(t, champs, self.reglages().get("regles") or {}, fonctions)
        t, blancs = appliquer_filtres(t, self.reglages().get("filtres") or {})
        t["lu_consigne"] = t["lu"].fillna("")
        t["dans_liste"], t["corrige"] = "", False
        comptes = {"lignes": len(t), "bulletins": int(t.cle.nunique()), "mis_a_blanc_par_filtre": blancs}
        print(f"[consignes] regles par type appliquees | {blancs} valeurs mises a blanc par les filtres")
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

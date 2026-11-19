"""Etape 5 (evaluation) : le Fiqual produit juge contre la VERITE du lot, et compare au Fiqual recu.

La verite d'un champ d'un bulletin :
  A : pas de divergence pour ce champ -> la valeur du Fiqual recu (les deux saisies sont d'accord) ;
  B : une divergence arbitree par le SeRN -> la valeur arbitree ;
  C : une divergence non arbitree -> exclu de la mesure.
Sortie : resultats/LSNN/controle/mesure.csv (un champ par ligne : n, justes, taux, intervalle de Wilson, nA, nB, nC)
et, par sujet, le taux de bulletins dont tous les champs sont justes. Seules les colonnes ecrites sont jugees.
"""
from __future__ import annotations

import io
import json
import math
import re
from pathlib import Path

import pandas as pd

from .divergences import Divergences
from .etape import Etape, version_code
from .fiqual import Fiqual


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Intervalle de confiance a 95 % d'une proportion k/n (en %)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(100 * (c - m), 1), round(100 * (c + m), 1))


def fiqual_le_plus_recent(fichiers: list[str], motif: str) -> str | None:
    """Parmi les fichiers dont le nom contient le motif, le plus recent (les noms commencent par la date AAAAMMJJ)."""
    candidats = sorted(f for f in fichiers if motif in f.rsplit("/", 1)[-1] and f.lower().endswith(".txt"))
    return candidats[-1] if candidats else None


def distance(a: str, b: str) -> int:
    """Nombre de lettres a changer, ajouter ou enlever pour passer de a a b."""
    prec = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cour = [i]
        for j, y in enumerate(b, 1):
            cour.append(min(prec[j] + 1, cour[j - 1] + 1, prec[j - 1] + (x != y)))
        prec = cour
    return prec[-1]


def genre_erreur(lu: str, vrai: str) -> str:
    if not lu:
        return "manquant (rien ecrit)"
    if not vrai:
        return "en trop (rien attendu)"
    return "proche (1-2 lettres)" if distance(lu, vrai) <= 2 else "different"


def juger(produit: dict, recu: dict, colonnes: dict[str, int], divergences: dict, normaliser,
          groupes: dict | None = None, erreurs: list | None = None) -> tuple[pd.DataFrame, dict]:
    """produit, recu : cle -> ligne (liste de champs). divergences : (cle, champ) -> valeur arbitree ou None (C).
    Renvoie la table par champ et le taux par sujet. erreurs (liste) : y ajoute chaque champ faux
    (cle, champ, produit, attendu, source A/B, genre)."""
    communs = sorted(set(produit) & set(recu))

    def brut(lig, i):
        return str(lig[i]).strip() if lig is not None and len(lig) > i else ""

    def val(lig, i):
        return normaliser(lig[i]) if lig is not None and len(lig) > i else ""

    lignes, juste = [], {}
    for champ, i in colonnes.items():
        n = k = na = nb = nc = 0
        for c in communs:
            if (c, champ) in divergences:
                vrai = divergences[(c, champ)]
                if vrai is None:
                    nc += 1
                    juste[(c, champ)] = None
                    continue
                attendu, source = str(vrai).strip(), "B"
                vrai, nb = normaliser(vrai), nb + 1
            else:
                attendu, source = brut(recu[c], i), "A"
                vrai, na = val(recu[c], i), na + 1
            lu = val(produit[c], i)
            ok = lu == vrai or (lu.isdigit() and vrai.isdigit() and int(lu) == int(vrai))
            juste[(c, champ)] = ok
            if not ok and erreurs is not None:
                erreurs.append({"cle": c, "champ": champ, "produit": brut(produit[c], i), "attendu": attendu,
                                "source": source, "genre": genre_erreur(lu, vrai)})
            n, k = n + 1, k + ok
        bas, haut = wilson(k, n)
        lignes.append({"champ": champ, "n": n, "justes": k, "taux_pct": round(100 * k / n, 1) if n else None,
                       "ic_bas": bas, "ic_haut": haut, "n_A": na, "n_B": nb, "n_C": nc})
    sujets = {}
    for g, membres in (groupes or {}).items():
        m = [x for x in membres if x in colonnes]
        if len(m) < 2:
            continue
        etats = [[juste.get((c, x)) for x in m] for c in communs]
        valides = [e for e in etats if None not in e]
        k = sum(all(e) for e in valides)
        sujets[g] = {"n": len(valides), "justes": k, "taux_pct": round(100 * k / len(valides), 1) if valides else None,
                     "ic": wilson(k, len(valides))}
    return pd.DataFrame(lignes), sujets


def lire_excel(octets: bytes) -> pd.DataFrame:
    """Un fichier Excel recu (divergences). Si openpyxl manque (image des pods Argo), on l'installe depuis
    le depot de paquets de la plateforme (PIP_INDEX_URL), une fois, puis on lit."""
    try:
        import openpyxl  # noqa: F401
    except ImportError:
        import importlib
        import site
        import subprocess
        import sys
        print("[controle] openpyxl absent : installation")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--user", "openpyxl"], check=True)
        sys.path.append(site.getusersitepackages())
        importlib.invalidate_caches()
    return pd.read_excel(io.BytesIO(octets), dtype=str).fillna("")


class Controle(Etape):
    nom = "controle"
    bloquante = False

    def entrees(self) -> list[str]:
        f = self.autre(Fiqual)
        return [f.manifeste_chemin, f.fichier]

    def fiqual_recu(self) -> str | None:
        motif = (self.cfg["controle"].get("motif_fiqual") or "").format(lot=self.lot)
        if motif:
            dossier = self.chemin(self.cfg["controle"].get("dossier_fiqual", ""))
            try:
                fichiers = self.fs.find(dossier, maxdepth=2)
            except TypeError:
                fichiers = self.fs.find(dossier)
            trouve = fiqual_le_plus_recent(fichiers, motif)
            return self.s3(trouve) if trouve else None
        from ..decoupage import stockage
        from ..decoupage.campagne import lire_configuration, racine_donnees

        c = lire_configuration()
        camp = (c.get("campagnes") or {}).get(self.cfg["controle"]["campagne"].format(lot=self.lot)) or {}
        if not camp.get("fiqual"):
            return None
        return stockage.joindre(stockage.joindre(racine_donnees(c), camp["racine"]), camp["fiqual"])

    def divergences(self, colonnes: dict) -> dict:
        """(cle, champ) -> valeur arbitree, ou None si la divergence n'est pas arbitree."""
        from ..lecture.sujets import sujet
        from ..lecture.verite import cle_image

        chemin = self.autre(Divergences).chemin_sortie(self.cfg["divergences"]["sortie"])
        if not self.fs.exists(chemin):
            print(f"[controle] pas de fichier de divergences pour LS{self.lot:02d} ({chemin}) : tout est juge en A")
            return {}
        d = lire_excel(self.fs.cat(chemin))
        d.columns = [re.sub(r"[\s\-]+", "_", c.strip().upper()) for c in d.columns]
        d["cle"] = d.NOM_IMAGE.map(cle_image)
        champ_de = {}
        for n in self.cfg["lecture"]["sujets"]:
            for ch in sujet(n).champs:
                k = f"{n}.{ch.nom}" if f"{n}.{ch.nom}" in colonnes else ch.nom
                if k in colonnes:
                    champ_de.setdefault(k, ch)
        res = {}
        for cle, var, att in zip(d.cle, d.VARIABLE.str.strip().str.upper(), d.VALEUR_ATTENDUE.str.strip()):
            for k, ch in champ_de.items():
                if ch.reconnait(var):
                    res[(cle, k)] = att or None
        return res

    def executer(self):
        from ..decoupage import stockage
        from ..lecture.comparaison import normaliser
        from ..lecture.sujets import sujet
        from ..lecture.verite import lire_fiqual

        recu = self.fiqual_recu()
        if not recu:
            print(f"[controle] LS{self.lot:02d} : pas de Fiqual recu, rien a comparer")
            return {"compare": False}, {}
        print(f"[controle] Fiqual recu : {recu.rsplit('/', 1)[-1]}")
        f = self.autre(Fiqual)
        colonnes = json.loads(self.fs.cat(f.manifeste_chemin))["comptes"]["colonnes_ecrites"]
        groupes = {}
        for n in self.cfg["lecture"]["sujets"]:
            s = sujet(n)
            groupes[n] = [k for k in colonnes if k in s.noms_champs or k in {f"{n}.{c}" for c in s.noms_champs}]
        type_ligne = str(f.reglages().get("type_ligne", "3"))
        r, p = lire_fiqual([recu], type_ligne), lire_fiqual([self.s3(f.fichier)], type_ligne)
        erreurs = []
        table, sujets = juger(p, r, colonnes, self.divergences(colonnes), normaliser, groupes, erreurs)
        erreurs = self.completer_erreurs(pd.DataFrame(erreurs, columns=["cle", "champ", "produit", "attendu", "source", "genre"]),
                                         groupes)
        lot = f"LS{self.lot:02d}"
        info = {"Fiqual recu": recu.rsplit("/", 1)[-1], "bulletins communs": len(set(p) & set(r)),
                "lecteur": self.cfg["lecture"].get("lecteur"), "code": version_code()}
        lecture = self.comptes_de("lecture")
        if not self.essai:
            from . import pages

            self.ecrire(f"{self.sortie}/mesure.csv", table.to_csv(index=False).encode())
            self.ecrire(f"{self.sortie}/mesure_sujets.json", json.dumps(sujets, ensure_ascii=False, indent=1).encode())
            self.ecrire(f"{self.sortie}/erreurs.csv", erreurs.drop(columns=["_sujet"], errors="ignore").to_csv(index=False).encode())
            self.ecrire(f"{self.sortie}/synthese.html", pages.synthese_lot(lot, table, sujets, lecture, info).encode())
            m = int(self.reglages().get("erreurs_html_max_par_champ", 12))
            self.ecrire(f"{self.sortie}/erreurs.html", pages.erreurs_lot(lot, erreurs, table, self.lire_vignette, m).encode())
            print(f"[controle] pages : {self.sortie}/synthese.html et erreurs.html ({len(erreurs)} erreurs)")
        print(f"[controle] LS{self.lot:02d} : {len(set(p) & set(r))} bulletins communs (recus {len(r)}, produits {len(p)})")
        for x in table.itertuples():
            print(f"[controle]   {x.champ:28s} {x.taux_pct!s:>6} %  [{x.ic_bas} ; {x.ic_haut}]  n={x.n} (A {x.n_A}, B {x.n_B}, exclus {x.n_C})")
        for g, v in sujets.items():
            print(f"[controle]   sujet {g:22s} {v['taux_pct']!s:>6} %  (tous ses champs justes, n={v['n']})")
        comptes = {"compare": True, "fiqual_recu": recu.rsplit("/", 1)[-1], "bulletins_recus": len(r),
                   "bulletins_produits": len(p), "communs": len(set(p) & set(r)), "erreurs": len(erreurs),
                   "taux_par_champ": dict(zip(table.champ, table.taux_pct)),
                   "ic_bas_par_champ": dict(zip(table.champ, table.ic_bas)),
                   "ic_haut_par_champ": dict(zip(table.champ, table.ic_haut)),
                   "n_par_champ": dict(zip(table.champ, table.n)),
                   "taux_par_sujet": {g: v["taux_pct"] for g, v in sujets.items()}}
        return comptes, {"tous les bulletins produits sont dans le Fiqual recu": comptes["communs"] == len(p)}

    # ---- pour la page des erreurs ----
    def comptes_de(self, nom: str) -> dict:
        from .lecture import Lecture

        try:
            return json.loads(self.fs.cat(self.autre(Lecture).manifeste_chemin)).get("comptes", {}) if nom == "lecture" else {}
        except Exception:  # noqa: BLE001
            return {}

    def completer_erreurs(self, erreurs: pd.DataFrame, groupes: dict) -> pd.DataFrame:
        """Ajoute le sujet de chaque champ et ce que le modele a lu avant les consignes (consignes.csv)."""
        from .consignes import Consignes

        sujet_de = self._sujet_de = {k: g for g, membres in groupes.items() for k in membres}
        erreurs["_sujet"] = erreurs.champ.map(sujet_de)
        erreurs["lu_modele"] = ""
        try:
            c = pd.read_csv(io.BytesIO(self.fs.cat(self.autre(Consignes).fichier)), dtype=str).fillna("")
            brut = {(a, s, ch): v for a, s, ch, v in zip(c.cle, c.sujet, c.champ, c.lu_brut)}
            erreurs["lu_modele"] = [brut.get((k, s, ch.split(".")[-1]), "") for k, s, ch in
                                    zip(erreurs.cle, erreurs._sujet, erreurs.champ)]
        except Exception as e:  # noqa: BLE001
            print(f"[controle] lu par le modele non disponible : {e}")
        return erreurs.sort_values(["champ", "genre", "cle"]).reset_index(drop=True)

    def lire_vignette(self, cle: str, champ: str) -> bytes | None:
        """La decoupe (le bloc de la question) que le modele a lue pour ce bulletin et ce champ."""
        from ..decoupage import stockage
        from .lecture import Lecture

        if not hasattr(self, "_decoupes"):
            try:
                self._decoupes = {nom: dict(zip(t.cle, t.decoupe)) for nom, (_, t) in self.autre(Lecture).images_par_sujet().items()}
            except Exception as e:  # noqa: BLE001
                print(f"[controle] vignettes non disponibles : {e}")
                self._decoupes = {}
        chemin = self._decoupes.get(getattr(self, "_sujet_de", {}).get(champ), {}).get(cle)
        try:
            return stockage.lire_octets(chemin) if chemin else None
        except Exception:  # noqa: BLE001
            return None

    def pieces_mlflow(self) -> dict:
        """Pour MLflow : synthese et tableaux (taux), et le detail (erreurs reelles : restent sur LS3)."""
        res = {}
        for f, dest in [("synthese.html", "synthese.html"), ("mesure.csv", "tableaux/mesure.csv"),
                        ("mesure_sujets.json", "tableaux/mesure_sujets.json"), ("erreurs.html", "detail/erreurs.html"),
                        ("erreurs.csv", "detail/erreurs.csv")]:
            if self.fs.exists(f"{self.sortie}/{f}"):
                res[dest] = self.fs.cat(f"{self.sortie}/{f}")
        return res


def bilan(fs, cfg: dict, lots: list[int], espace: str = "") -> pd.DataFrame:
    """Rassemble les mesures de plusieurs lots : une ligne par (lot, champ) + une ligne TOTAL par champ."""
    morceaux = []
    for lot in lots:
        c = Controle(lot, fs=fs, cfg=cfg, espace=espace)
        chemin = f"{c.sortie}/mesure.csv"
        if not fs.exists(chemin):
            print(f"[bilan] LS{lot:02d} : pas encore de mesure")
            continue
        t = pd.read_csv(io.BytesIO(fs.cat(chemin)))
        morceaux.append(t.assign(lot=f"LS{lot:02d}"))
    if not morceaux:
        return pd.DataFrame()
    t = pd.concat(morceaux, ignore_index=True)
    tot = t.groupby("champ", sort=False)[["n", "justes", "n_A", "n_B", "n_C"]].sum().reset_index()
    tot["taux_pct"] = (100 * tot.justes / tot.n).round(1)
    tot[["ic_bas", "ic_haut"]] = [wilson(int(k), int(n)) for k, n in zip(tot.justes, tot.n)]
    tot["lot"] = "TOTAL"
    return pd.concat([t, tot], ignore_index=True)[["lot", "champ", "n", "justes", "taux_pct", "ic_bas", "ic_haut", "n_A", "n_B", "n_C"]]

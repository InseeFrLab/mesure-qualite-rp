"""Lecture des cases de la FL a l'ENCRE (sans gemma) : outil de COMPARAISON, pas la production (qui lit avec gemma).

lecture_fl_encre : cases a cocher (seuil 1,5 %, consigne C9) et personnes inscrites ; controle_fl_encre : contre le Fiqual.
LS12 : 98,5 % des cases justes ; LS02 : 95,2 %. Sert a juger gemma et a reperer les cas ou les deux lecteurs divergent.
"""
from __future__ import annotations

import io
import zipfile
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import yaml

from .etape import Etape
from .gabarit import Gabarit
from .ingestion import Ingestion, suffixe


class LectureFLEncre(Etape):
    nom = "lecture_fl_encre"
    bloquante = False         # a passer a True quand la FL entrera dans le Fiqual produit

    def entrees(self) -> list[str]:
        return [self.manifeste_de(Gabarit), self.manifeste_de(Ingestion)]

    def reglages(self) -> dict:
        return self.cfg.get("lecture_fl", {})

    def feuilles(self, types: set[str]) -> dict[str, dict[str, tuple[str, str]]]:
        """Les FL du lot : cle -> {type d'image: (zip, nom)} (une feuille peut etre repartie sur plusieurs zips)."""
        from ..lecture.verite import cle_image

        res = defaultdict(dict)
        for z in self.autre(Ingestion).entrees():
            with self.fs.open(z, "rb") as fz, zipfile.ZipFile(fz) as zz:
                for n in zz.namelist():
                    s = suffixe(n)
                    if s in types:
                        res[cle_image(n)][s] = (z, n)
        return res

    def executer(self):
        from PIL import Image

        from ..fl import formulaire
        from ..fl.lecture import LecteurFL

        g = self.autre(Gabarit)
        m = g.manifeste()
        if not m or m.get("statut") != "ok":
            raise SystemExit(f"[lecture_fl] LS{self.lot:02d} : le gabarit n'est pas valide (lancer l'etape gabarit)")
        c = m["comptes"]
        forme = c["formulaire_logement"]
        gt, gl = yaml.safe_load(self.fs.cat(c["tableaux"]["gabarit"])), yaml.safe_load(self.fs.cat(c["logement"]["gabarit"]))
        pdfs = g.pdfs()
        source = g.source_tableaux()
        lecteur = LecteurFL(gt, gl, formulaire.pages(self.fs.cat(pdfs[source])), formulaire.pages(self.fs.cat(pdfs[forme])),
                            **{k: v for k, v in (self.reglages().get("regle") or {}).items() if k in ("seuil", "ecart")})
        types = set(gt["types"]) | {"LOG"}
        toutes = self.feuilles(types)
        completes = sorted(k for k, v in toutes.items() if types <= set(v))
        cles = completes[: self.limite] if self.limite else completes
        print(f"[lecture_fl] LS{self.lot:02d} : formulaire {forme} | {len(toutes)} feuilles, {len(completes)} completes, {len(cles)} lues")
        if self.essai:
            return {"feuilles": len(toutes), "completes": len(completes)}, {}
        logements, personnes, ouverts = [], [], {}
        for i, k in enumerate(cles, 1):
            img = {}
            for t in types:
                z, n = toutes[k][t]
                if z not in ouverts:
                    ouverts[z] = zipfile.ZipFile(self.fs.open(z, "rb"))
                img[t] = np.asarray(Image.open(io.BytesIO(ouverts[z].read(n))).convert("L"))
            r = lecteur.lire(img)
            logements.append({"cle": k, "formulaire": forme, "score_logement": r["score_logement"], **r["questions"],
                              **{f"{q}_ECRIT": int(v) for q, v in r["chiffres_ecrits"].items()}})
            for p, v in r["personnes"].items():
                personnes.append({"cle": k, "personne": p, "tableau": v["tableau"], "sexe": v["sexe"],
                                  "annee_ecrite": int(v["annee_ecrite"])})
            if i % 200 == 0:
                print(f"[lecture_fl]   {i}/{len(cles)} feuilles")
        tl, tp = pd.DataFrame(logements), pd.DataFrame(personnes, columns=["cle", "personne", "tableau", "sexe", "annee_ecrite"])
        self.ecrire(f"{self.sortie}/logements.csv", tl.to_csv(index=False).encode())
        self.ecrire(f"{self.sortie}/personnes.csv", tp.to_csv(index=False).encode())
        repondues = {q: round(float((tl[q].astype(str) != "").mean()), 4) for q in lecteur.questions} if len(tl) else {}
        comptes = {"formulaire": forme, "feuilles": len(toutes), "feuilles_completes": len(completes), "feuilles_lues": len(tl),
                   "personnes": len(tp), "personnes_par_feuille": round(len(tp) / max(1, len(tl)), 2),
                   "sexe_vide": round(float((tp.sexe == "").mean()), 4) if len(tp) else None,
                   "score_logement_median": round(float(tl.score_logement.median()), 3) if len(tl) else None,
                   "repondue": repondues}
        r = self.reglages()
        controles = {
            f"au moins {r.get('part_feuilles_min', 0.99):.0%} des feuilles completes (5 images)":
                len(completes) >= r.get("part_feuilles_min", 0.99) * len(toutes),
            "page logement recalee (score median >= 0.4)": (comptes["score_logement_median"] or 0) >= 0.4,
        }
        print(f"[lecture_fl] {len(tl)} feuilles lues | {len(tp)} personnes | sexe vide {comptes['sexe_vide']} | "
              f"score logement {comptes['score_logement_median']}")
        return comptes, controles


class ControleFLEncre(Etape):
    nom = "controle_fl_encre"
    bloquante = False

    def entrees(self) -> list[str]:
        return [self.manifeste_de(LectureFLEncre)]

    def reglages(self) -> dict:
        return self.cfg.get("lecture_fl", {})

    def executer(self):
        from ..decoupage import stockage
        from ..lecture.verite import POS_CAB, POS_UT, cle
        from .controle import Controle

        lf = self.autre(LectureFLEncre)
        tl = pd.read_csv(io.BytesIO(self.fs.cat(f"{lf.sortie}/logements.csv")), dtype=str).fillna("")
        tp = pd.read_csv(io.BytesIO(self.fs.cat(f"{lf.sortie}/personnes.csv")), dtype=str).fillna("")
        from .lecture_fl import reglages_du_lot

        forme = tl.formulaire.iloc[0] if len(tl) else ""
        r, _ = reglages_du_lot(self, self.reglages(), forme)
        type_ligne = str(r["type_ligne"][forme])
        colonnes, chiffres = r["colonnes"][forme], r.get("colonnes_chiffres", {}).get(forme, {})
        recu = Controle(self.lot, fs=self.fs, cfg=self.cfg).fiqual_recu()
        if not recu:
            raise SystemExit(f"[controle_fl] LS{self.lot:02d} : pas de Fiqual recu, rien a comparer")
        lignes = [x.split("|") for x in stockage.lire_octets(recu).decode("utf-8", "replace").splitlines()]
        fl = {cle(x[POS_UT], x[POS_CAB]): x for x in lignes if x and x[0] == type_ligne}
        pers = defaultdict(dict)
        for x in lignes:
            if x and x[0] in ("A", "B", "C", "D") and len(x) > 13:
                pers[cle(x[POS_UT], x[POS_CAB])][int(x[10])] = x[13].strip()
        res = defaultdict(Counter)
        for row in tl.itertuples(index=False):
            ligne = fl.get(row.cle)
            if ligne is None:
                res["_"]["feuille absente du Fiqual"] += 1
                continue
            d = row._asdict()
            for q, col in colonnes.items():
                lu, vrai = str(d.get(q, "")), (ligne[col].strip() if len(ligne) > col else "")
                res[q]["juste" if lu == vrai and vrai else "vide/vide" if lu == vrai else
                       "rien lu" if not lu else "lu, Fiqual vide" if not vrai else "faux"] += 1
            for q, col in chiffres.items():
                ecrit, vrai = d.get(f"{q}_ECRIT", "0") == "1", bool(ligne[col].strip()) if len(ligne) > col else False
                res[f"{q}_ECRIT"]["accord" if ecrit == vrai else "desaccord"] += 1
        inscrits = {(k, int(p)): s for k, p, s in zip(tp.cle, tp.personne, tp.sexe)}
        for k in set(tl.cle):
            for p in range(1, 17):
                lu, vrai = (k, p) in inscrits, p in pers.get(k, {})
                res["personnes"]["accord" if lu == vrai else "desaccord"] += 1
                if lu and vrai and inscrits[(k, p)] and pers[k][p] in ("1", "2"):
                    res["sexe"]["juste" if inscrits[(k, p)] == pers[k][p] else "faux"] += 1
        table = []
        for q, c in res.items():
            n = sum(c.values())
            remplis = n - c.get("vide/vide", 0)
            table.append({"question": q, "n": n, **dict(c),
                          "justes_parmi_remplis": round(c["juste"] / remplis, 4) if "juste" in c and remplis else None,
                          "accord": round(c["accord"] / n, 4) if "accord" in c else None})
        t = pd.DataFrame(table).sort_values("question")
        self.ecrire(f"{self.sortie}/questions.csv", t.to_csv(index=False).encode())
        q = t[t.question.isin(list(colonnes))]
        justes = int(q.juste.sum()) if "juste" in q else 0
        remplis = int((q.n - q.get("vide/vide", 0).fillna(0)).sum()) if len(q) else 0
        comptes = {"formulaire": forme, "feuilles": len(tl), "logement_justes": round(justes / max(1, remplis), 4),
                   "personnes_accord": round(res["personnes"]["accord"] / max(1, sum(res["personnes"].values())), 4),
                   "sexe_justes": round(res["sexe"]["juste"] / max(1, sum(res["sexe"].values())), 4),
                   "par_question": {x.question: x.justes_parmi_remplis for x in q.itertuples() if x.justes_parmi_remplis is not None}}
        print(t.to_string(index=False))
        print(f"[controle_fl] LS{self.lot:02d} {forme} : cases du logement {comptes['logement_justes']:.1%} | "
              f"personnes {comptes['personnes_accord']:.1%} | sexe {comptes['sexe_justes']:.1%}")
        return comptes, {}

    def pieces_mlflow(self) -> dict:
        try:
            return {"controle_fl/questions.csv": self.fs.cat(f"{self.sortie}/questions.csv").decode()}
        except Exception:  # noqa: BLE001
            return {}

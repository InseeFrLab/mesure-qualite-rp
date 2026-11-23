"""Etape 2b : faire lire les decoupes par le lecteur choisi dans la configuration (aujourd'hui gemma 4).

Appelle lecture.campagne.lire_tout tel quel : cache (rien n'est relu deux fois), garde-fous, reprise.
Sortie : resultats/LSNN/lecture/lectures.csv, une ligne par (bulletin, champ) : cle, scan, sujet, champ, lu, json_ok.
Changer de lecteur (un OCR plus tard) = changer "lecture.lecteur" ; les etapes suivantes ne changent pas.
"""
from __future__ import annotations

import io
import time

import pandas as pd

from .decoupe import Decoupe
from .etape import Etape


class Lecture(Etape):
    nom = "lecture"

    def entrees(self) -> list[str]:
        return [self.manifeste_de(Decoupe)]

    @property
    def fichier(self) -> str:
        return f"{self.sortie}/lectures.csv"

    def lecteur(self):
        from ..lecture.modeles import Lecteur

        r = self.reglages()
        if r["lecteur"] not in r.get("lecteurs", {}):
            raise SystemExit(f"[lecture] lecteur « {r['lecteur']} » absent de lecture.lecteurs")
        choix = r["lecteurs"][r["lecteur"]]
        return Lecteur(choix["modele"], choix["fournisseur"])

    def dossier_cache(self) -> str:
        c = self.reglages().get("cache") or ""
        return self.s3(self.chemin(c) if c else f"{self.sortie}/cache")

    def images_par_sujet(self) -> dict:
        """sujet -> (Sujet, table cle/scan/decoupe) pour les scans du lot."""
        from ..decoupage import stockage
        from ..lecture.sujets import sujet
        from ..lecture.verite import cle_image

        dec = self.autre(Decoupe)
        p = dec.parametres()
        scans = set(dec.scans(p))
        index = pd.read_csv(io.BytesIO(stockage.lire_octets(p.index)))
        res = {}
        for nom in self.reglages()["sujets"]:
            s = sujet(nom)
            t = index[(index.bloc == s.bloc) & index.scan.isin(scans)].drop_duplicates("scan", keep="last").copy()
            t["cle"] = t.scan.map(cle_image)
            res[nom] = (s, t.drop_duplicates("cle", keep="last")[["cle", "scan", "decoupe"]])
        return res

    def executer(self):
        from ..decoupage import stockage
        from ..lecture import campagne as lc
        from ..lecture.consignes import consigne
        from ..lecture.modeles import cle_api

        r, lecteur = self.reglages(), self.lecteur()
        version, campagne = r.get("version", "V1"), f"LS{self.lot:02d}"
        print(f"[lecture] lecteur : {lecteur.nom}, consigne {version} | cache : {self.dossier_cache()}")
        if not self.essai:
            try:
                cle_api(lecteur.fournisseur)
            except Exception as e:  # noqa: BLE001
                raise SystemExit(f"[lecture] cle du service absente : {e}\n  -> read -s OPENAI_API_KEY && export OPENAI_API_KEY")
        morceaux, comptes, controles = [], {}, {}
        for nom, (s, t) in self.images_par_sujet().items():
            v = (r.get("versions") or {}).get(nom, version)          # une version par question (ex. naissance : V2)
            cache = lc.chemin_cache(self.dossier_cache(), campagne, nom, lecteur, v)
            images = {k: (lambda c=c: stockage.lire_octets(c)) for k, c in zip(t.cle, t.decoupe)}
            if self.essai:
                deja = lc.lire_cache(cache, s.noms_champs)
                n = int(deja.cle.isin(images).sum())
                print(f"[lecture] {nom} : {len(images)} decoupes, {n} deja lues dans le cache, {len(images) - n} a lire")
                comptes[nom] = {"decoupes": len(images), "deja_lues": n}
                continue
            pause = float(r.get("pause_s", 0) or 0)
            lire_origine = lc.lire

            def lire_avec_pause(*a, **k):
                time.sleep(pause)
                return lire_origine(*a, **k)

            lc.lire = lire_avec_pause
            try:
                lus, bilan = lc.lire_tout(lecteur, v, consigne(s, v), s.noms_champs, images, cache,
                                          lc.Compteurs(), paralleles=int(r.get("paralleles", 1)),
                                          duree_max_minutes=float(r.get("duree_max_minutes", 600)))
            finally:
                lc.lire = lire_origine
            json_ok = pd.to_numeric(lus.json_ok, errors="coerce").fillna(0).astype(bool)
            long = (lc.en_long(lus, s.noms_champs)
                    .merge(lus[["cle"]].assign(json_ok=json_ok.values), on="cle", how="left")
                    .merge(t[["cle", "scan"]], on="cle", how="left").assign(sujet=nom))
            morceaux.append(long[["cle", "scan", "sujet", "champ", "lu", "json_ok"]])
            part = float(json_ok.mean()) if len(lus) else 0.0
            comptes[nom] = {"decoupes": len(images), "lues": len(lus), "echecs": bilan.echecs, "arret": bilan.arret,
                            "secondes_par_appel": bilan.secondes_par_appel, "part_json_ok": round(part, 4)}
            controles[f"{nom} : toutes les decoupes lues"] = len(lus) == len(images)
            controles[f"{nom} : reponses au bon format (>= {r.get('part_json_min', 0.95):.0%})"] = part >= r.get("part_json_min", 0.95)
            print(f"[lecture] {nom} : {len(lus)}/{len(images)} lues, {bilan.echecs} echecs, json ok {part:.1%}")
        if not self.essai:
            sortie = pd.concat(morceaux, ignore_index=True)
            self.ecrire(self.fichier, sortie.to_csv(index=False).encode())
            print(f"[lecture] ecrit : {self.fichier}")
            comptes["fichier"] = self.fichier
        return comptes, controles

    def pieces_mlflow(self) -> dict:
        """Les reponses du modele (donnees reelles : restent dans le MLflow de LS3)."""
        return {"detail/lectures.csv": self.fs.cat(self.fichier)} if self.fs.exists(self.fichier) else {}

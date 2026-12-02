"""Etape 2a : decouper, dans chaque bulletin du lot, les blocs dont les sujets ont besoin.

Appelle le module decoupage tel quel (recalage sur le gabarit, reprise bloc par bloc, index CSV).
Les parametres sont construits pour le lot, sans campagne a ecrire a la main dans la configuration.
"""
from __future__ import annotations

from .etape import Etape
from .gabarit_bi import modele_bulletin
from .ingestion import Ingestion


class Decoupe(Etape):
    nom = "decoupe"

    def entrees(self) -> list[str]:
        return [self.manifeste_de(Ingestion)]

    def blocs(self) -> list[str]:
        from ..lecture.sujets import sujet

        return sorted({sujet(n).bloc for n in self.cfg["lecture"]["sujets"]})

    def reglages(self) -> dict:
        return {**self.cfg["decoupe"], "blocs": self.blocs()}

    def parametres(self):
        from ..decoupage import stockage
        from ..decoupage.campagne import (
            ParametresDecoupage,
            lire_configuration,
            racine_donnees,
        )

        c = lire_configuration()
        general = c.get("decoupage") or {}
        r = self.cfg["decoupe"]
        images = self.autre(Ingestion).dossier_images
        return ParametresDecoupage(
            campagne=f"LS{self.lot:02d}", formulaire=r["formulaire"], gabarit=modele_bulletin(self, r["gabarit"]),
            scans=self.s3(images), suffixe=r.get("suffixe", r["formulaire"]),
            gabarits=stockage.joindre(racine_donnees(c), general.get("gabarits", "").strip("/")),
            sortie=self.s3(self.chemin_sortie(r["sortie"])), format=general.get("format", "jpg"),
            blocs=tuple(self.blocs()))

    def scans(self, p) -> list[str]:
        from ..decoupage.campagne import scans_du_formulaire

        tous = sorted(scans_du_formulaire(p))
        return tous[: self.limite] if self.limite else tous

    def executer(self):
        from ..decoupage.campagne import decouper_campagne, lire_index, resume_index

        p, blocs = self.parametres(), self.blocs()
        scans = self.scans(p)
        if not scans:
            raise SystemExit(f"[decoupe] aucun scan {p.suffixe} dans {p.scans}")
        print(f"[decoupe] LS{self.lot:02d} : {len(scans)} scans {p.formulaire}, blocs {blocs}, gabarit {p.gabarit}")
        if self.essai:
            index = lire_index(p)
        else:
            index = decouper_campagne(p, scans=scans, paralleles=self.cfg["decoupe"].get("paralleles", 4))
        u = index[index.scan.isin(scans) & index.bloc.isin(blocs)].drop_duplicates(["scan", "bloc"], keep="last")
        faits = int(u.groupby("scan").bloc.nunique().eq(len(blocs)).sum()) if len(u) else 0
        part = float((u.methode == "recalage").mean()) if len(u) else 0.0
        comptes = {"scans": len(scans), "scans_decoupes": faits, "decoupes": len(u), "index": p.index,
                   "part_recalee": round(part, 4), **resume_index(u)}
        print(f"[decoupe] {faits}/{len(scans)} scans avec tous leurs blocs | {len(u)} decoupes | recales {part:.1%}")
        if self.essai:
            return comptes, {}
        controles = {"chaque scan a tous ses blocs": faits == len(scans),
                     f"au moins {self.cfg['decoupe'].get('part_recalee_min', 0.9):.0%} des decoupes recalees":
                         part >= self.cfg["decoupe"].get("part_recalee_min", 0.9)}
        return comptes, controles

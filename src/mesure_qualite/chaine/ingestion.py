"""Etape 1 : decompresser les zips recus d'un lot dans images/LSNN/, puis controler les comptes.

Lecture seule des fichiers recus : rien n'est supprime, deplace ni ecrase. Une image deja presente n'est pas reecrite.
"""
from __future__ import annotations

import re
import zipfile
from collections import Counter

from .etape import Etape
from .selection import lire_selection
from ..lecture.verite import cle_image


def suffixe(nom: str) -> str:
    m = re.search(r"_([A-Za-z]+)\.[A-Za-z]+$", nom)
    return m.group(1).upper() if m else "?"


class Ingestion(Etape):
    nom = "ingestion"
    limitable = False

    @property
    def dossier_images(self) -> str:
        return self.chemin_sortie(self.reglages()["dossier_images"])

    def entrees(self) -> list[str]:
        r = self.reglages()
        motif = r["motif_zips"].format(lot=self.lot)
        dossier = self.chemin(r.get("dossier_zips", ""))
        return sorted(f for f in self.fs.ls(dossier) if f.endswith(".zip") and motif in f.rsplit("/", 1)[-1])

    def executer(self):
        zips = self.entrees()
        if not zips:
            raise SystemExit(f"[ingestion] aucun zip du lot {self.lot} dans {self.chemin(self.reglages().get('dossier_zips', ''))}")
        cible = self.dossier_images
        if not cible.startswith(self.racine + "/"):
            raise SystemExit("[ingestion] refus : on n'ecrit que sous la racine de travail")
        tailles_avant = {z: self.fs.info(z)["size"] for z in zips}
        deja = {x.rsplit("/", 1)[-1] for x in self.fs.find(cible)} if self.fs.exists(cible) else set()
        print(f"[ingestion] LS{self.lot:02d} : {len(zips)} zips, {len(deja)} images deja dans {cible}")
        extraire = {x.upper() for x in (self.reglages().get("extraire") or [])}   # vide : tous les types
        sel = lire_selection(self)                                            # demo : seulement les BI tires
        choisis = set(sel["BI"]) if sel else None
        fl_choisies = set(sel.get("FL", [])) if sel else set()     # demo : les 7 pages des FL tirees aussi
        if choisis is not None:
            print(f"[ingestion] demo : seulement les {len(choisis)} BI et les {len(fl_choisies)} FL tires au sort")
        ecrites, sautees, types, ignorees = 0, 0, Counter(), 0
        for z_chemin in zips:
            n = 0
            with self.fs.open(z_chemin, "rb") as fz, zipfile.ZipFile(fz) as z:
                for info in z.infolist():
                    if info.is_dir():
                        continue
                    fichier = info.filename.rsplit("/", 1)[-1]
                    types[suffixe(fichier)] += 1
                    if extraire and suffixe(fichier) not in extraire and cle_image(info.filename) not in fl_choisies:
                        ignorees += 1
                        continue
                    if choisis is not None and fichier not in choisis and cle_image(info.filename) not in fl_choisies:
                        ignorees += 1
                        continue
                    if fichier in deja:
                        sautees += 1
                        continue
                    if not self.essai:
                        self.ecrire(f"{cible}/{fichier}", z.read(info))
                        deja.add(fichier)
                    n += 1
            ecrites += n
            print(f"[ingestion]   {z_chemin.rsplit('/', 1)[-1]} : {n} {'a ecrire' if self.essai else 'ecrites'}")
        logement = self.reglages()["types_logement"]
        comptes = {"zips": len(zips), "images_dans_les_zips": sum(types.values()), "ecrites": ecrites,
                   "deja_presentes": sautees, "non_extraites": ignorees, "extraire": sorted(extraire) or "tous",
                   "total_dans_le_dossier": len(deja),
                   "feuilles_de_logement": types.get(self.reglages().get("type_par_logement", "ADR"), 0), "bulletins_individuels": types.get("BI", 0),
                   "par_type": dict(sorted(types.items()))}
        controles = {
            "fichiers recus intacts": all(self.fs.exists(z) and self.fs.info(z)["size"] == t for z, t in tailles_avant.items()),
            f"{len(logement)} images par feuille de logement": len({types.get(t, 0) for t in logement}) == 1,
            "aucune image de type inconnu": types.get("?", 0) == 0,
        }
        print(f"[ingestion] images : {comptes['images_dans_les_zips']} | ecrites : {ecrites} | deja presentes : {sautees} "
              f"| BI : {comptes['bulletins_individuels']} | FL : {comptes['feuilles_de_logement']}")
        return comptes, controles

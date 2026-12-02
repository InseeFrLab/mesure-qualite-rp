"""Etape : le modele de page (gabarit) du BULLETIN INDIVIDUEL, fabrique a partir du PDF vierge.

1. Choisit le PDF vierge du bulletin : celui de l'annee de collecte, sinon le plus recent des annees precedentes
   (le repli est ecrit dans le journal et dans le manifeste).
2. Fabrique le modele a partir de ce PDF (module decoupage : des regles, aucun modele d'IA, resultat reproductible).
3. Si le modele n'existe pas encore dans les ressources, il est ecrit. S'il existe, il n'est JAMAIS ecrase :
   on verifie seulement qu'il est identique a celui qu'on vient de reconstruire.
4. Compare au modele de l'annee precedente : questions ajoutees, supprimees, renumerotees (changements.json).
5. Controles : toutes les questions trouvees ; chaque bloc lu par la chaine (configs/lecture.yaml) existe dans le
   modele et designe la meme question qu'avant. Si un controle ne passe pas, la lecture est a mettre a jour.

La decoupe utilise ce choix quand la configuration dit decoupe.gabarit: auto (sinon le nom ecrit dans la configuration).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import yaml

from .etape import Etape


def formulaire_et_annee(nom: str) -> tuple[str, int | None]:
    """Le formulaire (BI, FL...) et l'annee lus dans le nom d'un PDF vierge."""
    f = re.search(r"(?<![A-Za-z])(BI|FL[A-Z]*)(?![A-Za-z])", nom)
    a = re.search(r"(?<!\d)(20\d\d)(?!\d)", nom)
    return (f.group(1) if f else ""), (int(a.group(1)) if a else None)


def blocs_lus(formulaire: str, fichier: Path | None = None) -> dict[str, str]:
    """sujet de lecture -> bloc du modele, pour ce formulaire (configs/lecture.yaml)."""
    fichier = fichier or Path(__file__).resolve().parents[3] / "configs" / "lecture.yaml"
    res: dict[str, str] = {}

    def voir(x, nom: str = "") -> None:
        if isinstance(x, dict):
            if "bloc" in x and "champs" in x:
                if str(x.get("formulaire", formulaire)).upper() == formulaire.upper():
                    res[nom] = str(x["bloc"])
            else:
                for k, v in x.items():
                    voir(v, str(k))

    voir(yaml.safe_load(fichier.read_text(encoding="utf-8")))
    return res


def par_id(elements: list[dict]) -> dict:
    return {e["id"]: e for e in elements}


def juger(neuf: dict, precedent: dict | None, lus: dict[str, str], cle_question) -> tuple[dict, dict]:
    """Ce qui manque a la lecture devant ce modele : (details, controles)."""
    blocs = par_id(neuf["blocs"])
    absents = sorted({b for b in lus.values() if b not in blocs})
    changes = []
    if precedent:
        avant = par_id(precedent["blocs"])
        for b in sorted(set(lus.values())):
            if b in blocs and b in avant and blocs[b].get("sorte") == "question" and cle_question(avant[b]) != cle_question(blocs[b]):
                changes.append(b)
    manquantes = list(neuf["controle"].get("questions_manquantes") or [])
    controles = {"toutes les questions numerotees du formulaire sont trouvees": not manquantes,
                 "chaque bloc lu par la chaine existe dans le modele": not absents}
    if precedent:
        controles["chaque bloc lu designe la meme question que dans le modele precedent"] = not changes
    return {"questions_manquantes": manquantes, "blocs_absents": absents, "blocs_changes_de_question": changes,
            "sujets_touches": sorted(s for s, b in lus.items() if b in absents or b in changes)}, controles


class GabaritBI(Etape):
    nom = "gabarit_bi"
    limitable = False
    bloquante = True

    def reglages(self) -> dict:
        return {"formulaire": "BI", "questionnaires": "ressources/questionnaires", "gabarits": "ressources/gabarits",
                "dpi": 200, "ordre": "auto", **(self.cfg.get("gabarit_bi") or {})}

    def choix(self) -> dict:
        """Le PDF vierge retenu : annee de collecte, sinon l'annee precedente la plus recente."""
        if getattr(self, "_choix", None) is None:
            r, annee = self.reglages(), int(self.cfg.get("annee_collecte"))
            dossier = self.chemin(r["questionnaires"])
            candidats = []
            for c in (self.fs.ls(dossier, detail=False) if self.fs.exists(dossier) else []):
                nom = c.rstrip("/").rsplit("/", 1)[-1]
                f, a = formulaire_et_annee(nom)
                if nom.lower().endswith(".pdf") and f == r["formulaire"] and a and a <= annee:
                    candidats.append((a, nom, c))
            if not candidats:
                raise SystemExit(f"[gabarit_bi] aucun PDF vierge {r['formulaire']} pour {annee} ou avant dans {dossier}\n"
                                 f"  -> y deposer le PDF de l'imprime (avec les noms de variables), l'annee dans le nom du fichier")
            a, nom, c = max(candidats)
            self._choix = {"pdf": c, "pdf_nom": nom, "millesime": a, "annee_collecte": annee, "repli": a != annee,
                           "nom": f"{r['formulaire']}_{a}"}
        return self._choix

    def entrees(self) -> list[str]:
        return [self.choix()["pdf"]]

    def executer(self):
        from ..decoupage import stockage
        from ..decoupage.construction import construire
        from ..decoupage.gabarit import (
            ajouter_themes_par_regles,
            cle_question,
            comparer_versions,
            enregistrer,
            image_controle_jpeg,
        )

        r, ch = self.reglages(), self.choix()
        if ch["repli"]:
            print(f"[gabarit_bi] pas de PDF vierge pour {ch['annee_collecte']} : celui de {ch['millesime']} est utilise")
        form, an = r["formulaire"], ch["millesime"]
        try:                                              # le meme formulaire et la meme annee que la commande "construire"
            from ..decoupage.__main__ import formulaire_et_millesime
            f2, a2 = formulaire_et_millesime(ch["pdf_nom"])
            form, an = f2 or form, a2 or an
        except Exception as e:  # noqa: BLE001
            print(f"[gabarit_bi] formulaire et annee lus par la chaine ({type(e).__name__} dans la commande construire)")
        empreinte = hashlib.md5(self.fs.cat(ch["pdf"])).hexdigest()[:8]
        brut, refs = construire("s3://" + ch["pdf"], form, an, dpi=int(r["dpi"]), ordre=r["ordre"], source_nom=ch["pdf_nom"])
        ajouter_themes_par_regles(brut)
        neuf = json.loads(json.dumps(brut, ensure_ascii=False))            # tel qu'il sera relu depuis le fichier
        nom = f"{neuf['formulaire']}_{neuf['millesime']}"
        dossier = self.chemin(r["gabarits"])
        ctl = neuf["controle"]
        print(f"[gabarit_bi] LS{self.lot:02d} : PDF {ch['pdf_nom']} (empreinte {empreinte}) -> modele {nom} : "
              f"{len(ctl['questions_trouvees'])} questions, {ctl['n_blocs']} blocs, {ctl['n_champs']} champs")

        # le modele deja en service pour ce formulaire et cette annee : jamais ecrase, seulement verifie
        en_service, identique = f"{dossier}/{nom}.json", None
        existe = self.fs.exists(en_service)
        if existe:
            service = json.loads(self.fs.cat(en_service))
            identique = all(par_id(service[k]) == par_id(neuf[k]) for k in ("blocs", "champs"))
            print(f"[gabarit_bi] modele en service {nom}.json : {'identique au modele reconstruit' if identique else 'DIFFERENT du modele reconstruit'}")

        # le modele de l'annee precedente la plus recente, pour dire ce qui a change
        precedent, nom_precedent = None, None
        motif = re.compile(rf"^{re.escape(str(neuf['formulaire']))}_(20\d\d)\.json$")
        anciens = sorted((int(m.group(1)), c) for c in (self.fs.ls(dossier, detail=False) if self.fs.exists(dossier) else [])
                         if (m := motif.match(c.rsplit("/", 1)[-1])) and int(m.group(1)) < int(ch["millesime"]))
        if anciens:
            nom_precedent = anciens[-1][1].rsplit("/", 1)[-1][:-5]
            precedent = json.loads(self.fs.cat(anciens[-1][1]))
        changements = comparer_versions(precedent, neuf) if precedent else []
        if precedent:
            print(f"[gabarit_bi] par rapport a {nom_precedent} : {len(changements)} changement(s)")
            for c in changements:
                print(f"[gabarit_bi]   {c['changement']} : question {c['question']} | {c['intitule']}")
        else:
            print("[gabarit_bi] pas de modele d'une annee precedente : rien a comparer")

        lus = blocs_lus(str(neuf["formulaire"]))
        details, controles = juger(neuf, precedent, lus, cle_question)
        if existe:
            controles["le modele en service est identique a celui reconstruit a partir du PDF"] = bool(identique)
        if details["sujets_touches"]:
            print(f"[gabarit_bi] sujets de lecture a mettre a jour dans configs/lecture.yaml : {details['sujets_touches']}")

        ecrit = False
        if not existe and not self.essai and not details["questions_manquantes"]:
            enregistrer(brut, refs, "s3://" + dossier)
            stockage.ecrire_octets(stockage.joindre("s3://" + dossier, f"{nom}_controle.jpg"), image_controle_jpeg(brut, refs))
            ecrit = True
            print(f"[gabarit_bi] nouveau modele ecrit : {dossier}/{nom}.json (+ images de reference et image de controle)")
        if not self.essai:
            self.ecrire(f"{self.sortie}/changements.json", json.dumps(changements, ensure_ascii=False, indent=1).encode())
        comptes = {"annee_collecte": ch["annee_collecte"], "millesime_utilise": ch["millesime"],
                   "repli_sur_annee_precedente": ch["repli"], "pdf": ch["pdf_nom"], "pdf_empreinte": empreinte,
                   "modele": nom, "modele_existait": existe, "modele_ecrit": ecrit, "modele_precedent": nom_precedent,
                   "questions": len(ctl["questions_trouvees"]), "blocs": ctl["n_blocs"], "champs": ctl["n_champs"],
                   "champs_par_type": ctl.get("champs_par_type"), "changements": changements,
                   "sujets_de_lecture": len(lus), **details}
        return comptes, controles


def modele_bulletin(etape, nom: str | None) -> str:
    """Le modele que la decoupe doit utiliser : le nom ecrit dans la configuration, ou le choix automatique si "auto"."""
    if nom and str(nom).lower() != "auto":
        return nom
    return GabaritBI(etape.lot, fs=etape.fs, cfg=etape.cfg).choix()["nom"]

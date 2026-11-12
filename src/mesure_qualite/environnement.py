"""Ce qui change d'une plateforme a l'autre (SSP Cloud, LS3...), en un seul fichier.

La variable d'environnement MQRP_ENVIRONNEMENT choisit ce fichier :
  - absente ou "sspcloud"  : configs/environnements/sspcloud.yaml (rien ne change) ;
  - un nom, ex. "ls3"      : configs/environnements/ls3.yaml ;
  - un chemin vers un .yaml : ce fichier (configuration reelle d'une plateforme, gardee hors du depot).

Le fichier ne contient QUE ce qui differe des configurations communes (campagnes.yaml, lecture.yaml) :
  stockage  : bucket, et un prefixe ajoute devant les chemins de decoupage et de campagne ;
  decoupage : pdf_vierges, gabarits, decoupes (chemins courts, le prefixe est ajoute) ;
  campagnes : les campagnes propres a la plateforme (racine et scans prefixes) ;
  lecture   : ce qui remplace des valeurs de lecture.yaml (ex. l'adresse du service de modeles) ;
  autorise  : interrupteurs, ex. eden (images vers l'exterieur), mlflow_partage.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml

VARIABLE = "MQRP_ENVIRONNEMENT"
DEFAUT = "sspcloud"
CHEMINS_DECOUPAGE = ("pdf_vierges", "gabarits", "decoupes")


def racine_depot() -> Path:
    """Racine du depot (src/mesure_qualite/environnement.py -> 2 niveaux plus haut)."""
    return Path(__file__).resolve().parents[2]


def _valeur_variable() -> str:
    return os.environ.get(VARIABLE, "").strip() or DEFAUT


def fichier() -> Path | None:
    """Le fichier de l'environnement courant, ou None (SSP Cloud sans fichier : rien ne change)."""
    v = _valeur_variable()
    if v.endswith((".yaml", ".yml")):
        p = Path(os.path.expanduser(v))
        if not p.exists():
            raise FileNotFoundError(f"{VARIABLE}={v} : fichier introuvable")
        return p
    p = racine_depot() / "configs" / "environnements" / f"{v}.yaml"
    if p.exists():
        return p
    if v == DEFAUT:
        return None
    raise FileNotFoundError(f"{VARIABLE}={v} : {p} introuvable")


def nom() -> str:
    """Le nom court de l'environnement (sspcloud, ls3...)."""
    v = _valeur_variable()
    return Path(v).stem if v.endswith((".yaml", ".yml")) else v


def charger() -> dict:
    f = fichier()
    return (yaml.safe_load(f.read_text(encoding="utf-8")) or {}) if f else {}


def fusionner(base: dict, dessus: dict | None) -> dict:
    """base, ou chaque valeur de dessus remplace la sienne (les dictionnaires sont fusionnes)."""
    res = copy.deepcopy(base or {})
    for k, v in (dessus or {}).items():
        if isinstance(v, dict) and isinstance(res.get(k), dict):
            res[k] = fusionner(res[k], v)
        else:
            res[k] = copy.deepcopy(v)
    return res


def _prefixer(prefixe: str, chemin: str) -> str:
    chemin = str(chemin).strip("/")
    prefixe = str(prefixe or "").strip("/")
    return f"{prefixe}/{chemin}" if prefixe and chemin else chemin


def appliquer_campagnes(cfg: dict, env: dict | None = None) -> dict:
    """La configuration des campagnes, completee par l'environnement courant."""
    env = charger() if env is None else env
    if not env:
        return cfg
    stockage = env.get("stockage") or {}
    prefixe = stockage.get("prefixe", "")
    dessus: dict = {}
    if "bucket" in stockage:
        dessus["bucket"] = stockage["bucket"]
    if env.get("decoupage"):
        dessus["decoupage"] = {
            k: _prefixer(prefixe, v) if k in CHEMINS_DECOUPAGE else v
            for k, v in env["decoupage"].items()
        }
    campagnes = {}
    for nom_campagne, camp in (env.get("campagnes") or {}).items():
        camp = copy.deepcopy(camp)
        if "racine" in camp:
            camp["racine"] = _prefixer(prefixe, camp["racine"])
        for form in (camp.get("decoupage") or {}).values():
            if isinstance(form, dict) and "scans" in form:
                form["scans"] = _prefixer(prefixe, form["scans"])
        campagnes[nom_campagne] = camp
    if campagnes:
        dessus["campagnes"] = campagnes
    return fusionner(cfg, dessus)


def appliquer_lecture(cfg: dict, env: dict | None = None) -> dict:
    """La configuration de lecture, completee par l'environnement courant."""
    env = charger() if env is None else env
    return fusionner(cfg, env.get("lecture")) if env else cfg


def autorise(interrupteur: str, defaut: bool = True) -> bool:
    """Un interrupteur de l'environnement (ex. "eden", "mlflow_partage") ; vrai par defaut."""
    return bool((charger().get("autorise") or {}).get(interrupteur, defaut))

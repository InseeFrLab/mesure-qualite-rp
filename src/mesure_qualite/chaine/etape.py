"""Ce qui est commun a toutes les etapes : configuration, stockage, manifeste, "deja faite ?"."""
from __future__ import annotations

import json
import os
import subprocess
import time
import traceback
from datetime import datetime
from pathlib import Path

import yaml

from .. import environnement
from . import suivi_mlflow


def racine_depot() -> Path:
    return Path(__file__).resolve().parents[3]


def configuration() -> dict:
    """configs/chaine.yaml, complete par la section "chaine" du fichier d'environnement ; ajoute la racine complete."""
    from ..decoupage.campagne import lire_configuration as config_campagnes

    base = yaml.safe_load((racine_depot() / "configs" / "chaine.yaml").read_text(encoding="utf-8"))
    env = environnement.charger()
    cfg = environnement.fusionner(base, env.get("chaine"))
    bucket = config_campagnes()["bucket"]
    prefixe = (env.get("stockage") or {}).get("prefixe", "")
    cfg["racine_complete"] = "/".join(p.strip("/") for p in [bucket, prefixe, cfg.get("racine", "")] if p and p.strip("/"))
    return cfg


def connexion():
    import s3fs

    point = os.environ.get("AWS_S3_ENDPOINT", "")
    if point and not point.startswith("http"):
        point = "https://" + point
    return s3fs.S3FileSystem(client_kwargs={"endpoint_url": point} if point else {})


def version_code() -> str:
    try:
        r = subprocess.run(["git", "-C", str(racine_depot()), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True, check=True)
        sale = subprocess.run(["git", "-C", str(racine_depot()), "status", "--porcelain", "--untracked-files=no"],
                              capture_output=True, text=True).stdout.strip()
        return r.stdout.strip() + ("+modifie" if sale else "")
    except (OSError, subprocess.CalledProcessError):
        return "inconnue"


def en_json(x):
    """La forme qu'aura x une fois relu depuis le manifeste (tuples -> listes...)."""
    return json.loads(json.dumps(x, ensure_ascii=False, default=str))


class Etape:
    """Une etape de la chaine. Les sous-classes definissent nom, entrees() et executer().

    espace : dossier ou vont toutes les sorties (ex. "simulation") ; les entrees recues restent les originaux.
    limite : ne traiter que les N premiers bulletins (essai court) ; garde dans le manifeste.
    """

    nom = "etape"
    limitable = True     # False : l'etape traite toujours tout le lot (ingestion, divergences)
    bloquante = True     # False : un statut a_verifier n'arrete pas la chaine (etapes d'evaluation)

    def __init__(self, lot: int, fs=None, cfg: dict | None = None, essai: bool = False, refaire: bool = False,
                 espace: str | None = None, limite: int | None = None):
        self.lot, self.essai, self.refaire = lot, essai, refaire
        self.limite = limite if self.limitable else None
        self.cfg = cfg if cfg is not None else configuration()
        self.fs = fs if fs is not None else connexion()
        self.racine = self.cfg["racine_complete"]
        self.espace = str(self.cfg.get("espace", "") if espace is None else espace).strip("/")

    def autre(self, classe):
        """Une autre etape du meme lot, avec les memes reglages (pour lire ses sorties)."""
        return classe(self.lot, fs=self.fs, cfg=self.cfg, espace=self.espace, limite=self.limite)

    # ---- chemins ----
    def chemin(self, relatif: str) -> str:
        """Un chemin d'ENTREE (fichiers recus) : jamais dans l'espace."""
        relatif = relatif.format(lot=self.lot).strip("/")
        return f"{self.racine}/{relatif}" if relatif else self.racine

    def chemin_sortie(self, relatif: str) -> str:
        """Un chemin de SORTIE : dans l'espace s'il y en a un."""
        relatif = relatif.format(lot=self.lot).strip("/")
        return self.chemin(f"{self.espace}/{relatif}" if self.espace else relatif)

    @staticmethod
    def s3(chemin: str) -> str:
        return "s3://" + chemin.strip("/")

    @property
    def sortie(self) -> str:
        return self.chemin_sortie(f"{self.cfg['resultats']}/{self.nom}")

    @property
    def manifeste_chemin(self) -> str:
        return f"{self.sortie}/manifeste.json"

    def manifeste_de(self, classe) -> str:
        return self.autre(classe).manifeste_chemin

    # ---- signature des entrees : taille et empreinte du stockage ----
    def signature(self, chemins: list[str]) -> dict:
        sig = {}
        for c in sorted(chemins):
            if not self.fs.exists(c):
                raise SystemExit(f"[{self.nom}] entree absente : {c}\n  -> lancer d'abord l'etape qui la produit")
            i = self.fs.info(c)
            sig[c] = {"taille": i.get("size"), "empreinte": str(i.get("ETag") or i.get("LastModified") or "")}
        return sig

    def entrees(self) -> list[str]:
        raise NotImplementedError

    def reglages(self) -> dict:
        return self.cfg.get(self.nom, {})

    def executer(self) -> tuple[dict, dict]:
        """Fait le travail ; renvoie (comptes, controles). Les controles sont des booleens."""
        raise NotImplementedError

    def ecrire(self, chemin: str, octets: bytes) -> None:
        if not chemin.startswith(self.racine + "/"):
            raise SystemExit(f"[{self.nom}] refus : on n'ecrit que sous la racine de travail ({chemin})")
        self.fs.pipe(chemin, octets)

    # ---- manifeste ----
    def manifeste(self) -> dict | None:
        if not self.fs.exists(self.manifeste_chemin):
            return None
        return json.loads(self.fs.cat(self.manifeste_chemin))

    def deja_faite(self, sig: dict) -> bool:
        m = self.manifeste()
        return (bool(m) and m.get("statut") == "ok" and m.get("entrees") == sig
                and m.get("reglages") == en_json(self.reglages()) and m.get("limite") == self.limite)

    def lancer(self) -> dict:
        sig = self.signature(self.entrees())
        if not self.refaire and not self.essai and self.deja_faite(sig):
            print(f"[{self.nom}] LS{self.lot:02d} deja faite, entrees inchangees : rien a refaire")
            m = self.manifeste()
            suivi_mlflow.apres_etape(self, m)          # renvoye a MLflow seulement s'il n'y est pas encore
            return m
        t0 = time.time()
        try:
            comptes, controles = self.executer()
        except (Exception, SystemExit):
            suivi_mlflow.echec(self, traceback.format_exc())
            raise
        m = {"etape": self.nom, "lot": self.lot, "date": datetime.now().isoformat(timespec="seconds"),
             "duree_s": round(time.time() - t0, 1), "essai": self.essai, "espace": self.espace, "limite": self.limite,
             "version_code": version_code(), "statut": "ok" if all(controles.values()) else "a_verifier",
             "entrees": sig, "reglages": en_json(self.reglages()), "comptes": en_json(comptes), "controles": controles}
        for k, v in controles.items():
            print(f"[{self.nom}]   {'OK ' if v else 'NON'} {k}")
        if not self.essai:
            self.ecrire(self.manifeste_chemin, json.dumps(m, ensure_ascii=False, indent=1).encode())
            print(f"[{self.nom}] manifeste : {self.manifeste_chemin} (statut {m['statut']})")
            suivi_mlflow.apres_etape(self, m)
        return m

    def pieces_mlflow(self) -> dict:
        """Fichiers a joindre au run MLflow de l'etape : {chemin dans le run: texte ou octets}."""
        return {}

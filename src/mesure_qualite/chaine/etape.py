"""Ce qui est commun a toutes les etapes : configuration, stockage, manifeste, "deja faite ?"."""
from __future__ import annotations

import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

import yaml

from .. import environnement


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


class Etape:
    """Une etape de la chaine. Les sous-classes definissent nom, entrees() et executer()."""

    nom = "etape"

    def __init__(self, lot: int, fs=None, cfg: dict | None = None, essai: bool = False, refaire: bool = False):
        self.lot, self.essai, self.refaire = lot, essai, refaire
        self.cfg = cfg if cfg is not None else configuration()
        self.fs = fs if fs is not None else connexion()
        self.racine = self.cfg["racine_complete"]

    # ---- chemins ----
    def chemin(self, relatif: str) -> str:
        relatif = relatif.format(lot=self.lot).strip("/")
        return f"{self.racine}/{relatif}" if relatif else self.racine

    @property
    def sortie(self) -> str:
        return self.chemin(f"{self.cfg['resultats']}/{self.nom}")

    @property
    def manifeste_chemin(self) -> str:
        return f"{self.sortie}/manifeste.json"

    # ---- signature des entrees : taille et empreinte du stockage ----
    def signature(self, chemins: list[str]) -> dict:
        sig = {}
        for c in sorted(chemins):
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

    # ---- manifeste ----
    def manifeste(self) -> dict | None:
        if not self.fs.exists(self.manifeste_chemin):
            return None
        return json.loads(self.fs.cat(self.manifeste_chemin))

    def deja_faite(self, sig: dict) -> bool:
        m = self.manifeste()
        return bool(m) and m.get("statut") == "ok" and m.get("entrees") == sig

    def lancer(self) -> dict:
        sig = self.signature(self.entrees())
        if not self.refaire and not self.essai and self.deja_faite(sig):
            print(f"[{self.nom}] LS{self.lot:02d} deja faite, entrees inchangees : rien a refaire")
            return self.manifeste()
        t0 = time.time()
        comptes, controles = self.executer()
        m = {"etape": self.nom, "lot": self.lot, "date": datetime.now().isoformat(timespec="seconds"),
             "duree_s": round(time.time() - t0, 1), "essai": self.essai, "version_code": version_code(),
             "statut": "ok" if all(controles.values()) else "a_verifier",
             "entrees": sig, "reglages": self.reglages(), "comptes": comptes, "controles": controles}
        for k, v in controles.items():
            print(f"[{self.nom}]   {'OK ' if v else 'NON'} {k}")
        if not self.essai:
            self.fs.pipe(self.manifeste_chemin, json.dumps(m, ensure_ascii=False, indent=1).encode())
            print(f"[{self.nom}] manifeste : {self.manifeste_chemin} (statut {m['statut']})")
        return m

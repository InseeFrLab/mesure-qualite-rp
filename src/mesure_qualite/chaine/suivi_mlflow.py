"""Tout enregistrer dans MLflow, comme dans les notebooks (evaluation/double_mlflow.py, experience fiqual-banc-essai).

Un run par (lot, etape) : etiquettes (etude, statut, campagne, plateforme, git), reglages en parametres, comptes en
metriques, le manifeste, et les pieces de l'etape (pour le controle : synthese.html, tableaux, detail/erreurs.html).
Un run par bilan. Un run "echec" avec la trace quand une etape plante.

On ne rejoue pas tout : chaque run porte une cle (lot, etape, date du manifeste). Si la cle est deja dans MLflow,
rien n'est renvoye ; si MLflow etait en panne, le run est envoye a la prochaine relance (meme quand l'etape est
deja faite). MLflow ne bloque JAMAIS la chaine : une erreur MLflow est affichee, la chaine continue.
Les runs du MLflow de LS3 peuvent contenir des donnees reelles (detail/erreurs.html) : ils restent sur LS3.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

ETAPES_SANS_RUN = {"ingestion", "divergences"}   # rien a mesurer ; leur manifeste suffit (on peut les ajouter)


def reglages_suivi(cfg: dict) -> dict:
    return {"actif": True, "experience": "fiqual-banc-essai", "etude": "chaine-production",
            "partage": False, **(cfg.get("suivi") or {})}


def nom_mlflow(*morceaux) -> str:
    return re.sub(r"[^a-z0-9_.-]+", "_", "_".join(str(x) for x in morceaux).lower()).strip("_")[:240]


def a_plat(d, prefixe="") -> dict:
    """{"a": {"b": 1}} -> {"a.b": 1}"""
    res = {}
    for k, v in (d or {}).items():
        cle = f"{prefixe}.{k}" if prefixe else str(k)
        if isinstance(v, dict):
            res.update(a_plat(v, cle))
        else:
            res[cle] = v
    return res


def parametres(reglages: dict) -> dict:
    res = {}
    for k, v in a_plat(reglages).items():
        texte = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, default=str)
        res[nom_mlflow(k)] = texte[:500]
    return res


def metriques(comptes: dict) -> dict:
    res = {}
    for k, v in a_plat(comptes).items():
        if isinstance(v, bool):
            v = int(v)
        if isinstance(v, (int, float)) and v == v:          # pas de NaN
            res[nom_mlflow(k)] = float(v)
    return res


def _git(*args) -> str:
    from .etape import racine_depot

    try:
        return subprocess.run(["git", "-C", str(racine_depot()), *args], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def envoyer(cfg: dict, cle: str, nom_run: str, etiquettes: dict, params: dict, mesures: dict,
            pieces: dict | None = None, manifeste: dict | None = None) -> None:
    """Un run MLflow, sauf si un run de meme cle existe deja. N'echoue jamais."""
    r = reglages_suivi(cfg)
    if not r["actif"]:
        return
    try:
        import mlflow

        from ..evaluation import double_mlflow as dm
    except Exception as e:  # noqa: BLE001
        print(f"[mlflow] non enregistre ({type(e).__name__} : {e})")
        return

    def fonction():
        deja = mlflow.search_runs(filter_string=f"tags.chaine_cle = '{cle}'", max_results=1)
        if len(deja):
            print(f"[mlflow] {nom_run} : deja enregistre, rien a renvoyer")
            return "deja"
        with mlflow.start_run(run_name=nom_run) as run:
            mlflow.set_tags({"etude": r["etude"], "statut": "exploratoire", "plateforme": "LS3",
                             "donnees": "reelles, restent sur LS3", "git_commit": _git("rev-parse", "--short", "HEAD") or "inconnu",
                             "git_branche": _git("branch", "--show-current"), "chaine_cle": cle,
                             **{k: str(v)[:500] for k, v in etiquettes.items()}})
            if params:
                mlflow.log_params(params)
            if mesures:
                mlflow.log_metrics(mesures)
            if manifeste is not None:
                mlflow.log_dict(manifeste, "manifeste.json")
            with tempfile.TemporaryDirectory() as d:
                for chemin, contenu in (pieces or {}).items():
                    f = Path(d) / chemin
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.write_bytes(contenu if isinstance(contenu, bytes) else str(contenu).encode("utf-8"))
                if pieces:
                    mlflow.log_artifacts(d)
            return run.info.run_id

    try:
        if hasattr(dm, "partout"):
            dm.partout(fonction, experience=r["experience"], perso=True, partage=bool(r["partage"]))
        else:
            mlflow.set_experiment(r["experience"])
            fonction()
    except Exception as e:  # noqa: BLE001
        print(f"[mlflow] non enregistre ({type(e).__name__} : {str(e)[:200]})")


def apres_etape(etape, m: dict) -> None:
    """Appele par Etape.lancer, que l'etape vienne d'etre faite ou qu'elle soit deja faite."""
    if etape.essai or etape.nom in ETAPES_SANS_RUN or not m:
        return
    try:
        pieces = etape.pieces_mlflow() if m.get("date") else {}
    except Exception as e:  # noqa: BLE001
        print(f"[mlflow] pieces de {etape.nom} non lues : {e}")
        pieces = {}
    controles = m.get("controles") or {}
    mesures = metriques(m.get("comptes"))
    mesures["duree_s"] = float(m.get("duree_s") or 0)
    mesures["controles_ok_pct"] = round(100 * sum(map(bool, controles.values())) / len(controles), 1) if controles else 100.0
    lot = f"LS{etape.lot:02d}"
    envoyer(etape.cfg, f"{etape.espace}|{lot}|{etape.nom}|{m.get('date')}", f"{lot}-{etape.nom}",
            {"campagne": lot, "chaine_etape": etape.nom, "chaine_statut": m.get("statut"), "espace": etape.espace or "-",
             "limite": m.get("limite"), "version_code": m.get("version_code"),
             "lecteur": etape.cfg.get("lecture", {}).get("lecteur", "")},
            parametres(m.get("reglages") or {}), mesures, pieces, m)


def echec(etape, trace: str) -> None:
    """Une etape a plante : un run avec la trace, pour retrouver ce qui s'est passe."""
    if etape.essai:
        return
    from datetime import datetime

    lot = f"LS{etape.lot:02d}"
    quand = datetime.now().isoformat(timespec="seconds")
    envoyer(etape.cfg, f"{etape.espace}|{lot}|{etape.nom}|echec|{quand}", f"{lot}-{etape.nom}-ECHEC",
            {"campagne": lot, "chaine_etape": etape.nom, "chaine_statut": "echec", "espace": etape.espace or "-"},
            parametres(etape.reglages()), {}, {"trace.txt": trace})


def apres_bilan(cfg: dict, t, lots: list[int], csv: bytes, page: str) -> None:
    if t is None or not len(t):
        return
    tot = t[t.lot == "TOTAL"]
    mesures = {}
    for x in tot.itertuples():
        b = nom_mlflow("total", x.champ)
        mesures.update({f"{b}.taux_pct": x.taux_pct, f"{b}.ic_bas": x.ic_bas, f"{b}.ic_haut": x.ic_haut, f"{b}.n": x.n})
    mesures = {k: float(v) for k, v in mesures.items() if v == v}
    faits = sorted(set(t.lot) - {"TOTAL"})
    mesures["lots_mesures"] = float(len(faits))
    empreinte = hashlib.md5(csv).hexdigest()[:12]
    envoyer(cfg, f"bilan|{min(lots)}-{max(lots)}|{empreinte}", f"bilan-LS{min(lots):02d}-LS{max(lots):02d}",
            {"campagne": "bilan", "chaine_etape": "bilan", "lots_mesures": " ".join(faits),
             "lecteur": cfg.get("lecture", {}).get("lecteur", "")},
            {"lots": f"{min(lots)}-{max(lots)}"}, mesures, {"synthese.html": page, "tableaux/bilan.csv": csv})

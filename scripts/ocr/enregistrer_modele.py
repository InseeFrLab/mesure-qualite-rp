"""Enregistrer un modele OCR maison dans le REGISTRE de modeles MLflow (onglet Models), comme un modele livrable.

Prend le meilleur point d'un entrainement (bucket : resultats/ocr_maison/<nom>/meilleur.pt, choisi sur la validation
LS11) et cree une VERSION du modele enregistre (par defaut "ocr-crnn-pmq") avec :
  - le modele au format MLflow pyfunc, utilisable sans le depot :
      m = mlflow.pyfunc.load_model("models:/ocr-crnn-pmq@candidat")
      m.predict(pd.DataFrame({"image": [octets_png, ...]}))  -> textes lus (majuscules sans accents)
    (poids + alphabet + pretraitement + le code necessaire : entrainer_crnn.py, reference.py) ;
  - la fiche du modele (fiche.md) : donnees, architecture, mesures par champ, limites, confidentialite, tracabilite ;
  - le lien vers l'entrainement : reglages, epoque retenue, commit git, empreinte sha256 des poids, chemin du bucket ;
  - un alias : "candidat" par defaut ; "champion" seulement sur decision humaine (--alias champion).
Le TEST (LS12) n'est jamais calcule ici : il est mesure une seule fois, a la fin de l'entrainement (choisir un modele
en regardant le test fausserait la mesure finale). S'il existe deja (mesure.csv), il est joint a la version.
Idempotent : des poids deja enregistres (meme sha256) ne creent pas de nouvelle version (l'alias est seulement remis).
Verification : la version enregistree est RECHARGEE depuis MLflow et relit des lignes de validation (comptes seulement).
DONNEES REELLES : le modele a appris sur des bulletins reels ; il reste sur le MLflow et le bucket de LS3.

Usage (Jupyter, depuis ~/work/depot-gitlab, PYTHONPATH=src, acces S3 et MLflow dans l'environnement) :
  python scripts/ocr/enregistrer_modele.py --nom zero-h64-p100
  options : --registre ocr-crnn-pmq | --alias candidat | --verifier 200 (lignes relues ; 0 = pas de verification)
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import mlflow
import pandas as pd
import torch

ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI))
import entrainer_crnn as ec  # noqa: E402
from reference import mesurer, normaliser  # noqa: E402


class LecteurCrnn(mlflow.pyfunc.PythonModel):
    """Le modele tel qu'on l'utilise : des images de lignes (octets PNG) -> le texte lu."""

    def load_context(self, context):
        import entrainer_crnn as ec_

        conf = json.loads(Path(context.artifacts["config"]).read_text(encoding="utf-8"))
        self.alphabet, self.hauteur = list(conf["alphabet"]), int(conf["hauteur"])
        self.modele = ec_.Crnn(len(self.alphabet) + 1, self.hauteur)
        etat = torch.load(context.artifacts["poids"], map_location="cpu", weights_only=False)["modele"]
        self.modele.load_state_dict(etat)
        self.modele.eval()

    def predict(self, context, model_input, params=None):
        import entrainer_crnn as ec_

        imgs = [ec_.image(bytes(o), self.hauteur) for o in model_input["image"]]
        lus = [""] * len(imgs)
        with torch.no_grad():
            for paquet in ec_.lots(len(imgs), [x.shape[1] for x in imgs], 64, False):
                x, lw = ec_.tenseur([imgs[i] for i in paquet], False)
                s, l2 = self.modele(x, lw)
                for i, t in zip(paquet, ec_.decoder(s, l2, self.alphabet)):
                    lus[i] = t
        return pd.Series(lus, name="texte")


def tableau_md(m: pd.DataFrame) -> str:
    if m is None or not len(m):
        return "_non mesure_\n"
    lignes = ["| champ | lignes | justes (%) | IC 95 % | CER (%) |", "| --- | ---: | ---: | --- | ---: |"]
    for x in m.itertuples():
        lignes.append(f"| {x.champ} | {x.n} | {x.taux_pct} | [{x.ic_bas} ; {x.ic_haut}] | {x.cer_pct} |")
    return "\n".join(lignes) + "\n"


def main(argv=None):
    from mesure_qualite.chaine import suivi_mlflow
    from mesure_qualite.chaine.etape import configuration, connexion

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nom", required=True, help="nom de l'entrainement (ex. zero-h64-p100)")
    p.add_argument("--registre", default="ocr-crnn-pmq")
    p.add_argument("--alias", default="candidat")
    p.add_argument("--verifier", type=int, default=200)
    a = p.parse_args(argv)

    fs, cfg = connexion(), configuration()
    racine = cfg["racine_complete"]
    nom = suivi_mlflow.nom_mlflow(a.nom)
    src = f"{racine}/resultats/ocr_maison/{nom}"
    if not fs.exists(f"{src}/meilleur.pt"):
        raise SystemExit(f"[registre] pas de meilleur.pt pour {nom} ({src})")

    octets = fs.cat(f"{src}/meilleur.pt")
    sha = hashlib.sha256(octets).hexdigest()
    ck = torch.load(io.BytesIO(octets), map_location="cpu", weights_only=False)
    alphabet, reglages, epoque = list(ck["alphabet"]), dict(ck["reglages"]), int(ck["epoque"])
    hauteur = int(reglages["hauteur"])
    modele = ec.Crnn(len(alphabet) + 1, hauteur)
    modele.load_state_dict(ck["modele"])                    # controle d'integrite : les poids vont dans le reseau
    n_params = sum(t.numel() for t in modele.parameters())

    histo = []
    if fs.exists(f"{src}/dernier.pt"):
        histo = torch.load(io.BytesIO(fs.cat(f"{src}/dernier.pt")), map_location="cpu", weights_only=False).get("histo", [])
    h = next((x for x in histo if int(x["epoque"]) == epoque), {})
    lire = lambda f: pd.read_csv(io.BytesIO(fs.cat(f"{src}/{f}"))) if fs.exists(f"{src}/{f}") else pd.DataFrame()  # noqa: E731
    mv = lire("mesure_validation.csv")
    final = fs.exists(f"{src}/mesure.csv") and fs.exists(f"{src}/historique.csv")
    mt = lire("mesure.csv") if final else pd.DataFrame()
    print(f"[registre] {nom} : epoque {epoque} retenue (validation LS11), {n_params:,} parametres, "
          f"{'entrainement FINI (test LS12 joint)' if final else 'entrainement en cours (validation seulement)'}")

    mlflow.set_experiment(suivi_mlflow.reglages_suivi(cfg)["experience"])
    client = mlflow.MlflowClient()
    try:
        deja = [v for v in client.search_model_versions(f"name='{a.registre}'")
                if (v.tags or {}).get("poids_sha256") == sha]
    except Exception:  # noqa: BLE001  (registre pas encore cree)
        deja = []
    if deja:
        v = deja[0].version
        print(f"[registre] ces poids sont deja la version {v} de {a.registre} : pas de nouvelle version")
        if a.alias:
            client.set_registered_model_alias(a.registre, a.alias, v)
            print(f"[registre] alias {a.alias} -> version {v}")
        return

    git = suivi_mlflow._git("rev-parse", "--short", "HEAD") or "inconnu"
    quand = datetime.now().isoformat(timespec="seconds")
    tous_v = mv[mv.champ == "TOUS"].iloc[0] if len(mv) and (mv.champ == "TOUS").any() else None
    fiche = f"""# {a.registre} : {nom}, epoque {epoque}

Lecteur de lignes manuscrites : bulletins individuels (BI : nom, prenom, jour, mois, annee, departement et commune
de naissance){' et feuilles de logement (FL : nom, prenom)' if 'bi_fl' in str(reglages.get('jeu', '')) else ''}. Entree : l'image d'une ligne de champ (decoupe du gabarit) ; sortie : le texte lu, normalise.

## Donnees
- jeu : {reglages.get('jeu', 'jeux/ocr/lignes.csv')} ; modele de depart : {reglages.get('depuis') or 'aucun (entraine de zero)'}
- entrainement : jeu OCR, lots LS1 a LS10 : {reglages.get('lignes_entrainement')} lignes, {reglages.get('bulletins_entrainement')} bulletins (part {reglages.get('part')})
- validation (choix de l'epoque) : LS11 ; test : LS12, mesure une seule fois a la fin de l'entrainement
- verite : Fiqual recu le plus recent, valeur arbitree en cas de divergence, divergences non arbitrees exclues
- texte appris : normalise (majuscules sans accents, chiffres, espace, ' et -) ; alphabet de {len(alphabet)} signes

## Modele
- {reglages.get('reseau')}
- {n_params:,} parametres ; images de {hauteur} px de haut, encre claire sur fond noir ; decodage CTC glouton
- depart : {reglages.get('depart')} ; taux d'apprentissage {reglages.get('lr')} ; lots de {reglages.get('batch')}

## Mesures
Validation LS11 (epoque {epoque}) :

{tableau_md(mv)}
Test LS12 :

{tableau_md(mt) if final else '_mesure a la fin de l entrainement_' + chr(10)}
## Utilisation
```python
import mlflow, pandas as pd
m = mlflow.pyfunc.load_model("models:/{a.registre}@{a.alias or 'candidat'}")
textes = m.predict(pd.DataFrame({{"image": [octets_png_1, octets_png_2]}}))
```

## Limites
- appris et mesure sur les formulaires 2026 de ce jeu ; autres formulaires ou annees non mesures
- lit le texte normalise : ni accents ni minuscules
- une ligne = un champ : les cases a cocher ne sont pas concernees

## Confidentialite
Appris sur des donnees reelles : le modele reste sur LS3 (MLflow et bucket de LS3). Toute diffusion demande l'accord
du projet.

## Tracabilite
- entrainement : {src}
- poids : sha256 {sha}
- code : commit {git} ; enregistre le {quand}
"""
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "meilleur.pt").write_bytes(octets)
        conf = {"alphabet": "".join(alphabet), "hauteur": hauteur, "blanc_ctc": 0, "decodage": "ctc glouton",
                "pretraitement": "niveaux de gris, hauteur fixe (proportions gardees), 255 - gris, /255",
                "normalisation": "reference.normaliser (majuscules sans accents)"}
        (d / "config.json").write_text(json.dumps(conf, ensure_ascii=False, indent=1), encoding="utf-8")
        (d / "fiche.md").write_text(fiche, encoding="utf-8")

        from PIL import Image
        from mlflow.models import infer_signature

        b = io.BytesIO()
        Image.new("L", (120, 40), 255).save(b, "PNG")             # image vide : seulement pour decrire l'entree
        sig = infer_signature(pd.DataFrame({"image": [b.getvalue()]}), pd.Series(["TEXTE"], name="texte"))

        with mlflow.start_run(run_name=f"ocr-modele-{nom}-ep{epoque}") as run:
            mlflow.set_tags({"etude": "ocr-maison", "chaine_etape": "ocr_registre", "campagne": "LS11",
                             "plateforme": "LS3", "donnees": "reelles, restent sur LS3", "git_commit": git,
                             "modele": f"crnn-{reglages.get('depart')}", "entrainement": nom,
                             "poids_sha256": sha, "fini": "oui" if final else "non"})
            mlflow.log_params(suivi_mlflow.parametres({**reglages, "epoque_retenue": epoque, "parametres": n_params}))
            mes = {"epoque_retenue": epoque, "parametres": n_params}
            for k in ("val_taux_pct", "val_cer_pct", "perte"):
                if k in h:
                    mes[k] = float(h[k])
            for nom_t, t in (("val", mv), ("test", mt)):
                for x in t.itertuples():
                    c = suivi_mlflow.nom_mlflow(x.champ)
                    mes[f"{nom_t}.{c}.taux_pct"], mes[f"{nom_t}.{c}.cer_pct"] = float(x.taux_pct), float(x.cer_pct)
            mlflow.log_metrics({k: v for k, v in mes.items() if v == v})
            mlflow.log_artifact(str(d / "fiche.md"))
            for f, t in (("mesure_validation.csv", mv), ("mesure_test.csv", mt), ("historique.csv", pd.DataFrame(histo))):
                if len(t):
                    mlflow.log_text(t.to_csv(index=False), f"tableaux/{f}")
            kw = dict(python_model=LecteurCrnn(), artifacts={"poids": str(d / "meilleur.pt"), "config": str(d / "config.json")},
                      code_paths=[str(ICI / "entrainer_crnn.py"), str(ICI / "reference.py")], signature=sig,
                      pip_requirements=[f"torch=={torch.__version__.split('+')[0]}", "numpy", "pillow", "pandas"],
                      registered_model_name=a.registre)
            try:
                info = mlflow.pyfunc.log_model(name="modele", **kw)
            except TypeError:                                   # anciennes versions de mlflow
                info = mlflow.pyfunc.log_model(artifact_path="modele", **kw)
            run_id = run.info.run_id

    version = getattr(info, "registered_model_version", None)
    if version is None:
        version = max(int(v.version) for v in client.search_model_versions(f"run_id='{run_id}'"))
    version = str(version)
    for k, v in {"poids_sha256": sha, "entrainement": nom, "epoque": str(epoque), "fini": "oui" if final else "non",
                 "val_taux_pct": str(h.get("val_taux_pct", "")), "val_cer_pct": str(h.get("val_cer_pct", "")),
                 "git_commit": git, "donnees": "reelles, restent sur LS3"}.items():
        client.set_model_version_tag(a.registre, version, k, v)
    client.update_model_version(a.registre, version, description=fiche[:5000])
    try:
        client.update_registered_model(a.registre, description=(
            "Lecteurs de lignes manuscrites des BI (CRNN + CTC, entraines sur le jeu OCR LS1-LS10, choisis sur LS11, "
            "mesures sur LS12). Donnees reelles : reste sur LS3. Alias : candidat = a l'essai ; champion = retenu."))
    except Exception:  # noqa: BLE001
        pass
    if a.alias:
        client.set_registered_model_alias(a.registre, a.alias, version)
    print(f"[registre] {a.registre} version {version} creee (run {run_id})"
          f"{f', alias {a.alias}' if a.alias else ''}"
          f"{f' | validation LS11 : {tous_v.taux_pct} % justes, CER {tous_v.cer_pct} %' if tous_v is not None else ''}")

    if a.verifier:                                              # le modele ENREGISTRE se recharge-t-il et lit-il ?
        t = pd.read_csv(io.BytesIO(fs.cat(f"{racine}/jeux/ocr/lignes.csv")), dtype=str).fillna("")
        t = t[t.partie == "validation"].groupby("champ").head(max(1, a.verifier // 7)).reset_index(drop=True)
        t["cible"] = [normaliser(x) for x in t.texte]
        imgs = [fs.cat(u.replace("s3://", "")) for u in t.image_s3]
        m = mlflow.pyfunc.load_model(f"models:/{a.registre}/{version}")
        lus = list(m.predict(pd.DataFrame({"image": imgs})))
        r = mesurer(pd.DataFrame({"champ": t.champ, "attendu": t.cible, "lu": [normaliser(x) for x in lus]}))
        tous = r[r.champ == "TOUS"].iloc[0]
        print(f"[registre] verification : version {version} rechargee depuis MLflow, {len(t)} lignes de validation "
              f"relues : {tous.taux_pct} % justes, CER {tous.cer_pct} % (doit etre proche de la validation ci-dessus)")


if __name__ == "__main__":
    sys.exit(main())

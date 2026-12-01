"""Enregistrer TrOCR ajuste dans le REGISTRE de modeles MLflow (onglet Models), comme un modele livrable.

Prend le meilleur modele d'un ajustement (bucket : resultats/ocr_trocr/<nom>/meilleur/, choisi sur la validation LS11)
et cree une VERSION du modele enregistre "ocr-trocr-pmq" avec :
  - le modele au format MLflow pyfunc, utilisable sans le depot :
      m = mlflow.pyfunc.load_model("models:/ocr-trocr-pmq@candidat")
      m.predict(pd.DataFrame({"image": [octets_png, ...]}))  -> textes lus (majuscules sans accents)
  - la fiche du modele : donnees, reglages, mesures du TEST LS12 (deja fait, une seule fois, a la fin de l'ajustement)
    par champ et par document (BI, FL), limites, confidentialite, tracabilite (sha256 des poids, chemin du bucket) ;
  - un alias : "candidat" par defaut ; "champion" seulement sur decision humaine.
Rien n'est recalcule sur LS12. Idempotent : des poids deja enregistres (meme sha256) ne creent pas de nouvelle version.
Verification : la version enregistree est RECHARGEE depuis MLflow et relit quelques lignes de validation (comptes seuls).
Sur processeur, TrOCR large est lent : --verifier 40 par defaut.
DONNEES REELLES : le modele a appris sur des bulletins reels ; il reste sur le MLflow et le bucket de LS3.

Usage (Jupyter, depuis ~/work/depot-gitlab, PYTHONPATH=src) :
  python scripts/ocr/enregistrer_trocr.py --nom trocr-large-fr-bifl
"""
from __future__ import annotations

import argparse
import hashlib
import io
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import mlflow
import pandas as pd

ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI))
from reference import mesurer, normaliser  # noqa: E402


def a_des_jetons(dossier) -> bool:
    """JETONS DE CHAMP : le modele (recette 2) attend <NOM>, <CNAI>... en tete du decodeur."""
    for n in ("tokenizer.json", "added_tokens.json", "special_tokens_map.json", "tokenizer_config.json"):
        p = Path(dossier) / n
        if p.exists() and "<CNAI>" in p.read_text(encoding="utf-8", errors="ignore"):
            return True
    return False


class LecteurTrocr(mlflow.pyfunc.PythonModel):
    """Des images de lignes (octets PNG) -> le texte lu, normalise. Recette 2 : avec la colonne "champ"."""

    def load_context(self, context):
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        d = context.artifacts.get("modele")
        if d is None:                                         # poids dans le bucket : on les recopie une fois
            import hashlib
            import json
            import os

            import s3fs
            src = json.loads(Path(context.artifacts["source"]).read_text(encoding="utf-8"))
            d = Path("/tmp/ocr_trocr_registre") / src["sha256"][:16]
            if not (d / "config.json").exists():
                e = os.environ.get("AWS_S3_ENDPOINT", "")
                fs = s3fs.S3FileSystem(client_kwargs={"endpoint_url": e if e.startswith("http") else "https://" + e})
                fs.get(src["s3"].rstrip("/") + "/", str(d) + "/", recursive=True)
            h = hashlib.sha256()
            for p in sorted(d.glob("*.safetensors")) or sorted(d.glob("*.bin")):
                with open(p, "rb") as fh:
                    for b in iter(lambda: fh.read(1 << 20), b""):
                        h.update(b)
            if h.hexdigest() != src["sha256"]:
                raise ValueError("poids du bucket differents de ceux enregistres (sha256)")
            d = str(d)
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.proc = TrOCRProcessor.from_pretrained(d)
        self.modele = VisionEncoderDecoderModel.from_pretrained(d).to(self.dev).eval()
        self.jetons = a_des_jetons(d)

    def predict(self, context, model_input, params=None):
        import torch
        from PIL import Image
        from reference import normaliser as norm

        imgs = list(model_input["image"])
        beams = int((params or {}).get("beams", 4 if self.jetons else 1))
        if self.jetons and "champ" not in model_input:
            raise ValueError("ce modele (recette 2) a besoin d'une colonne 'champ' : NOM, PRENOM, JNAI, MNAI, ANAI, DPNAI, CNAI")
        champs = list(model_input["champ"]) if self.jetons else [None] * len(imgs)
        tok, lus = self.proc.tokenizer, [""] * len(imgs)
        for ch in sorted(set(champs), key=str):
            idx = [i for i, c in enumerate(champs) if c == ch]
            for k in range(0, len(idx), 16):
                part = idx[k:k + 16]
                ims = [Image.open(io.BytesIO(bytes(imgs[i]))).convert("RGB") for i in part]
                extra = {}
                if self.jetons:
                    debut = [self.modele.config.decoder_start_token_id, tok.bos_token_id, tok.convert_tokens_to_ids(f"<{ch}>")]
                    extra["decoder_input_ids"] = torch.tensor([debut] * len(part), device=self.dev)
                with torch.no_grad():
                    px = self.proc(images=ims, return_tensors="pt").pixel_values.to(self.dev)
                    ids = self.modele.generate(px, max_new_tokens=42, num_beams=beams, **extra)
                for i, x in zip(part, self.proc.batch_decode(ids, skip_special_tokens=True)):
                    lus[i] = norm(x)
        return pd.Series(lus, name="texte")


def md(m: pd.DataFrame) -> str:
    if m is None or not len(m):
        return "_non mesure_\n"
    lignes = ["| champ | lignes | justes (%) | IC 95 % | CER (%) |", "| --- | ---: | ---: | --- | ---: |"]
    lignes += [f"| {x.champ} | {x.n} | {x.taux_pct} | [{x.ic_bas} ; {x.ic_haut}] | {x.cer_pct} |" for x in m.itertuples()]
    return "\n".join(lignes) + "\n"


def main(argv=None):
    from mesure_qualite.chaine import suivi_mlflow
    from mesure_qualite.chaine.etape import configuration, connexion

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nom", default="trocr-large-fr-bifl")
    p.add_argument("--registre", default="ocr-trocr-pmq")
    p.add_argument("--alias", default="candidat")
    p.add_argument("--verifier", type=int, default=40)
    p.add_argument("--poids-bucket", action="store_true",
                   help="ne pas envoyer les poids dans MLflow : le registre garde leur chemin dans le bucket et leur sha256")
    p.add_argument("--artefacts-s3", action="store_true",
                   help="poids ecrits directement dans le bucket (resultats/mlflow_artefacts/), pas via le serveur MLflow")
    a = p.parse_args(argv)

    fs, cfg = connexion(), configuration()
    R = cfg["racine_complete"]
    src = f"{R}/resultats/ocr_trocr/{a.nom}"
    if not fs.exists(f"{src}/meilleur/config.json"):
        raise SystemExit(f"[registre] pas de modele dans {src}/meilleur/")
    lire = lambda f: pd.read_csv(io.BytesIO(fs.cat(f"{src}/{f}")), dtype=str).fillna("") if fs.exists(f"{src}/{f}") else pd.DataFrame()  # noqa: E731
    histo, pred = lire("historique.csv"), lire("predictions.csv")
    meil = histo[histo.meilleur.str.lower() == "true"].iloc[-1] if len(histo) else None
    epoque = int(meil.epoque) if meil is not None else -1

    # les mesures du test LS12 (deja fait) : tout, BI seul, FL seul
    mt = {}
    if len(pred):
        pred["attendu"] = [normaliser(x) for x in pred.texte]
        if "document" not in pred:
            pred["document"] = "BI"
        for doc, g in [("BI+FL", pred), ("BI", pred[pred.document.isin(["", "BI"])]), ("FL", pred[pred.document == "FL"])]:
            if len(g):
                mt[doc] = mesurer(g[["champ", "attendu", "lu"]])

    with tempfile.TemporaryDirectory() as d:
        d = Path(d) / "modele"
        fs.get(f"{src}/meilleur", str(d), recursive=True)
        if not (d / "config.json").exists():                       # fs.get a pu creer un sous-dossier
            sous = next(Path(d).rglob("config.json")).parent
            d = sous
        poids = sorted(d.glob("*.safetensors")) or sorted(d.glob("*.bin"))
        h = hashlib.sha256()
        for f in poids:
            with open(f, "rb") as fh:
                for bloc in iter(lambda: fh.read(1 << 20), b""):
                    h.update(bloc)
        sha = h.hexdigest()
        taille = sum(f.stat().st_size for f in poids) / 1e9
        jetons = a_des_jetons(d)
        recette = "2 (jeton de champ, augmentation, lissage 0,1, tirage pondere, exemples difficiles, beam 4)" if jetons else "1"
        print(f"[registre] {a.nom} : epoque {epoque} (meilleure sur LS11), poids {taille:.1f} Go, sha256 {sha[:12]}..., recette {recette}")

        client = mlflow.MlflowClient()
        if a.artefacts_s3:
            import os
            e = os.environ.get("AWS_S3_ENDPOINT", "")
            os.environ.setdefault("MLFLOW_S3_ENDPOINT_URL", e if e.startswith("http") else "https://" + e)
            nom_exp = "ocr-registre-s3"
            if mlflow.get_experiment_by_name(nom_exp) is None:
                mlflow.create_experiment(nom_exp, artifact_location=f"s3://{R}/resultats/mlflow_artefacts/{nom_exp}")
            mlflow.set_experiment(nom_exp)
            print(f"[registre] artefacts dans le bucket : s3://{R}/resultats/mlflow_artefacts/{nom_exp}")
        else:
            mlflow.set_experiment(suivi_mlflow.reglages_suivi(cfg)["experience"])
        try:
            deja = [v for v in client.search_model_versions(f"name='{a.registre}'") if (v.tags or {}).get("poids_sha256") == sha]
        except Exception:  # noqa: BLE001
            deja = []
        if deja:
            v = deja[0].version
            print(f"[registre] deja la version {v} de {a.registre} : pas de nouvelle version")
            if a.alias:
                client.set_registered_model_alias(a.registre, a.alias, v)
                print(f"[registre] alias {a.alias} -> version {v}")
            return

        git = suivi_mlflow._git("rev-parse", "--short", "HEAD") or "inconnu"
        quand = datetime.now().isoformat(timespec="seconds")
        fiche = f"""# {a.registre} : {a.nom}, epoque {epoque}

TrOCR large (encodeur de vision + decodeur de texte), ajuste sur nos lignes manuscrites : bulletins individuels (BI :
nom, prenom, jour, mois, annee, departement et commune de naissance) et feuilles de logement (FL : nom, prenom).
Entree : l'image d'une ligne de champ ; sortie : le texte lu, normalise (majuscules sans accents).

## Donnees et reglages
- depart : agomberto/trocr-large-handwritten-fr (Nexus) ; ajustement complet (encodeur et decodeur), bf16, H100
- recette : {recette}
- jeu : jeux/ocr/lignes_bi_fl.csv ; entrainement LS1-LS10, choix de l'epoque sur LS11 ({'taux de champs justes' if jetons else 'CER'}), test LS12 une seule fois
- verite : Fiqual recu (A), valeur arbitree (B) ; divergences non arbitrees (C) exclues
- epoque retenue : {epoque} ; validation LS11 : {meil.val_taux_pct if meil is not None else '?'} % justes, CER {meil.val_cer_pct if meil is not None else '?'} %

## Test LS12 (brut : sans liste de prenoms, sans dictionnaire de communes, sans consignes)
BI + FL :

{md(mt.get('BI+FL'))}
BI seul :

{md(mt.get('BI'))}
FL seule :

{md(mt.get('FL'))}
## Utilisation
```python
import mlflow, pandas as pd
m = mlflow.pyfunc.load_model("models:/{a.registre}@{a.alias or 'candidat'}")
textes = m.predict(pd.DataFrame({{"image": [octets_png_1, octets_png_2]{', "champ": ["NOM", "CNAI"]' if jetons else ''}}}))
```
{'Recette 2 : la colonne "champ" est obligatoire (NOM, PRENOM, JNAI, MNAI, ANAI, DPNAI, CNAI) ; beam search 4 par defaut, params={"beams": 1} pour aller plus vite.' if jetons else ''}
Un GPU est conseille (558 millions de poids) ; sur processeur, la lecture est lente.

## Limites
- appris et mesure sur les formulaires 2026 de ce jeu ; autres formulaires ou annees non mesures
- un modele de langue dans le decodeur : il peut ecrire un mot plausible au lieu du mot ecrit (a surveiller sur les noms)
- les consignes de saisie (departement, pays...) ne sont pas appliquees par le modele

## Confidentialite
Appris sur des donnees reelles : le modele reste sur LS3 (MLflow et bucket de LS3). Toute diffusion demande l'accord du projet.

## Tracabilite
- ajustement : {src}
- poids : sha256 {sha}
- code : commit {git} ; enregistre le {quand}
"""
        (d.parent / "fiche.md").write_text(fiche, encoding="utf-8")
        from PIL import Image
        from mlflow.models import infer_signature

        b = io.BytesIO()
        Image.new("L", (120, 40), 255).save(b, "PNG")
        exemple = pd.DataFrame({"image": [b.getvalue()], "champ": ["NOM"]}) if jetons else pd.DataFrame({"image": [b.getvalue()]})
        sig = infer_signature(exemple, pd.Series(["TEXTE"], name="texte"), params={"beams": 4 if jetons else 1})
        import torch
        import transformers

        with mlflow.start_run(run_name=f"ocr-modele-{a.nom}-ep{epoque}") as run:
            mlflow.set_tags({"etude": "ocr-trocr", "chaine_etape": "ocr_registre", "campagne": "LS12", "plateforme": "LS3",
                             "donnees": "reelles, restent sur LS3", "git_commit": git, "modele": "trocr-large-fr",
                             "entrainement": a.nom, "poids_sha256": sha, "recette": "2" if jetons else "1"})
            mes = {"epoque_retenue": epoque}
            for doc, m in mt.items():
                for x in m.itertuples():
                    k = f"test.{suivi_mlflow.nom_mlflow(doc)}.{suivi_mlflow.nom_mlflow(x.champ)}"
                    mes[f"{k}.taux_pct"], mes[f"{k}.cer_pct"] = float(x.taux_pct), float(x.cer_pct)
            mlflow.log_metrics({k: v for k, v in mes.items() if v == v})
            mlflow.log_artifact(str(d.parent / "fiche.md"))
            for doc, m in mt.items():
                mlflow.log_text(m.to_csv(index=False), f"tableaux/mesure_test_{doc}.csv")
            if len(histo):
                mlflow.log_text(histo.to_csv(index=False), "tableaux/historique.csv")
            if a.poids_bucket:
                import json
                (d.parent / "source.json").write_text(json.dumps({"s3": f"{src}/meilleur", "sha256": sha}), encoding="utf-8")
                arts = {"source": str(d.parent / "source.json")}
                mlflow.set_tag("poids", f"bucket : {src}/meilleur")
            else:
                arts = {"modele": str(d)}
            kw = dict(python_model=LecteurTrocr(), artifacts=arts, code_paths=[str(ICI / "reference.py")],
                      signature=sig, registered_model_name=a.registre,
                      pip_requirements=[f"torch=={torch.__version__.split('+')[0]}",
                                        f"transformers=={transformers.__version__}", "pillow", "pandas", "s3fs"])
            print("[registre] envoi dans MLflow : " + ("la fiche et le chemin des poids (bucket)" if a.poids_bucket
                  else "le modele (quelques minutes : environ 2 Go)"))
            try:
                info = mlflow.pyfunc.log_model(name="modele", **kw)
            except TypeError:
                info = mlflow.pyfunc.log_model(artifact_path="modele", **kw)
            run_id = run.info.run_id

    version = getattr(info, "registered_model_version", None)
    if version is None:
        version = max(int(v.version) for v in client.search_model_versions(f"run_id='{run_id}'"))
    version = str(version)
    a_des_jetons_reg = jetons
    for k, v in {"poids_sha256": sha, "entrainement": a.nom, "epoque": str(epoque), "git_commit": git,
                 "donnees": "reelles, restent sur LS3"}.items():
        client.set_model_version_tag(a.registre, version, k, v)
    client.update_model_version(a.registre, version, description=fiche[:5000])
    try:
        client.update_registered_model(a.registre, description=(
            "TrOCR ajuste sur les lignes manuscrites des BI et des FL (LS1-LS10), choisi sur LS11, mesure sur LS12. "
            "Donnees reelles : reste sur LS3. Alias : candidat = a l'essai ; champion = retenu."))
    except Exception:  # noqa: BLE001
        pass
    if a.alias:
        client.set_registered_model_alias(a.registre, a.alias, version)
    print(f"[registre] {a.registre} version {version} creee (run {run_id}){f', alias {a.alias}' if a.alias else ''}")

    if a.verifier:
        t = pd.read_csv(io.BytesIO(fs.cat(f"{R}/jeux/ocr/lignes_bi_fl.csv")), dtype=str).fillna("")
        t = t[t.partie == "validation"].groupby("champ").head(max(1, a.verifier // 7)).reset_index(drop=True)
        imgs = [fs.cat(u.replace("s3://", "")) for u in t.image_s3]
        m = mlflow.pyfunc.load_model(f"models:/{a.registre}/{version}")
        entree = pd.DataFrame({"image": imgs, "champ": list(t.champ)}) if a_des_jetons_reg else pd.DataFrame({"image": imgs})
        lus = list(m.predict(entree))
        r = mesurer(pd.DataFrame({"champ": t.champ, "attendu": [normaliser(x) for x in t.texte],
                                  "lu": [normaliser(x) for x in lus]}))
        tous = r[r.champ == "TOUS"].iloc[0]
        print(f"[registre] verification : version {version} rechargee depuis MLflow, {len(t)} lignes de validation "
              f"relues : {tous.taux_pct} % justes (petit echantillon : doit etre du meme ordre que la validation)")


if __name__ == "__main__":
    sys.exit(main())

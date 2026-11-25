"""Ajuster TrOCR sur le jeu OCR des bulletins, sur GPU (service vscode-pytorch du projet de groupe).

Autonome : n'importe que reference.py (mesures). Lit le jeu dans le bucket (S3, jetons dans l'environnement), ecrit
le meilleur modele et les mesures dans le bucket, suit chaque epoque dans MLflow (si MLFLOW_TRACKING_URI est defini).
Meme protocole que le modele maison : entrainement LS1-LS10, choix de l'epoque sur LS11 (CER), test LS12 une seule
fois a la fin, texte normalise (majuscules sans accents) et memes regles de comparaison.
On ne rejoue pas tout : apres chaque epoque, point de reprise local (/tmp) ; --reprendre repart de la derniere epoque.
DONNEES REELLES : jeu, modele ajuste et predictions restent sur LS3 (bucket et MLflow de LS3).

Usage (service GPU, dossier contenant ce fichier et reference.py) :
  python ajuster_trocr.py --essai                      300 lignes, 1 epoque : verifie tout en 5 min, n'ecrit rien
  python ajuster_trocr.py --nom trocr-large-fr --heures 6
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import pickle
import random
import subprocess
import sys
import tarfile
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import s3fs
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reference import mesurer, normaliser  # noqa: E402

RACINE = "travail/projet-mesure-qualite-rp-gpu/confidentiel/personnel_sensible"
NEXUS = "https://nexus.insee.fr/repository/huggingface-hosted/{nom}/model.tar.gz"
CACHE = Path("/tmp/jeu_ocr")
LOCAL = Path("/tmp/ocr_trocr")


def fs_s3():
    return s3fs.S3FileSystem(client_kwargs={"endpoint_url": "https://" + os.environ.get("AWS_S3_ENDPOINT",
                                                                                         "minio.datascience.kube.insee.fr")})


def recuperer_modele(nom: str) -> Path:
    """Le modele de Nexus (depot huggingface-hosted de l'Insee), une fois par service."""
    d = Path("/tmp/modeles") / nom
    if (d / "config.json").exists():
        return d
    d.mkdir(parents=True, exist_ok=True)
    print(f"[trocr] telechargement de {nom} depuis Nexus")
    subprocess.run(["curl", "-fsSL", "-o", str(d / "model.tar.gz"), NEXUS.format(nom=nom)], check=True)
    with tarfile.open(d / "model.tar.gz") as t:
        t.extractall(d, filter="data")
    (d / "model.tar.gz").unlink()
    sous = [p.parent for p in d.rglob("config.json")]
    if sous and sous[0] != d:                                   # archive avec un sous-dossier
        for f in sous[0].iterdir():
            f.rename(d / f.name)
    if not (d / "tokenizer.json").exists() and (d / "vocab.json").exists() and (d / "merges.txt").exists():
        from tokenizers import ByteLevelBPETokenizer
        ByteLevelBPETokenizer.from_file(str(d / "vocab.json"), str(d / "merges.txt")).save(str(d / "tokenizer.json"))
    return d


def images(fs, t: pd.DataFrame, partie: str) -> dict:
    """Les PNG de la partie, copies une fois dans /tmp/jeu_ocr (meme cache que le modele maison)."""
    f = CACHE / f"{partie}.pkl"
    deja = pickle.loads(f.read_bytes()) if f.exists() else {}
    manque = [(i, u.replace("s3://", "")) for i, u in zip(t.id, t.image_s3) if i not in deja]
    for k in range(0, len(manque), 2000):
        m = manque[k:k + 2000]
        res = fs.cat([u for _, u in m])
        deja.update({i: res[u] for i, u in m})
        print(f"[trocr]   {partie} : {min(k + 2000, len(manque))}/{len(manque)} images copiees")
    if manque:
        CACHE.mkdir(parents=True, exist_ok=True)
        f.write_bytes(pickle.dumps(deja))
    return deja


class Jeu(torch.utils.data.Dataset):
    def __init__(self, t, octets, proc, augmenter):
        self.t, self.o, self.proc, self.aug = t.reset_index(drop=True), octets, proc, augmenter

    def __len__(self):
        return len(self.t)

    def __getitem__(self, i):
        x = self.t.iloc[i]
        im = Image.open(io.BytesIO(self.o[x.id])).convert("RGB")
        if self.aug:                                            # leger etirement horizontal
            w = max(8, round(im.width * random.uniform(0.85, 1.15)))
            im = im.resize((w, im.height))
        px = self.proc(images=im, return_tensors="pt").pixel_values[0]
        lab = self.proc.tokenizer(x.cible, max_length=40, truncation=True).input_ids
        return px, lab


def assembler(lot, pad):
    px = torch.stack([a for a, _ in lot])
    n = max(len(b) for _, b in lot)
    lab = torch.full((len(lot), n), -100, dtype=torch.long)
    for i, (_, b) in enumerate(lot):
        lab[i, :len(b)] = torch.tensor(b)
    return px, lab


def lire(modele, proc, t, octets, dev, batch=96):
    modele.eval()
    jeu = Jeu(t, octets, proc, False)
    dl = torch.utils.data.DataLoader(jeu, batch_size=batch, num_workers=8, collate_fn=lambda l: assembler(l, 0))
    lus = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for px, _ in dl:
            ids = modele.generate(px.to(dev), max_new_tokens=40, num_beams=1)
            lus += proc.batch_decode(ids, skip_special_tokens=True)
    return lus


def mlflow_epoque(nom, reglages, h):
    if not os.environ.get("MLFLOW_TRACKING_URI"):
        return
    try:
        import mlflow
        mlflow.set_experiment("fiqual-banc-essai")
        cle = f"ocr-trocr-suivi|{nom}"
        d = mlflow.search_runs(filter_string=f"tags.chaine_cle = '{cle}'", max_results=1)
        rid = d.run_id.iloc[0] if len(d) else None
        with mlflow.start_run(run_id=rid, run_name=None if rid else f"ocr-trocr-{nom}-suivi"):
            if not rid:
                mlflow.set_tags({"chaine_cle": cle, "campagne": "LS11", "chaine_etape": "ocr_trocr_suivi",
                                 "plateforme": "LS3", "donnees": "reelles, restent sur LS3", "appareil": "gpu"})
                mlflow.log_params({k: str(v)[:500] for k, v in reglages.items()})
            mlflow.log_metrics({k: float(h[k]) for k in ("perte", "val_taux_pct", "val_cer_pct", "minutes")},
                               step=int(h["epoque"]))
    except Exception as e:  # noqa: BLE001
        print(f"[mlflow] epoque non enregistree ({type(e).__name__} : {str(e)[:120]})")


def main(argv=None):
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--modele", default="agomberto/trocr-large-handwritten-fr")
    p.add_argument("--nom", default="trocr-large-fr")
    p.add_argument("--epoques", type=int, default=10)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--heures", type=float, default=6.0, help="temps maximal : on s'arrete proprement avant")
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--essai", action="store_true", help="300 lignes, 1 epoque, rien n'est ecrit")
    p.add_argument("--reprendre", action="store_true")
    p.add_argument("--jeu", default="jeux/ocr/lignes.csv", help="BI + FL : jeux/ocr/lignes_bi_fl.csv")
    p.add_argument("--geler-encodeur", action="store_true", help="n'ajuster que le decodeur (si sur-apprentissage)")
    a = p.parse_args(argv)
    assert torch.cuda.is_available(), "pas de GPU : ce script est fait pour le service vscode-pytorch"
    dev, t_debut = "cuda", time.time()
    random.seed(0)
    torch.manual_seed(0)

    fs = fs_s3()
    t = pd.read_csv(io.BytesIO(fs.cat(f"{RACINE}/{a.jeu}")), dtype=str).fillna("")
    if "document" not in t:
        t["document"] = "BI"
    t.loc[t.document == "", "document"] = "BI"
    print(f"[trocr] jeu : {a.jeu}")
    t["cible"] = [normaliser(x) for x in t.texte]
    t = t[t.cible != ""]
    tr, va, te = (t[t.partie == x].reset_index(drop=True) for x in ("entrainement", "validation", "test"))
    if a.essai:
        tr, va, te, a.epoques = tr.sample(300, random_state=0), va.head(100), te.head(100), 1
    print(f"[trocr] {a.modele} | entrainement {len(tr)}, validation {len(va)}, test {len(te)} lignes | "
          f"GPU {torch.cuda.get_device_name(0)} | {a.heures} h au plus")
    oct_ = {**images(fs, tr, "entrainement"), **images(fs, va, "validation"), **images(fs, te, "test")}

    d = recuperer_modele(a.modele)
    proc = TrOCRProcessor.from_pretrained(str(d))
    modele = VisionEncoderDecoderModel.from_pretrained(str(d)).to(dev)
    tok = proc.tokenizer
    modele.config.decoder_start_token_id = modele.config.decoder_start_token_id or tok.cls_token_id or tok.bos_token_id
    modele.config.pad_token_id = tok.pad_token_id
    modele.config.eos_token_id = tok.sep_token_id or tok.eos_token_id
    if a.geler_encodeur:
        for q in modele.encoder.parameters():
            q.requires_grad = False
    a_regler = [q for q in modele.parameters() if q.requires_grad]
    print(f"[trocr] {sum(q.numel() for q in a_regler):,} poids ajustes sur {sum(q.numel() for q in modele.parameters()):,}"
          f"{' (encodeur gele)' if a.geler_encodeur else ' (ajustement complet)'}")
    optim = torch.optim.AdamW(a_regler, lr=a.lr, weight_decay=0.01)
    dl = torch.utils.data.DataLoader(Jeu(tr, oct_, proc, True), batch_size=a.batch, shuffle=True, num_workers=8,
                                     collate_fn=lambda l: assembler(l, tok.pad_token_id), drop_last=True)
    pas_total = a.epoques * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(optim, lambda s: min(1.0, (s + 1) / 500) * max(0.05, 1 - s / pas_total))
    local = LOCAL / a.nom
    reglages = {"modele": a.modele, "lr": a.lr, "batch": a.batch, "epoques_max": a.epoques, "patience": a.patience,
                "lignes_entrainement": len(tr), "texte": "normalise (majuscules sans accents)", "precision": "bf16",
                "jeu": a.jeu, "encodeur_gele": a.geler_encodeur}
    histo, meilleur, sans, ep0 = [], None, 0, 0
    if a.reprendre and (local / "reprise.pt").exists():
        ck = torch.load(local / "reprise.pt", map_location="cpu", weights_only=False)
        modele.load_state_dict(ck["modele"]); optim.load_state_dict(ck["optim"]); sched.load_state_dict(ck["sched"])
        histo, meilleur, sans, ep0 = ck["histo"], ck["meilleur"], ck["sans"], ck["epoque"]
        print(f"[trocr] reprise apres l'epoque {ep0}")

    for ep in range(ep0 + 1, a.epoques + 1):
        if sans >= a.patience:
            break
        modele.train()
        t0, perte, n = time.time(), 0.0, 0
        for k, (px, lab) in enumerate(dl):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = modele(pixel_values=px.to(dev), labels=lab.to(dev)).loss
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(modele.parameters(), 1.0)
            optim.step(); sched.step()
            perte, n = perte + loss.item(), n + 1
            if k % 200 == 0:
                print(f"[trocr]   epoque {ep} : {k}/{len(dl)} lots | perte {perte / n:.3f} | {(time.time() - t0) / 60:.1f} min")
        lus = lire(modele, proc, va, oct_, dev)
        mv = mesurer(pd.DataFrame({"champ": va.champ, "attendu": va.cible, "lu": [normaliser(x) for x in lus]}))
        tous = mv[mv.champ == "TOUS"].iloc[0]
        progres = meilleur is None or tous.cer_pct < meilleur
        h = {"epoque": ep, "perte": round(perte / max(n, 1), 4), "val_taux_pct": float(tous.taux_pct),
             "val_cer_pct": float(tous.cer_pct), "minutes": round((time.time() - t0) / 60, 1), "meilleur": progres}
        histo.append(h)
        print(f"[trocr] epoque {ep} : perte {h['perte']} | validation LS11 : {tous.taux_pct} % justes, "
              f"CER {tous.cer_pct} %{' (meilleur)' if progres else ''} | {h['minutes']} min")
        print(mv.to_string(index=False))
        if progres:
            meilleur, sans = float(tous.cer_pct), 0
            if not a.essai:
                modele.save_pretrained(local / "meilleur"); proc.save_pretrained(local / "meilleur")
                (local / "meilleur" / "mesure_validation.csv").write_text(mv.to_csv(index=False))
        else:
            sans += 1
        if not a.essai:
            local.mkdir(parents=True, exist_ok=True)
            torch.save({"modele": modele.state_dict(), "optim": optim.state_dict(), "sched": sched.state_dict(),
                        "histo": histo, "meilleur": meilleur, "sans": sans, "epoque": ep}, local / "reprise.pt")
            mlflow_epoque(a.nom, reglages, h)
        reste_h = a.heures - (time.time() - t_debut) / 3600
        if reste_h < 1.3 * h["minutes"] / 60 + 0.25:
            print(f"[trocr] arret : il reste {reste_h:.1f} h, pas assez pour une epoque de plus et le test")
            break

    # ---- test LS12, une seule fois, avec le meilleur modele
    if not a.essai and (local / "meilleur" / "config.json").exists():
        modele = VisionEncoderDecoderModel.from_pretrained(str(local / "meilleur")).to(dev)
    lus = lire(modele, proc, te, oct_, dev)
    te = te.assign(lu_brut=lus, lu=[normaliser(x) for x in lus], attendu=te.cible)
    m = mesurer(te[["champ", "attendu", "lu"]])
    print(pd.DataFrame(histo).to_string(index=False))
    print("[trocr] TEST LS12 :")
    print(m.to_string(index=False))
    for doc in ("BI", "FL"):
        g = te[te.document == doc]
        if len(g) and te.document.nunique() > 1:
            print(f"[trocr] TEST LS12, {doc} seul :")
            print(mesurer(g[["champ", "attendu", "lu"]]).to_string(index=False))
    if a.essai:
        print("[trocr] essai : rien n'est ecrit (ni bucket, ni MLflow)")
        return
    sortie = f"{RACINE}/resultats/ocr_trocr/{a.nom}"
    pred = te[["id", "cle", "document", "champ", "lot", "texte", "lu_brut", "lu"]].to_csv(index=False)
    fs.pipe(f"{sortie}/predictions.csv", pred.encode())
    fs.pipe(f"{sortie}/mesure.csv", m.to_csv(index=False).encode())
    fs.pipe(f"{sortie}/historique.csv", pd.DataFrame(histo).to_csv(index=False).encode())
    fs.put(str(local / "meilleur"), f"{sortie}/meilleur", recursive=True)
    print(f"[trocr] ecrit : {sortie}/ (meilleur/, mesure.csv, predictions.csv, historique.csv)")
    if os.environ.get("MLFLOW_TRACKING_URI"):
        import mlflow
        mlflow.set_experiment("fiqual-banc-essai")
        with mlflow.start_run(run_name=f"ocr-trocr-{a.nom}"):
            mlflow.set_tags({"campagne": "LS12", "chaine_etape": "ocr_trocr", "modele": a.modele, "ajuste": "oui",
                             "appareil": "gpu", "plateforme": "LS3", "donnees": "reelles, restent sur LS3",
                             "modele_bucket": sortie + "/meilleur"})
            mlflow.log_params({k: str(v)[:500] for k, v in reglages.items()})
            mes = {}
            for x in m.itertuples():
                c = x.champ.lower()
                mes.update({f"{c}.taux_pct": x.taux_pct, f"{c}.cer_pct": x.cer_pct, f"{c}.n": x.n})
            mlflow.log_metrics({k: float(v) for k, v in mes.items() if v == v})
            mlflow.log_text(m.to_csv(index=False), "tableaux/mesure.csv")
            mlflow.log_text(pd.DataFrame(histo).to_csv(index=False), "tableaux/historique.csv")
            mlflow.log_text(pred, "detail/predictions.csv")
        print(f"[mlflow] ocr-trocr-{a.nom} enregistre")
    print(f"[trocr] fini en {(time.time() - t_debut) / 3600:.1f} h : pensez a SUPPRIMER le service GPU")


if __name__ == "__main__":
    sys.exit(main())

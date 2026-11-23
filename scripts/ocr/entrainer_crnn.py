"""Entrainer NOTRE modele de lecture de lignes (CRNN + CTC) sur le jeu OCR, sur processeur (ou GPU s'il y en a un).

Le reseau est celui de PyLaia (blocs de convolution, LSTM bidirectionnel, couche lineaire, CTC), ecrit en torch pur.
Deux departs :
  --depart zero : poids au hasard (modele entierement a nous) ; hauteur des images 64 px par defaut ;
  --depart popp : convolutions et LSTM de Teklia/pylaia-popp (licence MIT), nouvelle couche de sortie ; 128 px.
Le texte appris est le texte NORMALISE de l'evaluation (majuscules sans accents, chiffres, espace, ' et -).
Jeu : jeux/ocr/lignes.csv ; entrainement LS1-10, validation LS11 (choix du meilleur modele), test LS12 (mesure finale).
--part 0.25 : n'entraine que sur 25 % des BULLETINS d'entrainement (tirage fixe) -> courbe d'apprentissage.

On ne rejoue pas tout : apres chaque epoque, le point de reprise est ecrit (/tmp et bucket) ; une relance avec le meme
--nom repart de la derniere epoque faite. A la fin : mesure sur le test, run MLflow "ocr-maison-<nom>" (historique
par epoque, mesures par champ en validation et en test, predictions). En cas d'arret sur erreur : run "...-ECHEC".
Pendant l'entrainement, APRES CHAQUE EPOQUE : run "ocr-maison-<nom>-suivi" (perte et validation par champ, par epoque).
DONNEES REELLES : images, modeles entraines et predictions restent sur LS3 (/tmp, bucket et MLflow de LS3).

Usage (depuis ~/work/depot-gitlab, PYTHONPATH=src) :
  python scripts/ocr/entrainer_crnn.py --nom essai --limite 600 --epoques 2      essai court : rien n'est ecrit
  python scripts/ocr/entrainer_crnn.py --nom zero-h64-p100 --depart zero --threads 32
"""
from __future__ import annotations

import argparse
import io
import pickle
import random
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reference import mesurer, normaliser  # noqa: E402

CACHE = Path("/tmp/jeu_ocr")
LOCAL = Path("/tmp/ocr_maison")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- le reseau
class Bloc(nn.Module):
    def __init__(self, cin, cout, pool):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, 1, 1, bias=False)
        self.batchnorm = nn.BatchNorm2d(cout)
        self.act = nn.LeakyReLU()
        self.pool = nn.MaxPool2d(pool) if pool else None

    def forward(self, x):
        x = self.act(self.batchnorm(self.conv(x)))
        return self.pool(x) if self.pool is not None else x


class Crnn(nn.Module):
    """Comme LaiaCRNN de pylaia-popp : convolutions 12-24-48-48, pools 2-2-0-2, LSTM 3x256 bidirectionnel."""

    def __init__(self, n_sorties, hauteur, canaux=(12, 24, 48, 48), pools=(2, 2, 0, 2), cache=256, couches=3,
                 dropout=0.5):
        super().__init__()
        entrees = [1, *canaux[:-1]]
        self.conv = nn.ModuleList(Bloc(a, b, p) for a, b, p in zip(entrees, canaux, pools))
        self.reduction = int(np.prod([p for p in pools if p]))
        self.rnn = nn.LSTM(canaux[-1] * (hauteur // self.reduction), cache, couches, dropout=dropout,
                           bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(2 * cache, n_sorties)

    def largeur(self, w):
        return max(1, w // self.reduction)

    def forward(self, x, largeurs):
        for b in self.conv:
            x = b(x)
        n, c, h, w = x.shape
        x = self.dropout(x.permute(3, 0, 1, 2).reshape(w, n, c * h))
        lw = [min(self.largeur(v), w) for v in largeurs]
        y, _ = self.rnn(pack_padded_sequence(x, torch.tensor(lw), enforce_sorted=False))
        y, _ = pad_packed_sequence(y, total_length=w)
        return self.linear(self.dropout(y)), lw


def depart_popp(modele: Crnn):
    """Les convolutions et le LSTM de Teklia/pylaia-popp ; la couche de sortie reste neuve (notre alphabet)."""
    import reference_pylaia as rp

    d = rp.recuperer_modele()
    ck = torch.load(d / "weights.ckpt", weights_only=False, map_location="cpu", pickle_module=rp.module_pickle())
    sd = {k[len("model."):]: v for k, v in ck["state_dict"].items()
          if k.startswith("model.") and not k.startswith("model.linear.")}
    manque, inattendu = modele.load_state_dict(sd, strict=False)
    if inattendu or [k for k in manque if not k.startswith("linear.")]:
        raise SystemExit(f"[entrainer] poids POPP incompatibles : manque {manque}, en trop {inattendu}")
    print(f"[entrainer] depart POPP : {len(sd)} poids repris, couche de sortie neuve")


# ---------------------------------------------------------------- les donnees
def telecharger(fs, t, partie: str) -> dict:
    """Les images PNG de la partie, copiees une fois dans /tmp/jeu_ocr (le bucket n'est que lu)."""
    f = CACHE / f"{partie}.pkl"
    deja = pickle.loads(f.read_bytes()) if f.exists() else {}
    a_faire = [(i, u) for i, u in zip(t.id, t.image_s3) if i not in deja]
    if a_faire:
        print(f"[entrainer] {partie} : {len(deja)} images deja copiees, {len(a_faire)} a copier du bucket")
        for k in range(0, len(a_faire), 2000):
            morceau = a_faire[k:k + 2000]
            res = fs.cat([u.replace("s3://", "") for _, u in morceau])
            for i, u in morceau:
                deja[i] = res[u.replace("s3://", "")]
            print(f"[entrainer]   {min(k + 2000, len(a_faire))}/{len(a_faire)}")
        CACHE.mkdir(parents=True, exist_ok=True)
        f.with_suffix(".tmp").write_bytes(pickle.dumps(deja))
        f.with_suffix(".tmp").replace(f)
    return deja


def image(octets: bytes, hauteur: int) -> np.ndarray:
    """Niveaux de gris, hauteur fixe, encre claire sur fond noir (comme PyLaia), en uint8 pour tenir en memoire."""
    from PIL import Image

    im = Image.open(io.BytesIO(octets)).convert("L")
    w = max(8, round(im.width * hauteur / im.height))
    return 255 - np.asarray(im.resize((w, hauteur), Image.Resampling.LANCZOS), dtype=np.uint8)


def lots(n, tailles, batch, melanger):
    """Indices par paquets de largeurs voisines (moins de remplissage) ; ordre des paquets au hasard."""
    idx = list(range(n))
    if melanger:
        random.shuffle(idx)
    res = []
    for k in range(0, n, batch * 50):
        bloc = sorted(idx[k:k + batch * 50], key=lambda i: tailles[i])
        res += [bloc[j:j + batch] for j in range(0, len(bloc), batch)]
    if melanger:
        random.shuffle(res)
    return res


def tenseur(imgs, augmenter):
    if augmenter:                                    # un peu d'etirement horizontal et de contraste
        from PIL import Image

        out = []
        for a in imgs:
            w = max(8, round(a.shape[1] * random.uniform(0.85, 1.15)))
            b = np.asarray(Image.fromarray(a).resize((w, a.shape[0]), Image.Resampling.BILINEAR), dtype=np.float32)
            out.append(np.clip(b * random.uniform(0.8, 1.2), 0, 255))
        imgs = out
    lw = [a.shape[1] for a in imgs]
    x = torch.zeros(len(imgs), 1, imgs[0].shape[0], max(lw))
    for j, a in enumerate(imgs):
        x[j, 0, :, :a.shape[1]] = torch.from_numpy(np.asarray(a, dtype=np.float32) / 255.0)
    return x, lw


def decoder(sortie, lw, alphabet):
    res = []
    for seq, w in zip(sortie.argmax(-1).T.tolist(), lw):
        prec, txt = None, []
        for c in seq[:w]:
            if c != prec and c != 0:
                txt.append(alphabet[c - 1])
            prec = c
        res.append("".join(txt))
    return res


def lire_tout(modele, imgs, batch=64):
    modele.eval()
    lus = [""] * len(imgs)
    with torch.no_grad():
        for paquet in lots(len(imgs), [a.shape[1] for a in imgs], batch, False):
            x, lw = tenseur([imgs[i] for i in paquet], False)
            s, l2 = modele(x.to(next(modele.parameters()).device), lw)
            for i, txt in zip(paquet, decoder(s, l2, MODELE_ALPHABET)):
                lus[i] = txt
    return lus


MODELE_ALPHABET: list[str] = []


def suivi_epoque(cfg: dict, nom: str, reglages: dict, h: dict, mv) -> None:
    """Apres CHAQUE epoque : le run MLflow "ocr-maison-<nom>-suivi" (cree a la premiere epoque, repris ensuite, meme
    apres une relance) recoit la perte et la validation LS11 de l'epoque, par champ. N'arrete jamais l'entrainement."""
    try:
        import mlflow

        from mesure_qualite.chaine import suivi_mlflow

        r = suivi_mlflow.reglages_suivi(cfg)
        if not r["actif"]:
            return
        mlflow.set_experiment(r["experience"])
        cle = f"ocr-maison-suivi|{nom}"
        d = mlflow.search_runs(filter_string=f"tags.chaine_cle = '{cle}'", max_results=1)
        rid = d.run_id.iloc[0] if len(d) else None
        with mlflow.start_run(run_id=rid, run_name=None if rid else f"ocr-maison-{nom}-suivi"):
            if not rid:
                mlflow.set_tags({"chaine_cle": cle, "campagne": "LS11", "chaine_etape": "ocr_maison_suivi",
                                 "modele": nom, "plateforme": "LS3", "donnees": "reelles, restent sur LS3",
                                 "etude": r["etude"], "statut": "exploratoire"})
                mlflow.log_params(suivi_mlflow.parametres(reglages))
            ep = int(h["epoque"])
            mlflow.log_metrics({"perte": h["perte"], "val_taux_pct": h["val_taux_pct"], "val_cer_pct": h["val_cer_pct"],
                                "minutes_epoque": h["minutes"]}, step=ep)
            for x in mv.itertuples():
                b = suivi_mlflow.nom_mlflow(x.champ)
                mlflow.log_metrics({f"val.{b}.taux_pct": float(x.taux_pct), f"val.{b}.cer_pct": float(x.cer_pct)}, step=ep)
            mlflow.set_tags({"epoques_faites": str(ep), "meilleure_epoque_cer": str(h.get("meilleur"))})
        print(f"[mlflow] ocr-maison-{nom}-suivi : epoque {ep} enregistree")
    except Exception as e:  # noqa: BLE001
        print(f"[mlflow] suivi de l'epoque non enregistre ({type(e).__name__} : {str(e)[:150]})")


# ---------------------------------------------------------------- l'entrainement
def main(argv=None):
    global MODELE_ALPHABET
    import pandas as pd

    from mesure_qualite.chaine import suivi_mlflow
    from mesure_qualite.chaine.etape import configuration, connexion

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nom", required=True)
    p.add_argument("--depart", choices=["zero", "popp"], default="zero")
    p.add_argument("--hauteur", type=int, default=None, help="64 (zero) ou 128 (popp) par defaut")
    p.add_argument("--part", type=float, default=1.0, help="part des bulletins d'entrainement")
    p.add_argument("--epoques", type=int, default=40)
    p.add_argument("--patience", type=int, default=6, help="arret si la validation ne progresse plus")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=None, help="3e-4 (zero) ou 1e-4 (popp) par defaut")
    p.add_argument("--threads", type=int, default=32)
    p.add_argument("--limite", type=int, default=None, help="essai court : n lignes, rien n'est ecrit")
    p.add_argument("--depuis", default=None, help="ajustement : part de ce modele deja entraine (ex. zero-h64-p100), "
                   "meme hauteur ; lr 3e-5 par defaut")
    p.add_argument("--jeu", default="jeux/ocr/lignes.csv", help="le jeu (relatif a la racine) ; BI + FL : jeux/ocr/lignes_bi_fl.csv")
    a = p.parse_args(argv)
    torch.set_num_threads(a.threads)
    random.seed(0)
    torch.manual_seed(0)
    hauteur = a.hauteur or (128 if a.depart == "popp" else 64)
    lr = a.lr or (1e-4 if a.depart == "popp" else 3e-4)
    ancien = None
    if a.depuis:
        _fs, _cfg = connexion(), configuration()
        _f = LOCAL / a.depuis / "meilleur.pt"
        _o = _f.read_bytes() if _f.exists() else _fs.cat(f"{_cfg['racine_complete']}/resultats/ocr_maison/{a.depuis}/meilleur.pt")
        ancien = torch.load(io.BytesIO(_o), weights_only=False, map_location="cpu")
        hauteur, lr = int(ancien["reglages"]["hauteur"]), a.lr or 3e-5
    essai = bool(a.limite)

    fs, cfg = connexion(), configuration()
    racine = cfg["racine_complete"]
    nom = suivi_mlflow.nom_mlflow(a.nom)
    sortie_s3 = f"{racine}/resultats/ocr_maison/{nom}"
    local = LOCAL / nom
    t = pd.read_csv(io.BytesIO(fs.cat(f"{racine}/{a.jeu}")), dtype=str).fillna("")
    print(f"[entrainer] jeu : {a.jeu}")
    t["cible"] = [normaliser(x) for x in t.texte]
    t = t[t.cible != ""]
    tr, va, te = (t[t.partie == x].reset_index(drop=True) for x in ("entrainement", "validation", "test"))
    if a.part < 1:
        cles = sorted(set(tr.cle))
        garder = set(random.Random(0).sample(cles, max(1, round(a.part * len(cles)))))
        tr = tr[tr.cle.isin(garder)].reset_index(drop=True)
    if essai:
        tr, va, te = tr.sample(min(a.limite, len(tr)), random_state=0), va.head(a.limite // 3), te.head(a.limite // 3)
        tr, va, te = tr.reset_index(drop=True), va.reset_index(drop=True), te.reset_index(drop=True)
    MODELE_ALPHABET = sorted(set("".join(t.cible)))
    if ancien is not None:
        nouveaux = sorted(set(MODELE_ALPHABET) - set(ancien["alphabet"]))
        MODELE_ALPHABET = sorted(set(MODELE_ALPHABET) | set(ancien["alphabet"]))
        print(f"[entrainer] depuis {a.depuis} (epoque {ancien.get('epoque')}) : {len(nouveaux)} signe(s) nouveau(x) {nouveaux}")
    print(f"[entrainer] {nom} | depart {a.depart}, hauteur {hauteur}, lr {lr}, part {a.part} | entrainement {len(tr)}, "
          f"validation {len(va)}, test {len(te)} lignes | alphabet {len(MODELE_ALPHABET)} signes")

    images = {}
    for partie, d in (("entrainement", tr), ("validation", va), ("test", te)):
        brutes = telecharger(fs, d, partie)
        images[partie] = [image(brutes[i], hauteur) for i in d.id]
    cibles = [[MODELE_ALPHABET.index(c) + 1 for c in x] for x in tr.cible]

    modele = Crnn(len(MODELE_ALPHABET) + 1, hauteur)
    if a.depart == "popp":
        depart_popp(modele)
    if ancien is not None:
        sd = {k: v for k, v in ancien["modele"].items() if not k.startswith("linear.")}
        modele.load_state_dict(sd, strict=False)
        with torch.no_grad():
            w, b = ancien["modele"]["linear.weight"], ancien["modele"]["linear.bias"]
            for j, c in enumerate(["<blanc>"] + list(ancien["alphabet"])):
                i = 0 if j == 0 else MODELE_ALPHABET.index(c) + 1
                modele.linear.weight[i] = w[j]
                modele.linear.bias[i] = b[j]
        print(f"[entrainer] {len(sd)} poids repris + couche de sortie recopiee signe par signe")
    modele.to(DEVICE)
    print(f"[entrainer] calcul sur {DEVICE}")
    optim = torch.optim.Adam(modele.parameters(), lr=lr)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    histo, meilleur, sans_progres, ep0 = [], None, 0, 0

    reprise = local / "dernier.pt"
    if not essai and not reprise.exists() and fs.exists(f"{sortie_s3}/dernier.pt"):
        local.mkdir(parents=True, exist_ok=True)
        reprise.write_bytes(fs.cat(f"{sortie_s3}/dernier.pt"))
    if not essai and reprise.exists():
        ck = torch.load(reprise, weights_only=False, map_location="cpu")
        modele.load_state_dict(ck["modele"])
        optim.load_state_dict(ck["optim"])
        histo, meilleur, sans_progres, ep0 = ck["histo"], ck["meilleur"], ck["sans_progres"], ck["epoque"]
        print(f"[entrainer] reprise apres l'epoque {ep0} (meilleur CER validation {meilleur})")

    reglages = {"depart": a.depart, "depuis": a.depuis, "jeu": a.jeu, "hauteur": hauteur, "lr": lr, "part": a.part, "batch": a.batch,
                "epoques_max": a.epoques, "patience": a.patience, "alphabet": "".join(MODELE_ALPHABET),
                "lignes_entrainement": len(tr), "bulletins_entrainement": tr.cle.nunique(),
                "reseau": "CRNN conv 12-24-48-48, pools 2-2-0-2, LSTM 3x256 bidirectionnel, CTC"}

    def sauver(ep):
        local.mkdir(parents=True, exist_ok=True)
        ck = {"modele": modele.state_dict(), "optim": optim.state_dict(), "histo": histo, "meilleur": meilleur,
              "sans_progres": sans_progres, "epoque": ep, "alphabet": MODELE_ALPHABET, "reglages": reglages}
        torch.save(ck, local / "dernier.tmp")
        (local / "dernier.tmp").replace(local / "dernier.pt")
        fs.pipe(f"{sortie_s3}/dernier.pt", (local / "dernier.pt").read_bytes())

    try:
        for ep in range(ep0 + 1, a.epoques + 1):
            if sans_progres >= a.patience:
                break
            modele.train()
            t0, perte, n = time.time(), 0.0, 0
            paquets = lots(len(tr), [x.shape[1] for x in images["entrainement"]], a.batch, True)
            for k, paquet in enumerate(paquets):
                x, lw = tenseur([images["entrainement"][i] for i in paquet], True)
                s, l2 = modele(x.to(DEVICE), lw)
                cib = [cibles[i] for i in paquet]
                loss = ctc(F.log_softmax(s, -1), torch.tensor([c for y in cib for c in y], device=DEVICE), torch.tensor(l2),
                           torch.tensor([len(y) for y in cib]))
                optim.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(modele.parameters(), 5.0)
                optim.step()
                perte, n = perte + loss.item() * len(paquet), n + len(paquet)
                if k % 200 == 0:
                    print(f"[entrainer]   epoque {ep} : {n}/{len(tr)} lignes | perte {perte / n:.3f} | "
                          f"{(time.time() - t0) / 60:.1f} min")
            lus = lire_tout(modele, images["validation"])
            mv = mesurer(pd.DataFrame({"champ": va.champ, "attendu": va.cible, "lu": [normaliser(x) for x in lus]}))
            tous = mv[mv.champ == "TOUS"].iloc[0]
            progres = meilleur is None or tous.cer_pct < meilleur
            if progres:
                meilleur, sans_progres = float(tous.cer_pct), 0
                if not essai:
                    local.mkdir(parents=True, exist_ok=True)
                    torch.save({"modele": modele.state_dict(), "alphabet": MODELE_ALPHABET, "reglages": reglages,
                                "epoque": ep}, local / "meilleur.pt")
                    fs.pipe(f"{sortie_s3}/meilleur.pt", (local / "meilleur.pt").read_bytes())
                    fs.pipe(f"{sortie_s3}/mesure_validation.csv", mv.to_csv(index=False).encode())
            else:
                sans_progres += 1
            histo.append({"epoque": ep, "perte": round(perte / max(n, 1), 4), "val_taux_pct": float(tous.taux_pct),
                          "val_cer_pct": float(tous.cer_pct), "minutes": round((time.time() - t0) / 60, 1),
                          "meilleur": progres})
            print(f"[entrainer] epoque {ep} : perte {perte / max(n, 1):.3f} | validation LS11 : {tous.taux_pct} % justes, "
                  f"CER {tous.cer_pct} %{' (meilleur)' if progres else ''} | {(time.time() - t0) / 60:.1f} min")
            if not essai:
                sauver(ep)
                suivi_epoque(cfg, nom, reglages, histo[-1], mv)
    except Exception:  # noqa: BLE001
        trace = traceback.format_exc()
        print(trace)
        if not essai:
            quand = datetime.now().isoformat(timespec="seconds")
            suivi_mlflow.envoyer(cfg, f"ocr-maison|{nom}|echec|{quand}", f"ocr-maison-{nom}-ECHEC",
                                 {"campagne": "LS12", "chaine_etape": "ocr_maison", "chaine_statut": "echec"},
                                 suivi_mlflow.parametres(reglages), {},
                                 {"trace.txt": trace, "historique.csv": pd.DataFrame(histo).to_csv(index=False)})
        raise

    # ---------------- mesure finale sur le test (LS12) avec le meilleur modele
    if not essai and (local / "meilleur.pt").exists():
        modele.load_state_dict(torch.load(local / "meilleur.pt", weights_only=False, map_location="cpu")["modele"])
    lus = lire_tout(modele, images["test"])
    te = te.assign(lu_brut=lus, lu=[normaliser(x) for x in lus], attendu=te.cible)
    m = mesurer(te[["champ", "attendu", "lu"]])
    print(pd.DataFrame(histo).to_string(index=False))
    print(m.to_string(index=False))
    if essai:
        print("[entrainer] essai court : rien n'est ecrit (ni /tmp/ocr_maison, ni bucket, ni MLflow)")
        return
    pred = te[["id", "cle", "champ", "lot", "texte", "lu_brut", "lu"]].to_csv(index=False).encode()
    h = pd.DataFrame(histo).to_csv(index=False)
    fs.pipe(f"{sortie_s3}/predictions.csv", pred)
    fs.pipe(f"{sortie_s3}/mesure.csv", m.to_csv(index=False).encode())
    fs.pipe(f"{sortie_s3}/historique.csv", h.encode())
    print(f"[entrainer] ecrit : {sortie_s3}/ (meilleur.pt, dernier.pt, mesure.csv, predictions.csv, historique.csv)")

    mesures = {}
    for x in m.itertuples():
        b = suivi_mlflow.nom_mlflow(x.champ)
        mesures.update({f"{b}.taux_pct": x.taux_pct, f"{b}.ic_bas": x.ic_bas, f"{b}.ic_haut": x.ic_haut,
                        f"{b}.cer_pct": x.cer_pct, f"{b}.vides_pct": x.vides_pct, f"{b}.n": x.n})
    mesures.update({"validation_meilleur_cer_pct": meilleur, "epoques_faites": len(histo)})
    mv = fs.cat(f"{sortie_s3}/mesure_validation.csv") if fs.exists(f"{sortie_s3}/mesure_validation.csv") else b""
    suivi_mlflow.envoyer(cfg, f"ocr-maison|{nom}|{len(histo)}|{meilleur}", f"ocr-maison-{nom}",
                         {"campagne": "LS12", "chaine_etape": "ocr_maison", "modele": f"crnn-{a.depart}",
                          "ajuste": "oui", "appareil": "cpu", "part": str(a.part)},
                         suivi_mlflow.parametres(reglages),
                         {k: float(v) for k, v in mesures.items() if v == v},
                         {"tableaux/mesure.csv": m.to_csv(index=False), "tableaux/historique.csv": h,
                          "tableaux/mesure_validation.csv": mv, "detail/predictions.csv": pred})


if __name__ == "__main__":
    sys.exit(main())

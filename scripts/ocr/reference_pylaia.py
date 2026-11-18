"""Reference du modele PyLaia POPP (Teklia) BRUT, sans ajustement, sur les lignes de test du jeu OCR (LS12).

PyLaia ne s'installe pas sur Python 3.14 (sa dependance nnutils-pytorch n'existe que jusqu'a Python 3.11).
Le reseau (LaiaCRNN : blocs de convolution, LSTM bidirectionnel, couche lineaire, decodage CTC) est donc reecrit
ici en torch pur, et les poids weights.ckpt y sont charges tels quels. Le reseau est construit d'apres le fichier
"model" de Teklia et la taille des poids : un poids qui ne correspond pas arrete le script.
Decodage glouton, sans modele de langue (README Teklia, test POPP : CER 16,5 % sans, 16,1 % avec).
Images comme PyLaia : niveaux de gris, hauteur fixe (128 px, proportions gardees), inversees (encre claire sur noir).
Memes lignes, memes mesures, memes sorties que scripts/ocr/reference.py.

Usage (dans le Jupyter, depuis ~/work/depot-gitlab) :
  python scripts/ocr/reference_pylaia.py --limite 140 --inverser oui    essai court : rien n'est ecrit
  python scripts/ocr/reference_pylaia.py --threads 16                    les lignes de test : S3 + MLflow
"""
from __future__ import annotations

import argparse
import io
import pickle
import subprocess
import sys
import time
import types
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reference import SCRIPT_NEXUS, mesurer, normaliser  # noqa: E402

NOM_NEXUS = "Teklia/pylaia-popp"


# ---------------------------------------------------------------- fichiers du modele
def recuperer_modele(nom: str = NOM_NEXUS) -> Path:
    """Le modele de Nexus, par le script de l'equipe datascience (une seule fois par service)."""
    d = Path("/tmp/modeles") / nom
    if not (d / "weights.ckpt").exists():
        d.mkdir(parents=True, exist_ok=True)
        subprocess.run(["bash", str(SCRIPT_NEXUS), nom], cwd=d, check=True, stdout=subprocess.DEVNULL)
        (d / "model.tar.gz").unlink(missing_ok=True)
    return d


def module_pickle():
    """Pour lire les fichiers de PyLaia sans jsonargparse ni pytorch_lightning (absents, et inutiles ici)."""
    class Entier(int):
        pass

    class Reel(float):
        pass

    class Coquille(dict):
        def __init__(self, *a, **k):
            pass

        def __setstate__(self, s):
            if isinstance(s, dict):
                self.update(s)

    class Lecteur(pickle.Unpickler):
        def find_class(self, mod, name):
            if mod.startswith("jsonargparse"):                  # PositiveInt, ClosedUnitInterval, ...
                return Reel if ("Float" in name or "Interval" in name) else Entier
            try:
                return super().find_class(mod, name)
            except Exception:  # noqa: BLE001
                return type(name, (Coquille,), {"__module__": mod})

    mp = types.ModuleType("pickle")
    mp.Unpickler = Lecteur
    mp.load = lambda f, **k: Lecteur(f, **k).load()
    return mp


def symboles(d: Path) -> dict[int, str]:
    res = {}
    for ligne in (d / "syms.txt").read_text(encoding="utf-8").splitlines():
        if ligne.strip():
            sym, i = ligne.rsplit(" ", 1)
            res[int(i)] = " " if sym in ("<space>", "") else sym
    return res


# ---------------------------------------------------------------- le reseau (comme laia.models.htr.LaiaCRNN)
def paire(v, defaut):
    if v is None:
        return defaut
    if isinstance(v, (list, tuple)):
        return tuple(int(x) for x in v)
    return (int(v), int(v))


def activation(a):
    if isinstance(a, str):
        a = getattr(nn, a, None)
    if isinstance(a, type) and issubclass(a, nn.Module):
        return a()
    return nn.LeakyReLU()                                        # defaut de PyLaia


class Bloc(nn.Module):
    """conv -> batchnorm -> activation -> maxpool (laia.nn.ConvBlock, en evaluation)."""

    def __init__(self, poids, noyau, pas, dilatation, pool, act, avec_bn, biais):
        super().__init__()
        cout, cin = poids.shape[0], poids.shape[1]
        self.pad = tuple(di * (k - 1) // 2 for k, di in zip(noyau, dilatation))
        self.conv = nn.Conv2d(cin, cout, noyau, pas, self.pad, dilatation, bias=biais)
        self.batchnorm = nn.BatchNorm2d(cout) if avec_bn else None
        self.act = act
        self.pool = nn.MaxPool2d(pool) if pool and min(pool) > 0 else None
        self.noyau, self.pas, self.dilatation, self.taille_pool = noyau, pas, dilatation, pool

    def forward(self, x):
        x = self.conv(x)
        if self.batchnorm is not None:
            x = self.batchnorm(x)
        x = self.act(x)
        return self.pool(x) if self.pool is not None else x

    def largeur(self, w: int) -> int:
        w = (w + 2 * self.pad[1] - self.dilatation[1] * (self.noyau[1] - 1) - 1) // self.pas[1] + 1
        return w // self.taille_pool[1] if self.pool is not None else w


class Crnn(nn.Module):
    def __init__(self, kw: dict, sd: dict):
        super().__init__()
        n = len({k.split(".")[1] for k in sd if k.startswith("conv.")})

        def liste(nom, defaut):
            v = kw.get(nom)
            return [paire(x, defaut) for x in v] if v else [defaut] * n

        pas, dil = liste("cnn_stride", (1, 1)), liste("cnn_dilation", (1, 1))
        pools = liste("cnn_poolsize", (0, 0)) if kw.get("cnn_poolsize") else \
            [(2, 2)] * (n - 1) + [(0, 0)]                        # defaut de PyLaia : pas de pool au dernier bloc
        acts = kw.get("cnn_activation") or ["LeakyReLU"] * n
        self.conv = nn.ModuleList(
            Bloc(sd[f"conv.{i}.conv.weight"], tuple(sd[f"conv.{i}.conv.weight"].shape[2:]), pas[i], dil[i], pools[i],
                 activation(acts[i]), f"conv.{i}.batchnorm.weight" in sd, f"conv.{i}.conv.bias" in sd)
            for i in range(n))
        genre, _, h = str(kw.get("sequencer") or "avgpool-16").partition("-")
        self.genre, self.hauteur_seq = genre, int(h) if h else None
        cache = sd["rnn.weight_hh_l0"].shape[1]
        couches = sum(1 for k in sd if k.startswith("rnn.weight_hh_l") and not k.endswith("_reverse"))
        type_rnn = nn.GRU if sd["rnn.weight_hh_l0"].shape[0] == 3 * cache else nn.LSTM
        self.entree = sd["rnn.weight_ih_l0"].shape[1]
        self.rnn = type_rnn(self.entree, cache, couches, bidirectional="rnn.weight_hh_l0_reverse" in sd)
        sortie, entree_lin = sd["linear.weight"].shape
        self.linear = nn.Linear(entree_lin, sortie)
        self.load_state_dict(sd, strict=True)                    # un poids qui ne va pas : arret ici
        self.description = (f"{n} blocs conv {[b.conv.out_channels for b in self.conv]}, pools {pools}, "
                            f"sequenceur {genre}-{self.hauteur_seq}, {type_rnn.__name__} {couches}x{cache} "
                            f"bidirectionnel, {sortie} symboles")

    def forward(self, x, largeurs):
        for b in self.conv:
            x = b(x)
            largeurs = [b.largeur(w) for w in largeurs]
        if self.hauteur_seq and x.shape[2] != self.hauteur_seq:
            pool = F.adaptive_max_pool2d if self.genre == "maxpool" else F.adaptive_avg_pool2d
            x = pool(x, (self.hauteur_seq, x.shape[3]))
        n, c, h, w = x.shape
        if c * h != self.entree:
            raise SystemExit(f"[pylaia] la sortie des convolutions fait {c}x{h}={c * h}, le LSTM attend {self.entree}")
        x = x.permute(3, 0, 1, 2).reshape(w, n, c * h)
        largeurs = [max(1, min(lw, w)) for lw in largeurs]
        y, _ = self.rnn(pack_padded_sequence(x, torch.tensor(largeurs), enforce_sorted=False))
        y, _ = pad_packed_sequence(y, total_length=w)
        return self.linear(y), largeurs


def charger(d: Path):
    mp = module_pickle()
    m = torch.load(d / "model", weights_only=False, map_location="cpu", pickle_module=mp)
    kw = dict(m.get("kwargs") or {}) if isinstance(m, dict) else {}
    ck = torch.load(d / "weights.ckpt", weights_only=False, map_location="cpu", pickle_module=mp)
    sd = {k[len("model."):]: v for k, v in ck["state_dict"].items() if k.startswith("model.")}
    return Crnn(kw, sd).eval(), kw


def decoder(sortie, largeurs, syms: dict[int, str]) -> list[str]:
    """CTC glouton : la classe la plus probable a chaque colonne, repetitions fusionnees, blancs (0) retires."""
    res = []
    for seq, w in zip(sortie.argmax(-1).T.tolist(), largeurs):
        prec, txt = None, []
        for c in seq[:w]:
            if c != prec and c != 0:
                txt.append(syms.get(c, ""))
            prec = c
        res.append("".join(txt))
    return res


def preparer(octets: bytes, hauteur: int, inverser: bool):
    import numpy as np
    from PIL import Image

    im = Image.open(io.BytesIO(octets)).convert("L")
    w = max(8, round(im.width * hauteur / im.height))
    a = np.asarray(im.resize((w, hauteur), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    return 1.0 - a if inverser else a


# ---------------------------------------------------------------- calcul
def main(argv=None):
    import pandas as pd

    from mesure_qualite.chaine import suivi_mlflow
    from mesure_qualite.chaine.etape import configuration, connexion

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--partie", default="test")
    p.add_argument("--limite", type=int, default=None, help="essai court : rien n'est ecrit")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--inverser", choices=["oui", "non"], default="oui")
    a = p.parse_args(argv)
    torch.set_num_threads(a.threads)
    inverser = a.inverser == "oui"

    d = recuperer_modele()
    modele, kw = charger(d)
    syms = symboles(d)
    hauteur = int(kw.get("fixed_input_height") or 128)
    print(f"[pylaia] {modele.description} | images hauteur {hauteur}, inversees {a.inverser}")

    fs, cfg = connexion(), configuration()
    racine = cfg["racine_complete"]
    t = pd.read_csv(io.BytesIO(fs.cat(f"{racine}/jeux/ocr/lignes.csv")), dtype=str).fillna("")
    t = t[t.partie == a.partie].reset_index(drop=True)
    if a.limite:
        t = t.groupby("champ").head(max(1, a.limite // t.champ.nunique())).reset_index(drop=True)
    print(f"[pylaia] partie {a.partie} : {len(t)} lignes | {a.threads} threads, lots de {a.batch}")

    fond = 0.0 if inverser else 1.0
    lus, t0 = [], time.time()
    for i in range(0, len(t), a.batch):
        morceau = t.iloc[i:i + a.batch]
        imgs = [preparer(fs.cat(u.replace("s3://", "")), hauteur, inverser) for u in morceau.image_s3]
        largeurs = [x.shape[1] for x in imgs]
        x = torch.full((len(imgs), 1, hauteur, max(largeurs)), fond)
        for j, im in enumerate(imgs):
            x[j, 0, :, :im.shape[1]] = torch.from_numpy(im)
        with torch.no_grad():
            sortie, lw = modele(x, largeurs)
        lus += decoder(sortie, lw, syms)
        fait = i + len(morceau)
        if (i // a.batch) % 20 == 0 or fait == len(t):
            s = (time.time() - t0) / fait
            print(f"[pylaia] {fait}/{len(t)} | {s:.3f} s/ligne | reste environ {(len(t) - fait) * s / 60:.0f} min")

    t = t.assign(lu_brut=lus, lu=[normaliser(x) for x in lus], attendu=[normaliser(x) for x in t.texte])
    m = mesurer(t[["champ", "attendu", "lu"]])
    print(m.to_string(index=False))
    if a.limite:
        print("[pylaia] essai court : rien n'est ecrit (ni S3, ni MLflow)")
        return

    nom = suivi_mlflow.nom_mlflow(NOM_NEXUS)
    sortie_s3 = f"{racine}/resultats/ocr_reference/{nom}"
    pred = t[["id", "cle", "champ", "lot", "texte", "lu_brut", "lu"]].to_csv(index=False).encode()
    fs.pipe(f"{sortie_s3}/predictions.csv", pred)
    fs.pipe(f"{sortie_s3}/mesure.csv", m.to_csv(index=False).encode())
    print(f"[pylaia] ecrit : {sortie_s3}/ (mesure.csv, predictions.csv) | {(time.time() - t0) / 60:.0f} min")

    quand = datetime.now().isoformat(timespec="seconds")
    mesures = {}
    for x in m.itertuples():
        b = suivi_mlflow.nom_mlflow(x.champ)
        mesures.update({f"{b}.taux_pct": x.taux_pct, f"{b}.ic_bas": x.ic_bas, f"{b}.ic_haut": x.ic_haut,
                        f"{b}.cer_pct": x.cer_pct, f"{b}.vides_pct": x.vides_pct, f"{b}.n": x.n})
    mesures["secondes_par_ligne"] = (time.time() - t0) / max(len(t), 1)
    suivi_mlflow.envoyer(cfg, f"ocr-reference|{nom}|{a.partie}|{a.inverser}|{quand}", f"ocr-reference-{nom}",
                         {"campagne": "LS12" if a.partie == "test" else a.partie, "chaine_etape": "ocr_reference",
                          "modele": NOM_NEXUS, "ajuste": "non", "appareil": "cpu"},
                         {"modele": NOM_NEXUS, "partie": a.partie, "batch": a.batch, "threads": a.threads,
                          "hauteur": hauteur, "inverser": a.inverser, "decodage": "ctc glouton, sans modele de langue",
                          "reseau": modele.description[:500]},
                         {k: float(v) for k, v in mesures.items() if v == v},
                         {"tableaux/mesure.csv": m.to_csv(index=False), "detail/predictions.csv": pred})


if __name__ == "__main__":
    sys.exit(main())

"""Le jeu d'entrainement OCR de la feuille de logement (evaluation, pas production) : NOM et PRENOM des personnes.

Pour chaque FL du lot : les personnes presentes dans le Fiqual recu (lignes A-D), leurs cases NOM et PRENOM decoupees
avec le gabarit valide du lot (image recalee, marge 4 px : meilleur reglage de notre OCR sur LS12, 23/11/2026).
Texte attendu, comme pour le BI : A = Fiqual recu ; B = valeur arbitree (fichier des divergences : image TABx,
RANG_INDIV = numero de la personne) ; C = divergence non arbitree, exclue.
Meme format que le jeu du BI (jeu_ocr) : jeux/ocr_fl/LSNN/images/<id>.png et lignes.csv (id, cle, champ, texte, bloc,
lot, source, zone_gabarit, largeur, hauteur, document=FL). Puis scripts/fl/assembler_jeu_fl.py : jeux/ocr_fl/lignes.csv
et le jeu commun BI + FL jeux/ocr/lignes_bi_fl.csv, avec les memes parties (LS1-10 / LS11 / LS12).
DONNEES REELLES : tout reste sur LS3 (bucket et MLflow de LS3), jamais sur le poste ni sur GitHub.
"""
from __future__ import annotations

import io
import re
import threading
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .etape import Etape
from .gabarit import Gabarit
from .ingestion import Ingestion

TYPE_IMAGE = {"A": "TABA", "B": "TABB", "C": "TABC", "D": "TABD"}


def caler_sur_traits(im, x0: int, y0: int, x1: int, y1: int, fenetre: int = 14, seuil_noir: int = 170,
                     part: float = 0.75, retrait: int = 2) -> tuple[int, int, int, int, int]:
    """La case (x0, y0, x1, y1, zone du gabarit sans marge) recalee sur les traits imprimes du tableau autour d'elle.

    On cherche, a moins de `fenetre` px de chaque bord prevu, une ligne (ou colonne) de pixels sombres sur au moins
    `part` de la longueur de la case ELARGIE de `fenetre` de chaque cote : c'est un trait du tableau, qui deborde de
    la case ; un trait d'ecriture, lui, reste dans la case et ne remplit jamais une ligne entiere.
    On decoupe alors juste a l'interieur (`retrait` px), et on garde le bord prevu la ou aucun trait n'est trouve.
    -> (x0, y0, x1, y1, nombre de bords cales sur un trait, de 0 a 4). Garde-fou : si la case trouvee est moins
    de deux fois plus petite que prevu, on garde la case prevue (0 bord cale)."""
    import numpy as np

    H, W = im.shape[:2]
    X0, Y0, X1, Y1 = max(0, x0 - fenetre), max(0, y0 - fenetre), min(W, x1 + fenetre), min(H, y1 + fenetre)
    noir = np.asarray(im[Y0:Y1, X0:X1]) < seuil_noir
    cx0, cx1, cy0, cy1 = x0 - X0, x1 - X0, y0 - Y0, y1 - Y0
    if cx1 - cx0 < 8 or cy1 - cy0 < 8:
        return x0, y0, x1, y1, 0
    est_ligne = noir.mean(1) >= part                                # un trait horizontal qui traverse toute la fenetre
    est_colonne = noir.mean(0) >= part                              # un trait vertical qui traverse toute la fenetre

    def trait(profil, prevu, cote):
        idx = np.flatnonzero(profil[max(0, prevu - fenetre):prevu + fenetre + 1]) + max(0, prevu - fenetre)
        if not len(idx):
            return None
        if cote == "debut":                                         # bord haut / gauche : le trait le plus proche, son cote interieur
            proche = idx[np.argmin(abs(idx - prevu))]
            bloc = idx[(idx >= proche) & (idx <= proche + 6)]
            return int(bloc.max()) + 1 + retrait
        proche = idx[np.argmin(abs(idx - prevu))]
        bloc = idx[(idx <= proche) & (idx >= proche - 6)]
        return int(bloc.min()) - retrait

    h, b = trait(est_ligne, cy0, "debut"), trait(est_ligne, cy1, "fin")
    g, d = trait(est_colonne, cx0, "debut"), trait(est_colonne, cx1, "fin")
    n = sum(v is not None for v in (h, b, g, d))
    ny0, ny1 = (cy0 if h is None else h), (cy1 if b is None else b)
    nx0, nx1 = (cx0 if g is None else g), (cx1 if d is None else d)
    if ny1 - ny0 < (cy1 - cy0) / 2 or nx1 - nx0 < (cx1 - cx0) / 2:
        return x0, y0, x1, y1, 0
    return nx0 + X0, ny0 + Y0, nx1 + X0, ny1 + Y0, n


class JeuOcrFL(Etape):
    nom = "jeu_ocr_fl"
    bloquante = False

    def entrees(self) -> list[str]:
        return [self.manifeste_de(Gabarit), self.manifeste_de(Ingestion)]

    def reglages(self) -> dict:
        return {"marge_px": 4, "caler_traits": False, "paralleles": 16, "sortie": "jeux/ocr_fl/LS{lot:02d}",
                **(self.cfg.get("jeu_ocr_fl") or {})}

    @property
    def dossier(self) -> str:
        return self.chemin_sortie(self.reglages()["sortie"])

    def verite(self) -> tuple[dict, dict]:
        """(personne, champ) -> texte attendu ; et les arbitrages FL : (cle, rang, champ) -> valeur ou None (C)."""
        from ..decoupage import stockage
        from ..lecture.verite import POS_CAB, POS_UT, cle, cle_image
        from .controle import Controle
        from .divergences import Divergences

        r = self.cfg["lecture_fl"]["personnes"]
        cols, num = r["colonnes"], int(r["colonne_personne"])
        recu = Controle(self.lot, fs=self.fs, cfg=self.cfg).fiqual_recu()
        if not recu:
            raise SystemExit(f"[jeu_ocr_fl] LS{self.lot:02d} : pas de Fiqual recu")
        vrai = {}
        for x in (l.split("|") for l in stockage.lire_octets(recu).decode("utf-8", "replace").splitlines()):
            if x and x[0] in cols and len(x) > num and x[num].strip().isdigit():
                k = (cle(x[POS_UT], x[POS_CAB]), int(x[num]), x[0])
                for champ in ("NOM", "PRENOM"):
                    c = int(cols[x[0]][champ])
                    vrai[(k, champ)] = x[c].strip() if len(x) > c else ""
        arb = {}
        chemin = self.autre(Divergences).chemin_sortie(self.cfg["divergences"]["sortie"])
        if self.fs.exists(chemin):
            d = pd.read_excel(io.BytesIO(self.fs.cat(chemin)), dtype=str).fillna("")
            d.columns = [re.sub(r"[\s\-]+", "_", c.strip().upper()) for c in d.columns]
            d = d[d.NOM_IMAGE.str.contains(r"_TAB[ABCD]\.\w+$", regex=True) & d.RANG_INDIV.str.strip().str.isdigit()]
            for img, rang, var, att in zip(d.NOM_IMAGE, d.RANG_INDIV, d.VARIABLE.str.strip().str.upper(), d.VALEUR_ATTENDUE.str.strip()):
                if var in ("NOM", "PRENOM", "PRENOMS"):
                    arb[(cle_image(img), int(rang), "PRENOM" if var.startswith("PRENOM") else "NOM")] = att or None
        return vrai, arb

    def executer(self):
        from PIL import Image

        from ..fl import controle as ct
        from ..fl import formulaire
        from ..fl.decoupes import decalee
        from ..lecture.verite import cle_image
        from .ingestion import suffixe

        r = self.reglages()
        g = self.autre(Gabarit)
        m = g.manifeste()
        if not m or m.get("statut") != "ok":
            raise SystemExit(f"[jeu_ocr_fl] LS{self.lot:02d} : lancer d'abord l'etape gabarit")
        import yaml

        gt = yaml.safe_load(self.fs.cat(m["comptes"]["tableaux"]["gabarit"]))
        source = g.reglages().get("formulaire_tableaux", "METRO")
        pages = formulaire.pages(self.fs.cat(g.pdfs()[source]))
        zones = defaultdict(dict)
        for t, v in gt["types"].items():
            for c in v["champs"]:
                if "personne" in c and c["id"].split("_", 1)[1] in ("NOM", "PRENOM"):
                    zones[c["personne"]][c["id"].split("_", 1)[1]] = (t, c["zone"], c["id"])
        vrai, arb = self.verite()
        attendu = defaultdict(list)                                         # cle -> [(personne, champ, texte, source)]
        comptes = {"exclus_C": 0, "vides": 0, "arbitres_B": 0}
        for ((k, p, _), champ), texte in vrai.items():
            source = "A"
            if (k, p, champ) in arb:
                if arb[(k, p, champ)] is None:
                    comptes["exclus_C"] += 1
                    continue
                texte, source = arb[(k, p, champ)], "B"
                comptes["arbitres_B"] += 1
            if not texte:
                comptes["vides"] += 1
                continue
            attendu[k].append((p, champ, texte, source))
        images = defaultdict(dict)
        for z in self.autre(Ingestion).entrees():
            with self.fs.open(z, "rb") as fz, zipfile.ZipFile(fz) as zz:
                for n in zz.namelist():
                    s = suffixe(n)
                    if s in gt["types"]:
                        images[cle_image(n)][s] = (z, n)
        cles = sorted(k for k in attendu if k in images)
        if self.limite:
            cles = cles[: self.limite]
        comptes.update({"feuilles_avec_personnes": len(attendu), "feuilles_sans_images": len(set(attendu) - set(images)),
                        "feuilles_retenues": len(cles)})
        print(f"[jeu_ocr_fl] LS{self.lot:02d} : {len(cles)} feuilles, {sum(len(attendu[k]) for k in cles)} lignes attendues "
              f"(B {comptes['arbitres_B']}, C exclus {comptes['exclus_C']}, vides {comptes['vides']})")
        if self.essai:
            return comptes, {}
        marge, caler = int(r["marge_px"]), bool(r.get("caler_traits"))
        print(f"[jeu_ocr_fl] LS{self.lot:02d} : " + ("cases calees sur les traits du tableau" if caler else f"marge {marge} px"))

        local = threading.local()                                        # un ZipFile par zip et par fil (lu a la demande)

        def faire(k):
            res = []
            ouverts = getattr(local, "zips", None)
            if ouverts is None:
                ouverts = local.zips = {}
            besoin = {zones[p][ch][0] for p, ch, _, _ in attendu[k] if ch in zones.get(p, {})}
            recales = {}
            for t in besoin:
                if t not in images[k]:
                    continue
                z, n = images[k][t]
                if z not in ouverts:
                    ouverts[z] = zipfile.ZipFile(self.fs.open(z, "rb"))
                im = np.asarray(Image.open(io.BytesIO(ouverts[z].read(n))).convert("L"))
                v = gt["types"][t]
                dx, dy, _ = ct.decalage(pages[v["position_formulaire"]["page"] - 1], v["position_formulaire"], im)
                recales[t] = (decalee(im, dx, dy), v["reference"])
            for p, ch, texte, source in attendu[k]:
                if ch not in zones.get(p, {}) or zones[p][ch][0] not in recales:
                    res.append(None)
                    continue
                t, (x, y, w, h), ident_zone = zones[p][ch]
                im, ref = recales[t]
                W, H = ref["largeur"], ref["hauteur"]
                if caler:
                    x0, y0, x1, y1, bords = caler_sur_traits(im, int(x * W), int(y * H), int((x + w) * W), int((y + h) * H))
                else:
                    x0, y0 = max(0, int(x * W) - marge), max(0, int(y * H) - marge)
                    x1, y1 = min(im.shape[1], int((x + w) * W) + marge), min(im.shape[0], int((y + h) * H) + marge)
                    bords = -1
                b = io.BytesIO()
                Image.fromarray(im[y0:y1, x0:x1]).save(b, format="PNG")
                ident = f"LS{self.lot:02d}_FL_{k}_P{p:02d}_{ch}"
                self.ecrire(f"{self.dossier}/images/{ident}.png", b.getvalue())
                res.append({"id": ident, "cle": f"{k}#P{p:02d}", "champ": ch, "texte": texte, "bloc": self.lot,
                            "lot": f"LS{self.lot:02d}", "source": source, "zone_gabarit": ident_zone,
                            "largeur": x1 - x0, "hauteur": y1 - y0, "document": "FL", "bords_cales": bords})
            return res

        lignes, manquees = [], 0
        with ThreadPoolExecutor(int(r["paralleles"])) as ex:
            for i, res in enumerate(ex.map(faire, cles), 1):
                for x in res:
                    if x is None:
                        manquees += 1
                    else:
                        lignes.append(x)
                if i % 200 == 0:
                    print(f"[jeu_ocr_fl]   {i}/{len(cles)} feuilles")
        t = pd.DataFrame(lignes).sort_values("id").reset_index(drop=True) if lignes else pd.DataFrame()
        self.ecrire(f"{self.dossier}/lignes.csv", t.to_csv(index=False).encode())
        par_champ = t.groupby("champ").size().to_dict() if len(t) else {}
        comptes.update({"lignes": len(t), "manquees": manquees, "par_champ": par_champ, "dossier": self.dossier,
                        "source_B": int((t.source == "B").sum()) if len(t) else 0})
        print(f"[jeu_ocr_fl] LS{self.lot:02d} : {len(t)} lignes | par champ {par_champ} | manquees {manquees}")
        return comptes, {"au moins 98 % des lignes attendues decoupees": len(t) >= 0.98 * (len(t) + manquees)}


def assembler_fl(fs, cfg: dict, lots: list[int]) -> pd.DataFrame:
    """Les lignes FL des lots, avec la partie (memes parties que le jeu du BI : jeu_ocr.parties)."""
    parties = {int(l): nom for nom, ls in (cfg.get("jeu_ocr", {}).get("parties") or {}).items() for l in ls}
    morceaux = []
    for lot in lots:
        j = JeuOcrFL(lot, fs=fs, cfg=cfg)
        chemin = f"{j.dossier}/lignes.csv"
        if not fs.exists(chemin):
            print(f"[assembler_fl] LS{lot:02d} : pas encore de jeu FL")
            continue
        t = pd.read_csv(io.BytesIO(fs.cat(chemin)), dtype=str).fillna("")
        if t.empty:
            continue
        t["partie"] = parties.get(lot, "hors_jeu")
        t["image_s3"] = "s3://" + j.dossier + "/images/" + t.id + ".png"
        morceaux.append(t)
    return pd.concat(morceaux, ignore_index=True) if morceaux else pd.DataFrame()

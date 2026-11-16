"""Le jeu d'entrainement OCR (evaluation, pas production) : une image par LIGNE de champ, avec le texte attendu.

Les lignes sont prises DANS LES DECOUPES DE BLOC deja faites (pas de nouvelle lecture des scans, pas de recalage) :
une decoupe de bloc est un morceau de la toile recalee, et les zones des champs du gabarit sont dans les memes
coordonnees ; il suffit d'un changement de repere.

Texte attendu, comme dans l'evaluation : A = Fiqual recu le plus recent ; B = valeur arbitree ; C = exclu.
Sortie, au format du banc HTR (perception/banc_htr.py) :
  jeux/ocr/LSNN/images/<id>.png, jeux/ocr/LSNN/lignes.csv (id, cle, champ, texte, bloc = numero du lot, ...),
  jeux/ocr/LSNN/planche.html (quelques lignes avec leur texte, pour verifier le masque a l'oeil) ;
puis "assembler_ocr --lots 1-12" : jeux/ocr/lignes.csv avec la partie (entrainement / validation / test).
DONNEES REELLES : tout reste sur LS3 (bucket et MLflow de LS3), jamais sur le poste ni sur GitHub.
"""
from __future__ import annotations

import base64
import html
import io
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from .decoupe import Decoupe
from .divergences import Divergences
from .etape import Etape


def boite(zone, marge):
    """[x, y, w, h] normalises + marge -> (x0, y0, x1, y1) normalises, bornes a [0, 1] (comme Recaleur.decouper)."""
    x, y, w, h = zone
    return max(0.0, x - marge), max(0.0, y - marge), min(1.0, x + w + marge), min(1.0, y + h + marge)


def rectangle_dans_bloc(zone_champ, marge_champ, zone_bloc, marge_bloc, largeur, hauteur):
    """Le rectangle (en pixels) du champ dans l'image de la decoupe de son bloc (largeur x hauteur pixels)."""
    bx0, by0, bx1, by1 = boite(zone_bloc, marge_bloc)
    cx0, cy0, cx1, cy1 = boite(zone_champ, marge_champ)
    sx, sy = largeur / (bx1 - bx0), hauteur / (by1 - by0)

    def borne(v, n):
        return int(min(max(round(v), 0), n))

    return (borne((cx0 - bx0) * sx, largeur), borne((cy0 - by0) * sy, hauteur),
            borne((cx1 - bx0) * sx, largeur), borne((cy1 - by0) * sy, hauteur))


class JeuOcr(Etape):
    nom = "jeu_ocr"
    bloquante = False

    def entrees(self) -> list[str]:
        return [self.manifeste_de(Decoupe)]

    @property
    def dossier(self) -> str:
        return self.chemin_sortie(self.reglages().get("sortie", "jeux/ocr/LS{lot:02d}"))

    def champs_du_gabarit(self, gcfg: dict) -> list[dict]:
        """Les champs du gabarit retenus : une seule variable, presente dans jeu_ocr.champs (le premier par variable)."""
        voulus, vus, res = self.reglages()["champs"], set(), []
        for c in gcfg["champs"]:
            v = c.get("variables_formulaire") or []
            if len(v) == 1 and v[0] in voulus and v[0] not in vus:
                vus.add(v[0])
                res.append(c)
        return res

    def executer(self):
        from PIL import Image

        from ..decoupage import gabarit, stockage
        from ..decoupage.campagne import lire_index
        from ..lecture.verite import cle_image, lire_fiqual
        from .controle import Controle
        from .fiqual import colonnes_de

        r = self.reglages()
        dec = self.autre(Decoupe)
        p = dec.parametres()
        gcfg, _ = gabarit.charger(p.gabarits, p.gabarit)
        blocs = {b["id"]: b for b in gcfg["blocs"]}
        marge_def = gcfg.get("marge_defaut", 0.004)
        champs = self.champs_du_gabarit(gcfg)
        variables = r["champs"]                                   # variable du formulaire -> champ du Fiqual
        print(f"[jeu_ocr] LS{self.lot:02d} : champs {[c['variables_formulaire'][0] + '<-' + c['id'] for c in champs]}")

        # la verite : Fiqual recu le plus recent + divergences du lot (extraites si besoin)
        div_etape = self.autre(Divergences)
        if not self.fs.exists(div_etape.chemin_sortie(self.cfg["divergences"]["sortie"])) and not self.essai:
            div_etape.lancer()
        ctrl = self.autre(Controle)
        fichier_recu = ctrl.fiqual_recu()
        if not fichier_recu:
            raise SystemExit(f"[jeu_ocr] LS{self.lot:02d} : pas de Fiqual recu")
        recu = lire_fiqual([fichier_recu], str(self.cfg["fiqual"].get("type_ligne", "3")))
        tout = colonnes_de(self.cfg["fiqual"]["colonnes"])
        col = {v: tout[k]["col"] for v, k in variables.items()}
        divergences = ctrl.divergences({k: tout[k]["col"] for k in variables.values()})

        index = lire_index(p)
        scans = dec.scans(p)
        idx = index[index.scan.isin(scans)].drop_duplicates(["scan", "bloc"], keep="last")
        decoupe_de = {(s, b): d for s, b, d in zip(idx.scan, idx.bloc, idx.decoupe)}

        taches, comptes = [], {"bulletins": len(scans), "absents_du_fiqual": 0, "sans_decoupe": 0,
                               "exclus_C": 0, "vides": 0}
        for scan in scans:
            cle = cle_image(scan)
            if cle not in recu:
                comptes["absents_du_fiqual"] += 1
                continue
            par_bloc = {}
            for c in champs:
                v = c["variables_formulaire"][0]
                k = variables[v]
                if (cle, k) in divergences:
                    texte, source = divergences[(cle, k)], "B"
                    if texte is None:
                        comptes["exclus_C"] += 1
                        continue
                else:
                    ligne = recu[cle]
                    texte, source = (ligne[col[v]] if len(ligne) > col[v] else ""), "A"
                texte = str(texte).strip()
                if not texte and not r.get("garder_vides", False):
                    comptes["vides"] += 1
                    continue
                chemin = decoupe_de.get((scan, c["bloc"]))
                if not chemin:
                    comptes["sans_decoupe"] += 1
                    continue
                par_bloc.setdefault(chemin, []).append((c, v, texte, source))
            for chemin, liste in par_bloc.items():
                taches.append((cle, chemin, liste))
        print(f"[jeu_ocr] {sum(len(t[2]) for t in taches)} lignes a decouper dans {len(taches)} decoupes de bloc")
        if self.essai:
            return {**comptes, "lignes_prevues": sum(len(t[2]) for t in taches)}, {}

        marge_c = float(r.get("marge", 0.0015))

        def faire(t):
            cle, chemin, liste = t
            im = Image.open(io.BytesIO(stockage.lire_octets(chemin))).convert("L")
            res = []
            for c, v, texte, source in liste:
                b = blocs[c["bloc"]]
                x0, y0, x1, y1 = rectangle_dans_bloc(c["zone"], marge_c, b["zone"], b.get("marge", marge_def),
                                                     im.width, im.height)
                if x1 - x0 < 5 or y1 - y0 < 5:
                    res.append(None)
                    continue
                buf = io.BytesIO()
                im.crop((x0, y0, x1, y1)).save(buf, "PNG")
                ident = f"LS{self.lot:02d}_{cle}_{v}"
                self.ecrire(f"{self.dossier}/images/{ident}.png", buf.getvalue())
                res.append({"id": ident, "cle": cle, "champ": v, "texte": texte, "bloc": self.lot, "lot": f"LS{self.lot:02d}",
                            "source": source, "zone_gabarit": c["id"], "largeur": x1 - x0, "hauteur": y1 - y0})
            return res

        lignes, trop_petites = [], 0
        with ThreadPoolExecutor(int(r.get("paralleles", 16))) as ex:
            for res in ex.map(faire, taches):
                for x in res:
                    if x is None:
                        trop_petites += 1
                    else:
                        lignes.append(x)
        t = pd.DataFrame(lignes).sort_values("id").reset_index(drop=True)
        self.ecrire(f"{self.dossier}/lignes.csv", t.to_csv(index=False).encode())
        self.ecrire(f"{self.dossier}/planche.html", self.planche(t).encode())
        par_champ = t.groupby("champ").size().to_dict() if len(t) else {}
        comptes.update({"lignes": len(t), "trop_petites": trop_petites, "par_champ": par_champ,
                        "source_B": int((t.source == "B").sum()) if len(t) else 0, "dossier": self.dossier,
                        "hauteur_mediane_px": float(t.hauteur.median()) if len(t) else 0.0})
        print(f"[jeu_ocr] LS{self.lot:02d} : {len(t)} lignes | par champ {par_champ} | exclus C {comptes['exclus_C']} "
              f"| vides {comptes['vides']} | trop petites {trop_petites}")
        attendues = len(champs) * (len(scans) - comptes["absents_du_fiqual"]) - comptes["exclus_C"] - comptes["vides"]
        return comptes, {"chaque ligne attendue a son image": len(t) == attendues,
                         "aucune ligne trop petite": trop_petites == 0}

    def planche(self, t: pd.DataFrame, par_champ: int = 8) -> str:
        """Quelques lignes de chaque champ avec leur texte : pour verifier a l'oeil que le masque tombe juste."""
        from ..decoupage import stockage

        morceaux = [f"<html><head><meta charset='utf-8'><style>body{{font-family:sans-serif;margin:20px}}"
                    f"td{{border-bottom:1px solid #ddd;padding:4px 10px}}img{{max-width:700px;border:1px solid #ccc}}"
                    f"</style></head><body><h1>Jeu OCR LS{self.lot:02d} : {len(t)} lignes</h1>"
                    "<p>Donnees reelles : cette page reste sur LS3. Si le texte n'est pas dans l'image, "
                    "ou si l'image coupe l'ecriture, le masque du champ est a reprendre.</p>"]
        for champ, g in t.groupby("champ"):
            morceaux.append(f"<h2>{html.escape(champ)} ({len(g)} lignes, zone {html.escape(g.zone_gabarit.iloc[0])})</h2><table>")
            for x in g.head(par_champ).itertuples():
                try:
                    o = stockage.lire_octets(self.s3(f"{self.dossier}/images/{x.id}.png"))
                    img = f"<img src='data:image/png;base64,{base64.b64encode(o).decode()}'>"
                except Exception:  # noqa: BLE001
                    img = "<i>image absente</i>"
                morceaux.append(f"<tr><td><b>{html.escape(str(x.texte))}</b> ({x.source})</td><td>{img}</td></tr>")
            morceaux.append("</table>")
        return "".join(morceaux) + "</body></html>"

    def pieces_mlflow(self) -> dict:
        res = {}
        for f, dest in [("lignes.csv", "detail/lignes.csv"), ("planche.html", "detail/planche.html")]:
            if self.fs.exists(f"{self.dossier}/{f}"):
                res[dest] = self.fs.cat(f"{self.dossier}/{f}")
        return res


def assembler(fs, cfg: dict, lots: list[int], espace: str = "") -> pd.DataFrame:
    """Rassemble les lignes des lots, avec la partie : entrainement / validation / test (jeu_ocr.parties)."""
    parties = {int(l): nom for nom, ls in (cfg.get("jeu_ocr", {}).get("parties") or {}).items() for l in ls}
    morceaux = []
    for lot in lots:
        j = JeuOcr(lot, fs=fs, cfg=cfg, espace=espace)
        chemin = f"{j.dossier}/lignes.csv"
        if not fs.exists(chemin):
            print(f"[assembler_ocr] LS{lot:02d} : pas encore de jeu")
            continue
        t = pd.read_csv(io.BytesIO(fs.cat(chemin)), dtype=str).fillna("")
        t["partie"] = parties.get(lot, "hors_jeu")
        t["image_s3"] = "s3://" + j.dossier + "/images/" + t.id + ".png"
        morceaux.append(t)
    return pd.concat(morceaux, ignore_index=True) if morceaux else pd.DataFrame()

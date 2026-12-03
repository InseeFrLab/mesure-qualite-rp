"""Le gabarit de la feuille de logement : fabrique automatiquement depuis le PDF vierge, puis controle sur un lot.

Les PDF vierges ne sont pas dans le depot : tests sautes s'ils sont absents. Pour les lancer :
  MQRP_FL_PDF=<dossier contenant FL_2026_METRO.pdf et FL_2026_DOM.pdf> pytest tests/test_fl_gabarit.py
Le lot de test est FABRIQUE a partir du formulaire vierge (traits d'encre dessines) : aucune donnee reelle.
"""
import io
import json
import os
import random
import zipfile
from pathlib import Path

import numpy as np
import pytest
import yaml

from mesure_qualite.fl import formulaire, logement, tableaux

DOSSIER = Path(os.environ.get("MQRP_FL_PDF", "tests/donnees/formulaires"))
METRO, DOM = DOSSIER / "FL_2026_METRO.pdf", DOSSIER / "FL_2026_DOM.pdf"
pytestmark = pytest.mark.skipif(not (METRO.exists() and DOM.exists()), reason="PDF vierges FL absents")
REFERENCE = Path(__file__).resolve().parents[1] / "configs" / "gabarits" / "FL_2026_tableaux.yaml"
POS = {"TABA": (681, 212, 2652, 939), "TABB": (682, 1210, 2652, 366), "TABC": (682, 1645, 2652, 291),
       "TABD": (1388, 2003, 1936, 356)}


def positions():
    return {t: {"page": 2, "x": x, "y": y, "largeur": w, "hauteur": h} for t, (x, y, w, h) in POS.items()}


@pytest.mark.parametrize("pdf", [METRO, DOM], ids=["metro", "dom"])
def test_gabarit_automatique_egal_au_gabarit_valide(pdf):
    gab, problemes = tableaux.fabriquer(pdf.read_bytes(), positions())
    assert problemes == []
    assert gab["personnes"] == 16
    ref = yaml.safe_load(REFERENCE.read_text(encoding="utf-8"))
    for t, (_, _, W, H) in POS.items():
        a = {c["id"]: c["zone"] for c in gab["types"][t]["champs"]}
        b = {c["id"]: c["zone"] for c in ref["types"][t]["champs"]}
        assert set(a) == set(b), t
        for k in a:                                        # au plus 3 px d'ecart (rendu PDF different)
            assert all(abs(u - v) * (W if i % 2 == 0 else H) <= 3 for i, (u, v) in enumerate(zip(a[k], b[k]))), k


@pytest.mark.parametrize("pdf,pos,questions,cases", [(METRO, (82, 71, 1668, 2339), 13, 56), (DOM, (84, 80, 1680, 2344), 14, 68)],
                         ids=["metro", "dom"])
def test_gabarit_logement_automatique(pdf, pos, questions, cases):
    x, y, w, h = pos
    gab, problemes = logement.fabriquer(pdf.read_bytes(), {"page": 1, "x": x, "y": y, "largeur": w, "hauteur": h})
    assert problemes == []
    champs = gab["types"]["LOG"]["champs"]
    assert gab["questions"] == questions and len(champs) == cases
    ids = {c["id"] for c in champs}
    assert {"Q01_1", "Q01_6", "Q08_CHIFFRE_4", "Q02_CHIFFRE_1", "Q04_CHIFFRE_2"} <= ids
    if pdf == DOM:                                         # outre-mer : la grille oui/non de Q11 (7 equipements)
        assert {f"Q11_L{i}_{k}" for i in range(1, 8) for k in (1, 2)} <= ids


def lot_fabrique(n=60, graine=1, pdf=None):
    """Un faux lot : les images des tableaux decoupees dans le vierge (decalees), avec des traits d'encre."""
    from PIL import Image, ImageDraw

    rnd = random.Random(graine)
    octets = (pdf or METRO).read_bytes()
    p1, p2 = formulaire.pages(octets)[:2]
    gab, _ = tableaux.fabriquer(octets, positions())
    glog, _ = logement.fabriquer(octets, {"page": 1, "x": 82, "y": 71, "largeur": 1668, "hauteur": 2339})
    fichiers = {}
    for i in range(n):
        inscrits = rnd.choice([1, 1, 2, 2, 2, 3, 4, 5])
        for t, (x, y, w, h) in POS.items():
            dx, dy = rnd.randint(-8, 8), rnd.randint(-4, 4)
            im = Image.fromarray(p2[y + dy:y + dy + h, x + dx:x + dx + w].copy())
            d = ImageDraw.Draw(im)
            for c in gab["types"][t]["champs"]:
                p = c.get("personne")
                if not p or p > inscrits or c["id"].endswith("_ANNEE"):
                    continue
                n_ = c["id"].split("_", 1)[1]
                if n_.startswith(("SEXE", "AUTRE", "CONJOINT", "PARENT", "MERE")) and n_ != ("SEXE_M" if (i + p) % 2 else "SEXE_F"):
                    continue
                zx, zy, zw, zh = c["zone"]
                X0, Y0, X1, Y1 = zx * w - dx, zy * h - dy, (zx + zw) * w - dx, (zy + zh) * h - dy
                d.line([X0 + 5, Y0 + 5, X1 - 5, Y1 - 5], fill=0, width=3)
                d.line([X0 + 5, Y1 - 5, X1 - 5, Y0 + 5], fill=0, width=3)
            b = io.BytesIO()
            im.save(b, format="PNG")
            fichiers[f"F{i:04d}_{t}.png"] = b.getvalue()
        im = Image.fromarray(p1[71:71 + 2339, 82:82 + 1668].copy())      # page logement : une case par question
        d = ImageDraw.Draw(im)
        vus = set()
        for c in glog["types"]["LOG"]["champs"]:
            cle = (c["question"], c.get("ligne", 0))
            if c["genre"] == "case" and cle in vus:
                continue
            vus.add(cle)
            zx, zy, zw, zh = c["zone"]
            X0, Y0, X1, Y1 = zx * 1668, zy * 2339, (zx + zw) * 1668, (zy + zh) * 2339
            d.line([X0 + 5, Y0 + 5, X1 - 5, Y1 - 5], fill=0, width=3)
            d.line([X0 + 5, Y1 - 5, X1 - 5, Y0 + 5], fill=0, width=3)
        b = io.BytesIO()
        im.save(b, format="PNG")
        fichiers[f"F{i:04d}_LOG.png"] = b.getvalue()
    z = io.BytesIO()
    with zipfile.ZipFile(z, "w") as zz:
        for k, v in fichiers.items():
            zz.writestr(f"dossier/{k}", v)
    return z.getvalue()


def test_etape_gabarit_fabrique_verifie_puis_reutilise():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))      # le faux stockage des tests de la chaine
    from test_chaine import FauxStockage

    from mesure_qualite.chaine.gabarit import Gabarit
    from mesure_qualite.chaine.ingestion import Ingestion

    fs = FauxStockage()
    racine = "seau/travail"
    fs.pipe(f"{racine}/ressources/formulaires/FL_2026_METRO.pdf", METRO.read_bytes())
    fs.pipe(f"{racine}/ressources/formulaires/FL_2026_DOM.pdf", DOM.read_bytes())
    fs.pipe(f"{racine}/BIE2612_1.zip", lot_fabrique())
    cfg = {"racine_complete": racine, "resultats": "resultats/LS{lot:02d}", "annee_collecte": 2026,
           "suivi": {"actif": False},                               # un test n'envoie JAMAIS de run a MLflow
           "ingestion": {"motif_zips": "BIE26{lot:02d}", "dossier_zips": "", "dossier_images": "images/LS{lot:02d}"},
           "gabarit": {"formulaires": {"METRO": "ressources/formulaires/FL_{annee}_METRO.pdf",
                                       "DOM": "ressources/formulaires/FL_{annee}_DOM.pdf"},
                       "sortie": "ressources/gabarits", "images_par_type": 40, "seuils": {"inscrits_min": 30},
                       "seuils_logement": {"pages_min": 30}}}
    fs.pipe(Ingestion(12, fs=fs, cfg=cfg).manifeste_chemin, json.dumps({"statut": "ok"}).encode())
    m = Gabarit(12, fs=fs, cfg=cfg).lancer()
    assert m["statut"] == "ok", m["controles"]
    c = m["comptes"]
    assert c["formulaire_logement"] == "METRO"
    assert c["tableaux"]["nouveau"] and c["tableaux"]["personnes"] == 16 and c["tableaux"]["cases"] == 205
    assert c["logement"]["nouveau"] and c["logement"]["questions"] == 13 and c["logement"]["cases"] == 56
    gabs = sorted(k.rsplit("/", 1)[1] for k in fs.f if k.startswith(f"{racine}/ressources/gabarits/"))
    assert [g.split("_")[2] for g in gabs] == ["logement", "logement", "tableaux", "tableaux"], gabs
    m2 = Gabarit(12, fs=fs, cfg=cfg, refaire=True).lancer()          # meme PDF : les gabarits sont reutilises
    assert m2["statut"] == "ok" and not m2["comptes"]["tableaux"]["nouveau"] and not m2["comptes"]["logement"]["nouveau"]


def test_decoupes_une_par_question_et_par_personne_inscrite():
    from PIL import Image

    from mesure_qualite.fl.consignes_fl import champs_personne, champs_question
    from mesure_qualite.fl.decoupes import DecoupeurFL, blocs_questions

    for pdf, pos, n in ((METRO, (82, 71, 1668, 2339), 13), (DOM, (84, 80, 1680, 2344), 14)):
        p = {"page": 1, "x": pos[0], "y": pos[1], "largeur": pos[2], "hauteur": pos[3]}
        assert sorted(blocs_questions(pdf.read_bytes(), p)) == [f"Q{i:02d}" for i in range(1, n + 1)]
    octets = METRO.read_bytes()
    pages = formulaire.pages(octets)
    gt, _ = tableaux.fabriquer(octets, positions())
    p = {"page": 1, "x": 82, "y": 71, "largeur": 1668, "hauteur": 2339}
    gl, _ = logement.fabriquer(octets, p)
    assert champs_personne(gt)["TABA"][:4] == ["NOM", "PRENOM", "SEXE", "ANNEE"]
    assert champs_question(gl)["Q02"] == ["CODE", "ANNEE"] and champs_question(gl)["Q04"] == ["NOMBRE"]
    dec = DecoupeurFL(gt, gl, pages, pages, blocs_questions(octets, p))
    z = zipfile.ZipFile(io.BytesIO(lot_fabrique(n=5)))
    for i in range(5):
        img = {n.split("_")[-1].split(".")[0]: np.asarray(Image.open(io.BytesIO(z.read(n))).convert("L"))
               for n in z.namelist() if n.startswith(f"dossier/F{i:04d}_")}
        r = dec.decouper(img)
        assert [k for k in r if k.startswith("Q")] == [f"Q{j:02d}" for j in range(1, 14)]
        assert all(k == f"P{j + 1:02d}" for j, k in enumerate(x for x in r if x.startswith("P")))   # 1, 2, ... sans trou

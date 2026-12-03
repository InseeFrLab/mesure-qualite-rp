"""Un nouveau formulaire de feuille de logement est pris en compte sans rien ecrire a la main.

- les PDF vierges de l'annee sont decouverts par leur nom (deux, trois ou plus) ;
- les colonnes du Fiqual sont deduites du formulaire : sur 2026, la regle redonne les colonnes relevees a la main ;
- deux formulaires dont la page logement est la meme sont equivalents ;
- une etiquette « F M » rendue en un seul morceau par le PDF est separee.
Les tests qui lisent un PDF sont sautes si les PDF vierges sont absents (MQRP_FL_PDF, comme test_fl_gabarit.py).
Les formulaires 2027 de l'essai : FL_2027_METRO.pdf, FL_2027_AGM.pdf, FL_2027_R.pdf dans le meme dossier.
"""
import json
import os
import sys
from pathlib import Path

import pytest

from mesure_qualite.chaine.lecture_fl import colonnes_du_formulaire, reglages_du_formulaire
from mesure_qualite.fl.formulaire import separer

DOSSIER = Path(os.environ.get("MQRP_FL_PDF", "tests/donnees/formulaires"))
PDF_2026 = {"METRO": DOSSIER / "FL_2026_METRO.pdf", "DOM": DOSSIER / "FL_2026_DOM.pdf"}
PDF_2027 = {n: DOSSIER / f"FL_2027_{n}.pdf" for n in ("METRO", "AGM", "R")}
avec_2026 = pytest.mark.skipif(not all(p.exists() for p in PDF_2026.values()), reason="PDF vierges FL 2026 absents")
avec_2027 = pytest.mark.skipif(not all(p.exists() for p in PDF_2027.values()), reason="PDF vierges FL 2027 absents")
LOG = {"METRO": (82, 71, 1668, 2339), "DOM": (84, 80, 1680, 2344)}

# les colonnes relevees a la main en 2026 (configs/chaine.yaml jusqu'au 03/12/2026) : la reference de la regle
RELEVE_2026 = {
    "METRO": ({"Q01": 17, "Q02": 18, "Q03": 20, "Q05": 22, "Q06": 23, "Q07": 24, "Q09": 26, "Q10": 27, "Q11": 28, "Q12": 29,
               "Q13": 30}, {"Q02": 19, "Q04": 21, "Q08": 25}),
    "DOM": ({"Q01": 18, "Q02": 19, "Q03": 21, "Q05": 23, "Q06": 24, "Q07": 25, "Q09": 27, "Q10": 28, "Q11_L1": 29, "Q11_L2": 30,
             "Q11_L3": 31, "Q11_L4": 32, "Q11_L5": 33, "Q11_L6": 34, "Q11_L7": 35, "Q12": 36, "Q13": 37, "Q14": 38},
            {"Q02": 20, "Q04": 22, "Q08": 26}),
}


def gabarit(champs):
    """Un petit gabarit de page logement : [(question, genre, ligne)]."""
    return {"types": {"LOG": {"champs": [{"id": f"c{i}", "question": q, "genre": g, **({"ligne": l} if l else {})}
                                          for i, (q, g, l) in enumerate(champs)]}}}


def test_colonnes_dans_l_ordre_des_questions():
    g = gabarit([(1, "case", 0), (1, "case", 0), (2, "case", 0), (2, "chiffre", 0), (2, "chiffre", 0), (2, "chiffre", 0),
                 (2, "chiffre", 0), (3, "chiffre", 0), (3, "chiffre", 0), (4, "case", 1), (4, "case", 1), (4, "case", 2), (4, "case", 2)])
    cases, chiffres = colonnes_du_formulaire(g, 17)
    assert cases == {"Q01": 17, "Q02": 18, "Q04_L1": 21, "Q04_L2": 22}
    assert chiffres == {"Q02": 19, "Q03": 20}


def test_reglages_ecrits_gardes_sinon_deduits_du_formulaire():
    g = gabarit([(1, "case", 0), (2, "chiffre", 0), (2, "chiffre", 0)])
    r = {"type_ligne": {"METRO": "1", "defaut": "1"}, "colonnes": {"METRO": {"Q01": 99}}, "premiere_colonne": {"defaut": 17, "X": 40}}

    def interdit():
        raise AssertionError("le gabarit ne doit pas etre lu quand les colonnes sont ecrites")

    ecrit, origine = reglages_du_formulaire(r, "METRO", interdit)
    assert ecrit["colonnes"]["METRO"] == {"Q01": 99} and origine["colonnes"] == "configuration"
    neuf, origine = reglages_du_formulaire(r, "NOUVEAU", lambda: g)
    assert neuf["colonnes"]["NOUVEAU"] == {"Q01": 17} and neuf["colonnes_chiffres"]["NOUVEAU"] == {"Q02": 18}
    assert neuf["type_ligne"]["NOUVEAU"] == "1"
    assert origine == {"formulaire": "NOUVEAU", "type_ligne": "valeur par defaut", "premiere_colonne": "valeur par defaut",
                       "colonnes": "formulaire"}
    assert reglages_du_formulaire(r, "X", lambda: g)[0]["colonnes"]["X"] == {"Q01": 40}
    assert "NOUVEAU" not in r["colonnes"]                              # les reglages d'origine ne sont pas modifies
    with pytest.raises(SystemExit):                                   # rien pour ce formulaire, pas de defaut : arret clair
        reglages_du_formulaire({"type_ligne": {"METRO": "1"}}, "NOUVEAU", lambda: g)


def test_etiquettes_collees_separees():
    def lettre(x, t):
        return ((x, 10.0, x + 5, 18.0), t)

    m_f = [lettre(100, "M"), lettre(140, "F")]                        # « F M » : deux etiquettes devant deux cases
    assert separer(100, 10, 145, 18, m_f) == [(100, 105, "M"), (140, 145, "F")]
    phrase = [lettre(100 + 6 * i, c) for i, c in enumerate("et qui")]
    assert separer(100, 10, 140, 18, phrase) == []                    # des mots voisins : une phrase, pas coupee
    long = [lettre(100 + 6 * i, c) for i, c in enumerate("universitaire")] + [lettre(300 + 6 * i, c) for i, c in enumerate("internat")]
    assert separer(100, 10, 350, 18, long) == []                      # ligne justifiee : de vrais mots, pas des etiquettes


@avec_2026
@pytest.mark.parametrize("forme", ["METRO", "DOM"])
def test_la_regle_redonne_les_colonnes_relevees_a_la_main_en_2026(forme):
    from mesure_qualite.fl import logement

    x, y, w, h = LOG[forme]
    gab, problemes = logement.fabriquer(PDF_2026[forme].read_bytes(), {"page": 1, "x": x, "y": y, "largeur": w, "hauteur": h})
    assert problemes == []
    assert colonnes_du_formulaire(gab, RELEVE_2026[forme][0]["Q01"]) == RELEVE_2026[forme]


@avec_2027
@pytest.mark.parametrize("forme,questions,grille", [("METRO", 14, ("Q13", 6)), ("AGM", 16, ("Q12", 8)), ("R", 16, ("Q12", 8))])
def test_les_formulaires_2027_sont_lus_sans_rien_changer(forme, questions, grille):
    from mesure_qualite.fl import logement, tableaux
    from mesure_qualite.fl.consignes_fl import champs_personne, champs_question
    from mesure_qualite.fl.decoupes import blocs_questions

    octets = PDF_2027[forme].read_bytes()
    p = {"page": 1, "x": 82, "y": 71, "largeur": 1668, "hauteur": 2339}
    gab, problemes = logement.fabriquer(octets, p)
    assert problemes == [] and gab["questions"] == questions
    assert sorted(blocs_questions(octets, p)) == [f"Q{i:02d}" for i in range(1, questions + 1)]
    q, n = grille
    assert champs_question(gab)[q] == [f"L{i}" for i in range(1, n + 1)]
    cases, chiffres = colonnes_du_formulaire(gab, 17)
    colonnes = sorted([*cases.values(), *chiffres.values()])
    assert colonnes == list(range(17, 17 + len(colonnes)))            # une colonne par reponse, sans trou ni doublon
    pos = {"TABA": (681, 212, 2652, 939), "TABB": (682, 1210, 2652, 366), "TABC": (682, 1645, 2652, 291), "TABD": (1388, 2003, 1936, 356)}
    gt, problemes = tableaux.fabriquer(octets, {t: {"page": 2, "x": a, "y": b, "largeur": c, "hauteur": d} for t, (a, b, c, d) in pos.items()})
    assert problemes == [] and gt["personnes"] == 16                  # dont « F M » en un seul morceau (formulaire METRO 2027)
    assert champs_personne(gt)["TABA"] == ["NOM", "PRENOM", "SEXE", "ANNEE", "CONJOINT", "PARENT_1", "PARENT_2", "AUTRE_PARENT"]


@avec_2027
@pytest.mark.parametrize("forme_du_lot,attendus,questions", [("METRO", {"METRO"}, 14), ("AGM", {"AGM", "R"}, 16)])
def test_etape_gabarit_avec_trois_formulaires(forme_du_lot, attendus, questions):
    """Trois PDF deposes pour 2027, decouverts par leur nom ; le lot (fabrique sur le vierge) est reconnu ; AGM et R ont la
    meme page logement : equivalents."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_chaine import FauxStockage
    from test_fl_gabarit import lot_fabrique

    from mesure_qualite.chaine.gabarit import Gabarit
    from mesure_qualite.chaine.ingestion import Ingestion

    fs, racine = FauxStockage(), "seau/travail"
    for n, p in PDF_2027.items():
        fs.pipe(f"{racine}/ressources/formulaires/FL_2027_{n}.pdf", p.read_bytes())
    fs.pipe(f"{racine}/ressources/formulaires/lisez-moi.txt", b"autre fichier, ignore")
    fs.pipe(f"{racine}/BIE2612_1.zip", lot_fabrique(pdf=PDF_2027[forme_du_lot]))
    cfg = {"racine_complete": racine, "resultats": "resultats/LS{lot:02d}", "annee_collecte": 2028,   # pas de PDF 2028 : ceux de 2027
           "suivi": {"actif": False},
           "ingestion": {"motif_zips": "BIE26{lot:02d}", "dossier_zips": "", "dossier_images": "images/LS{lot:02d}"},
           "gabarit": {"formulaires": "ressources/formulaires/FL_{annee}_*.pdf", "sortie": "ressources/gabarits",
                       "images_par_type": 40, "seuils": {"inscrits_min": 30}, "seuils_logement": {"pages_min": 30}}}
    fs.pipe(Ingestion(12, fs=fs, cfg=cfg).manifeste_chemin, json.dumps({"statut": "ok"}).encode())
    g = Gabarit(12, fs=fs, cfg=cfg)
    assert sorted(g.pdfs()) == ["AGM", "METRO", "R"] and g.annee_formulaires() == 2027 and g.source_tableaux() == "METRO"
    m = g.lancer()
    assert m["statut"] == "ok", m["controles"]
    c = m["comptes"]
    assert c["formulaire_logement"] in attendus and c["logement"]["questions"] == questions
    assert set(c["formulaires_equivalents"]) == attendus - {c["formulaire_logement"]}
    assert c["tableaux"]["personnes"] == 16


def reglages_du_depot() -> dict:
    import yaml

    return yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "chaine.yaml").read_text(encoding="utf-8"))["lecture_fl"]


@avec_2026
@pytest.mark.parametrize("forme", ["METRO", "DOM"])
def test_la_configuration_du_depot_donne_les_colonnes_de_2026(forme):
    """Avant / apres : configs/chaine.yaml n'ecrit plus les colonnes question par question ; avec le formulaire 2026,
    les reglages completes sont exactement ceux qui etaient ecrits a la main."""
    from mesure_qualite.fl import logement

    x, y, w, h = LOG[forme]
    gab, _ = logement.fabriquer(PDF_2026[forme].read_bytes(), {"page": 1, "x": x, "y": y, "largeur": w, "hauteur": h})
    r, origine = reglages_du_formulaire(reglages_du_depot(), forme, lambda: gab)
    assert (r["colonnes"][forme], r["colonnes_chiffres"][forme]) == RELEVE_2026[forme]
    assert r["type_ligne"][forme] == {"METRO": "1", "DOM": "2"}[forme]
    assert origine == {"formulaire": forme, "type_ligne": "configuration", "premiere_colonne": "configuration", "colonnes": "formulaire"}


@avec_2027
def test_lignes_fiqual_d_un_formulaire_2027():
    """Un formulaire inconnu de la configuration (AGM 2027, 16 questions) : la ligne du logement est ecrite, chaque
    reponse dans la colonne deduite du formulaire."""
    import pandas as pd

    from mesure_qualite.chaine.fiqual_fl import construire
    from mesure_qualite.fl import logement

    gab, _ = logement.fabriquer(PDF_2027["AGM"].read_bytes(), {"page": 1, "x": 82, "y": 71, "largeur": 1668, "hauteur": 2339})
    r, origine = reglages_du_formulaire(reglages_du_depot(), "AGM", lambda: gab)
    assert origine["colonnes"] == "formulaire" and origine["type_ligne"] == "valeur par defaut"
    cols, chiffres = r["colonnes"]["AGM"], r["colonnes_chiffres"]["AGM"]
    assert cols["Q01"] == 17 and cols["Q12_L8"] == cols["Q12_L1"] + 7 and set(chiffres) == {"Q05", "Q09", "Q13", "Q14"}
    lu = pd.DataFrame([("0001_0000001", "fl_Q01", "CODE", "3"), ("0001_0000001", "fl_Q09", "ANNEE", "2 0 1 9"),
                       ("0001_0000001", "fl_Q12", "L8", "2"), ("0001_0000001", "fl_Q16", "CODE", "1")],
                      columns=["cle", "sujet", "champ", "lu"])
    idx = pd.DataFrame([("0001_0000001", "Q01", "", "x.jpg", "AGM")], columns=["cle", "element", "tableau", "decoupe", "formulaire"])
    lignes, comptes = construire(lu, idx, r, lambda v: v.replace(" ", ""), {}, {}, 1, 2)
    assert comptes == {"1": 1} and len(lignes) == 1
    c = lignes[0].split("|")
    assert c[0] == "1" and c[cols["Q01"]] == "3" and c[chiffres["Q09"]] == "2019" and c[cols["Q12_L8"]] == "2" and c[cols["Q16"]] == "1"
    assert len(c) == cols["Q16"] + 1                                  # la derniere reponse du formulaire est la derniere colonne

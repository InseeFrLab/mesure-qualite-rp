"""La chaine, etapes 2 a 5 : les fonctions pures (aucun acces a S3 ni au service de modeles)."""
import io
import zipfile

from mesure_qualite.chaine.consignes import corriger, dans_liste, distance1, index_suppressions, lire_liste, norm
from mesure_qualite.chaine.controle import fiqual_le_plus_recent, juger, wilson
from mesure_qualite.chaine.etape import Etape
from mesure_qualite.chaine.fiqual import cle_colonne, colonnes_de, formater, ligne, ut_et_numero
from mesure_qualite.chaine.ingestion import Ingestion

CFG = {"racine_complete": "seau/travail", "resultats": "resultats/LS{lot:02d}", "espace": "",
       "ingestion": {"dossier_images": "images/LS{lot:02d}"}}


def test_espace_ne_change_que_les_sorties():
    e = Etape(12, fs=object(), cfg=CFG, espace="simulation")
    assert e.chemin("BIE2612.zip") == "seau/travail/BIE2612.zip"                      # entree : en place
    assert e.chemin_sortie("images/LS{lot:02d}") == "seau/travail/simulation/images/LS12"
    assert e.sortie == "seau/travail/simulation/resultats/LS12/etape"
    assert Etape(12, fs=object(), cfg=CFG).sortie == "seau/travail/resultats/LS12/etape"


def test_ingestion_ignore_la_limite():
    assert Ingestion(12, fs=object(), cfg=CFG, limite=20).limite is None
    assert Etape(12, fs=object(), cfg=CFG, limite=20).limite == 20


def test_ecrire_refuse_hors_racine():
    e = Etape(12, fs=object(), cfg=CFG)
    try:
        e.ecrire("autre/chose.txt", b"x")
    except SystemExit as err:
        assert "refus" in str(err)
    else:
        raise AssertionError


def zip_prenoms():
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("prenoms.csv", "sexe;preusuel;annais;nombre\n1;MARC;2000;50\n1;MARIE-ANNE;2000;5\n2;MARIE;2000;90\n"
                   "1;MARIUS;2000;3\n1;_PRENOMS_RARES;2000;9\n")
    return b.getvalue()


def test_liste_et_regle_prudente():
    mots = lire_liste(zip_prenoms())
    assert {"MARC", "MARIE", "ANNE", "MARIUS"} <= set(mots) and "_PRENOMS_RARES" not in mots
    idx = index_suppressions(mots)
    assert corriger("Marie", mots, idx) == "MARIE"            # deja dans la liste
    assert corriger("MARIEE", mots, idx) == "MARIE"           # un seul voisin : corrige
    assert corriger("MARI", mots, idx) == "MARI"              # MARC et MARIE : deux voisins, garde
    assert corriger("ILLISIBLE", mots, idx) == "ILLISIBLE"
    assert dans_liste("Marie Anne", mots) and not dans_liste("MARI", mots) and not dans_liste("VIDE", mots)
    assert distance1("MARC", "MARS") and not distance1("MARC", "MAXS") and norm(" é l ") == "E L"


def test_ligne_fiqual():
    assert ut_et_numero("s3://b/x/0407_9761_5300000184_BI.jpg") == ("9761", "5300000184")
    c = ligne("9761", "0053", {11: "DUPONT", 12: "JEAN|PAUL"}, nb=15, pos_ut=3, pos_cab=4).split("|")
    assert len(c) == 15 and c[0] == "3" and c[3] == "9761" and c[4] == "0053"
    assert c[11] == "DUPONT" and c[12] == "JEAN PAUL" and c[5] == ""


def test_juger_contre_la_verite():
    recu = {"a": ["3", "DUPONT", "04"], "b": ["3", "MARTIN", "06"], "c": ["3", "DURAND", "02"]}
    produit = {"a": ["3", "dupont", "4"], "b": ["3", "MARTIN", "06"], "c": ["3", "DURANT", "02"]}
    div = {("b", "NOM"): "MARTINE", ("c", "NOM"): None}        # b : arbitre (B) ; c : non arbitre (C, exclu)
    t, s = juger(produit, recu, {"NOM": 1, "DIPL": 2}, div, lambda v: str(v).upper(), {"x": ["NOM", "DIPL"]})
    nom = t[t.champ == "NOM"].iloc[0]
    assert (nom.n, nom.justes, nom.n_A, nom.n_B, nom.n_C) == (2, 1, 1, 1, 1)   # a juste (A), b faux (B)
    dipl = t[t.champ == "DIPL"].iloc[0]
    assert dipl.justes == 3                                                    # 4 et 04 : meme code
    assert s["x"]["n"] == 2 and s["x"]["justes"] == 1


def test_wilson_et_fiqual_recent():
    bas, haut = wilson(90, 100)
    assert 82 < bas < 90 < haut < 95
    f = ["r/20260613_RP_PMQ_FIQUAL2604.txt", "r/20260615_20260613_RP_PMQ_FIQUAL2604.txt", "r/20260623_RP_PMQ_FIQUAL2605.txt"]
    assert fiqual_le_plus_recent(f, "RP_PMQ_FIQUAL2604").endswith("20260615_20260613_RP_PMQ_FIQUAL2604.txt")
    assert fiqual_le_plus_recent(f, "RP_PMQ_FIQUAL2612") is None


def test_colonnes_et_formats():
    c = colonnes_de({"NOM": 11, "naissance.COMMUNE": 19, "adresse_travail.COMMUNE": 64,
                     "DIPL": {"col": 46, "largeur": 2}, "INAT_DETAIL": {"col": 23, "drapeaux": 3},
                     "VARDOMPART": {"col": 56, "codes": {"VARIABLE": 1, "A DOMICILE": 2}}})
    assert cle_colonne(c, "naissance", "COMMUNE") == "naissance.COMMUNE"
    assert cle_colonne(c, "adresse_travail", "COMMUNE") == "adresse_travail.COMMUNE"
    assert cle_colonne(c, "identite", "NOM") == "NOM" and cle_colonne(c, "x", "AUTRE") is None
    assert formater("4", c["DIPL"]) == "04" and formater("VIDE", c["DIPL"]) == "" and formater("ILLISIBLE", c["DIPL"]) == ""
    assert formater("1 3", c["INAT_DETAIL"]) == "101" and formater("VIDE", c["INAT_DETAIL"]) == "000"
    assert formater("à domicile", c["VARDOMPART"]) == "2" and formater("Dupont", c["NOM"]) == "DUPONT"


def test_cases_regles_et_filtres():
    import pandas as pd
    from mesure_qualite.chaine.consignes import appliquer_filtres, appliquer_regles, code_case, modalites
    m = modalites("1 marie, 2 pacse, 3 concubinage ou union libre, 4 veuf, 5 divorce, 6 celibataire ; VIDE si rien n'est coche")
    assert ("1", "MARIE") in m and ("6", "CELIBATAIRE") in m
    assert code_case("1 MARIE", m) == "1" and code_case("Marié", m) == "1" and code_case("CELIBATAIRE", m) == "6"
    assert code_case("VIDE VIDE 3", []) == "3" and code_case("05 07", []) == "07" and code_case("2 5", [], "premier") == "2"
    assert code_case("VIDE", m) == "VIDE" and code_case("ILLISIBLE", m) == "ILLISIBLE"
    oui = modalites("1 si Oui est coche, 2 si Non est coche, VIDE sinon")
    assert code_case("NON", oui) == "2" and code_case("3 NON", []) == "3"
    t = pd.DataFrame({"cle": ["a", "a", "a", "a", "b", "b"], "sujet": ["etudes", "etudes", "naissance_parents", "naissance_parents", "etudes", "etudes"],
                      "champ": ["ETUD", "ILETU", "PNAI_P1", "DPNAI_P1", "ETUD", "ILETU"],
                      "lu": ["2 Non", "2", "France", "35", "1", "2"]})
    champs = {("etudes", "ETUD"): ("entier", "1 si Oui est coche, 2 si Non est coche"), ("etudes", "ILETU"): ("entier", ""),
              ("naissance_parents", "PNAI_P1"): ("lieu", ""), ("naissance_parents", "DPNAI_P1"): ("departement", "")}
    f = {"commune": str.upper, "departement": lambda v: str(v).strip(), "pays": lambda v, d: "" if str(v).upper() == "FRANCE" and d else str(v).upper()}
    r = appliquer_regles(t, champs, {"par_type": {"entier": "code", "lieu": "commune", "departement": "departement"},
                                     "pays": {"PNAI_P1": "DPNAI_P1"}}, f)
    assert list(r.lu) == ["2", "2", "", "35", "1", "2"]
    r, n = appliquer_filtres(r, {"ILETU": {"ETUD": ["1"]}})
    assert n == 1 and list(r.lu) == ["2", "", "", "35", "1", "2"]


def test_ingestion_extrait_seulement_les_bi():
    import io as _io
    import zipfile as _zip
    from mesure_qualite.chaine.ingestion import Ingestion as I

    class FS:
        def __init__(s): s.f = {}
        def pipe(s, c, o): s.f[c] = bytes(o)
        def cat(s, c): return s.f[c]
        def open(s, c, mode="rb"): return _io.BytesIO(s.f[c])
        def exists(s, c): return c in s.f or any(k.startswith(c + "/") for k in s.f)
        def info(s, c): return {"size": len(s.f[c]), "ETag": str(len(s.f[c]))}
        def find(s, c): return sorted(k for k in s.f if k.startswith(c + "/"))
        def ls(s, c): return sorted({c + "/" + k[len(c) + 1:].split("/")[0] for k in s.f if k.startswith(c + "/")})
    fs = FS(); b = _io.BytesIO()
    with _zip.ZipFile(b, "w") as z:
        for n in ["a_BI.jpg", "f_IDE.jpg", "f_ADR.jpg", "f_TABA.jpg", "f_TABB.jpg", "f_TABC.jpg", "f_TABD.jpg", "f_LOG.jpg"]:
            z.writestr(n, b"x")
    fs.pipe("r/BIE2601_1.zip", b.getvalue())
    cfg = {"racine_complete": "r", "resultats": "resultats/LS{lot:02d}", "espace": "",
           "ingestion": {"motif_zips": "BIE26{lot:02d}", "dossier_zips": "", "dossier_images": "images/LS{lot:02d}",
                         "types_logement": ["IDE", "ADR", "TABA", "TABB", "TABC", "TABD", "LOG"], "extraire": ["BI"]}}
    m = I(1, fs=fs, cfg=cfg).lancer()
    assert m["statut"] == "ok" and m["comptes"]["ecrites"] == 1 and m["comptes"]["non_extraites"] == 7
    assert fs.find("r/images/LS01") == ["r/images/LS01/a_BI.jpg"]


def test_genres_d_erreurs_et_liste_des_erreurs():
    from mesure_qualite.chaine.controle import distance, genre_erreur, juger

    assert distance("PELAT", "PELATI") == 1 and distance("", "AB") == 2
    assert genre_erreur("", "X") == "manquant (rien ecrit)" and genre_erreur("X", "") == "en trop (rien attendu)"
    assert genre_erreur("FEDERIC", "FREDERIC") == "proche (1-2 lettres)" and genre_erreur("JEAN", "PAUL") == "different"
    erreurs = []
    p = {"a": ["3", "Dupont"], "b": ["3", "Pelat"]}
    r = {"a": ["3", "DUPONT"], "b": ["3", "PELATI"]}
    juger(p, r, {"NOM": 1}, {}, lambda x: str(x).strip().upper(), erreurs=erreurs)
    assert erreurs == [{"cle": "b", "champ": "NOM", "produit": "Pelat", "attendu": "PELATI", "source": "A",
                        "genre": "proche (1-2 lettres)"}]


def test_mlflow_a_plat_et_vignette():
    import io

    from PIL import Image

    from mesure_qualite.chaine.pages import vignette
    from mesure_qualite.chaine.suivi_mlflow import metriques, nom_mlflow, parametres

    m = metriques({"identite": {"lues": 3, "arret": False, "nom": "x"}, "part": float("nan")})
    assert m == {"identite.lues": 3.0, "identite.arret": 0.0}
    assert parametres({"a": {"b": [1, 2]}}) == {"a.b": "[1, 2]"}
    assert nom_mlflow("Total", "naissance JOUR") == "total_naissance_jour"
    b = io.BytesIO()
    Image.new("RGB", (1500, 300), "white").save(b, "PNG")
    assert vignette(b.getvalue()).startswith("<img src='data:image/jpeg;base64,")
    assert "absente" in vignette(None) and "illisible" in vignette(b"pas une image")


def test_ligne_de_champ_dans_la_decoupe_du_bloc():
    from mesure_qualite.chaine.jeu_ocr import boite, rectangle_dans_bloc

    assert boite([0.5, 0.5, 0.1, 0.1], 0.6) == (0.0, 0.0, 1.0, 1.0)
    # bloc cadre_nom du gabarit BI_2025 (marge 0.004) et sa ligne NOM ; toile 1654 x 4678 px
    bloc, nom = [0.06189, 0.07743, 0.42845, 0.04898], [0.14114, 0.07906, 0.33184, 0.01128]
    W, H = 1654, 4678
    bx0, by0, bx1, by1 = boite(bloc, 0.004)
    l, h = int(bx1 * W) - int(bx0 * W), int(by1 * H) - int(by0 * H)
    x0, y0, x1, y1 = rectangle_dans_bloc(nom, 0.0, bloc, 0.004, l, h)
    assert abs(x0 - (0.14114 - bx0) * W) <= 2 and abs(y0 - (0.07906 - by0) * H) <= 2
    assert abs((x1 - x0) - 0.33184 * W) <= 3 and abs((y1 - y0) - 0.01128 * H) <= 3
    # meme rapport si l'image du bloc a ete reduite de moitie
    x0b, y0b, x1b, y1b = rectangle_dans_bloc(nom, 0.0, bloc, 0.004, l // 2, h // 2)
    assert abs(x0b - x0 / 2) <= 2 and abs(y1b - y1 / 2) <= 2


def test_consignes_cases_pays_vider_si_et_sexe():
    import io
    import zipfile

    import pandas as pd

    from mesure_qualite.chaine.consignes import (appliquer_vider_si, code_case, est_departement, parts_masculines,
                                                  sexe_par_prenom)

    assert code_case("VIDE, VIDE, 2", []) == "2"
    assert code_case("VIDE, VIDE", []) == "VIDE"
    assert code_case("VIDE, VIDE, K", []) == "ILLISIBLE"
    assert est_departement("75") and est_departement("2A") and est_departement("974")
    assert not est_departement("99") and not est_departement("VIDE") and not est_departement("")
    t = pd.DataFrame({"cle": ["a", "a", "b", "b"], "sujet": ["adresse_travail", "lieu_travail"] * 2,
                      "champ": ["COMMUNE", "ILT"] * 2, "lu": ["PARIS", "1", "LYON", "2"]})
    v, n = appliquer_vider_si(t, {"adresse_travail.COMMUNE": {"ILT": ["1"]}})
    assert n == 1 and list(v.lu) == ["", "1", "LYON", "2"]
    v, n = appliquer_vider_si(t[t.champ == "COMMUNE"], {"adresse_travail.COMMUNE": {"ILT": ["1"]}})
    assert n == 0                                         # ILT pas encore lu : on ne vide rien
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("p.csv", "sexe;prenom;periode;valeur\n1;PIERRE;2000;90\n2;PIERRE;2000;1\n2;MARIE;2000;50\n"
                            "1;CAMILLE;2000;5\n2;CAMILLE;2000;5\n")
    parts = parts_masculines(b.getvalue())
    assert parts["PIERRE"] > 0.95 and parts["MARIE"] == 0.0 and parts["CAMILLE"] == 0.5
    s = pd.DataFrame({"cle": list("aabbcc"), "champ": ["SEXE", "PRENOM"] * 3,
                      "lu": ["VIDE", "PIERRE PAUL", "", "MARIE", "", "CAMILLE"]})
    r, n = sexe_par_prenom(s, parts)
    assert n == 2 and list(r.lu)[::2] == ["1", "2", ""]


def test_pays_france_ecrit_garde_pour_les_parents():
    import pandas as pd

    from mesure_qualite.chaine.consignes import appliquer_regles

    t = pd.DataFrame({"cle": ["a"] * 4, "sujet": ["naissance_parents", "naissance_parents", "residence", "residence"],
                      "champ": ["PNAI_P1", "DPNAI_P1", "PRAN", "DRAN"], "lu": ["France", "75", "FRANCE", "75"]})
    champs = {("naissance_parents", "PNAI_P1"): ("lieu", ""), ("naissance_parents", "DPNAI_P1"): ("departement", ""),
              ("residence", "PRAN"): ("lieu", ""), ("residence", "DRAN"): ("departement", "")}
    f = {"commune": str, "departement": str, "pays": lambda v, d: "" if d else str(v).upper()}
    r = appliquer_regles(t, champs, {"pays": {"PNAI_P1": "DPNAI_P1", "PRAN": "DRAN"}, "pays_garder_france": ["PNAI_P1"],
                                     "par_type": {"departement": "departement"}}, f)
    assert list(r.lu) == ["FRANCE", "75", "", "75"]


def test_pieces_mlflow_des_etapes_du_lot():
    from mesure_qualite.chaine.consignes import Consignes
    from mesure_qualite.chaine.fiqual import Fiqual
    from mesure_qualite.chaine.lecture import Lecture
    from mesure_qualite.chaine.suivi_mlflow import ETAPES_DU_LOT, PIECES_CONTROLE

    assert all(hasattr(c, "pieces_mlflow") for c in (Lecture, Consignes, Fiqual))
    assert ETAPES_DU_LOT[-1] == "controle" and "detail/erreurs.html" in PIECES_CONTROLE


def test_lieux_outre_mer_et_pays_dans_la_commune():
    from mesure_qualite.chaine.consignes import cle_lieu, lire_communes, lire_pays, retablir_lieu
    com = lire_communes("DEP|code_dep|code_commune|ncc2\r\n976|976|605|CHICONI\r\n98|976|605|CHICONI\r\n"
                        "974|974|415|SAINT PIERRE\r\n975|975|502|SAINT PIERRE\r\n17|17|306|SAINT PIERRE\r\n"
                        "75|75|056|PARIS\r\n".encode())
    pays = lire_pays("pays\r\nMADAGASCAR\r\nMONACO\r\nCOMORES\r\n".encode())
    assert cle_lieu("St-Pierre") == "SAINT PIERRE" and pays == {"MADAGASCAR", "MONACO", "COMORES"}
    assert retablir_lieu("Chiconi", "", "97", "VIDE", com, pays) == ("Chiconi", "976", "MAYOTTE",
                                                                     ["commune_outre_mer", "pays_outre_mer"])
    assert retablir_lieu("Chiconi", "", "", "", com, pays)[3] == []                  # rien lu : on ne deduit pas
    assert retablir_lieu("Madagascar", "", "", "", com, pays) == ("", "", "MADAGASCAR", ["pays_dans_commune"])
    assert retablir_lieu("Monaco", "", "", "", com, pays)[:3] == ("Monaco", "", "MONACO")
    assert retablir_lieu("X", "974", "974", "", com, pays)[2] == "LA REUNION"
    assert retablir_lieu("Saint Pierre", "", "", "", com, pays)[3] == []              # ambigu : rien ne change
    assert retablir_lieu("Saint Pierre", "", "97", "", com, pays)[3] == []            # 974 et 975 : toujours ambigu
    assert retablir_lieu("Saint Pierre", "", "974", "", com, pays)[3] == []           # departement deja lu : on ne touche pas
    assert retablir_lieu("Paris", "75", "75", "", com, pays)[3] == []                 # metropole : rien
    assert retablir_lieu("Chiconi", "", "97", "COMORES", com, pays)[2] == "COMORES"   # pays ecrit : garde


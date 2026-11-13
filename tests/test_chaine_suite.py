"""La chaine, etapes 2 a 5 : les fonctions pures (aucun acces a S3 ni au service de modeles)."""
import io
import zipfile

from mesure_qualite.chaine.consignes import corriger, dans_liste, distance1, index_suppressions, lire_liste, norm
from mesure_qualite.chaine.controle import comparer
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


def test_comparer():
    recu = {"a": ["3", "", "DUPONT", "JEAN"], "b": ["3", "", "MARTIN", "ANNE"], "c": ["3", "", "X", "Y"]}
    produit = {"a": ["3", "", "dupont", "JEAN"], "b": ["3", "", "MARTIN", "ANNA"]}
    r = comparer(recu, produit, {"NOM": 2, "PRENOM": 3}, lambda v: str(v).upper(), {"identite": ["NOM", "PRENOM"]})
    assert r["communs"] == 2 and r["identiques_NOM_pct"] == 100.0 and r["identiques_PRENOM_pct"] == 50.0
    assert r["identiques_sujet_identite_pct"] == 50.0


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

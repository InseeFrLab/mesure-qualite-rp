"""La regle de lecture des cases de la feuille de logement (sans PDF ni donnees)."""
from mesure_qualite.fl.lecture import lire_case


def test_une_case_nette():
    assert lire_case({"1": 0.20, "2": 0.0, "3": 0.0}) == "1"


def test_coche_legere_lue():
    assert lire_case({"1": 0.0, "2": 0.03, "3": 0.0}) == "2"          # un petit trait : 3 % d'encre


def test_rien_de_coche():
    assert lire_case({"1": 0.0, "2": 0.004, "3": 0.01}) == ""


def test_une_case_bien_plus_encree_que_l_autre():
    assert lire_case({"1": 0.25, "2": 0.05}) == "1"                   # 5 fois plus : l'autre est une salissure


def test_consigne_c9_la_modalite_la_plus_elevee():
    assert lire_case({"1": 0.20, "4": 0.18, "6": 0.0}) == "4"
    assert lire_case({"0": 0.20, "3": 0.15}) == "3"                   # Q12 : "aucune" et "3 ou plus" cochees


def test_genre_des_erreurs_de_nom():
    from mesure_qualite.chaine.lecture_fl import type_erreur

    assert type_erreur("MARTIN", "MARTINE", "") == "1 lettre"
    assert type_erreur("LE GALL", "LEGALL", "") == "espace, tiret ou apostrophe seulement"
    assert type_erreur("MARIE", "MARIE CLAIRE", "") == "un mot en plus ou en moins"
    assert type_erreur("PAUL", "DURAND", "PAUL") == "nom et prenom inverses"
    assert type_erreur("DUPONT", "DURAND", "") == "3 lettres ou plus"


def test_choix_entre_les_deux_lectures_du_nom_et_du_prenom():
    import pandas as pd

    from mesure_qualite.chaine.consignes import norm
    from mesure_qualite.chaine.lecture_fl import ConsignesFL

    class Fs:
        def cat(self, c):
            return b""

    cfg = {"racine_complete": "s/t", "resultats": "r/LS{lot:02d}", "consignes": {"listes": {"PRENOM": "liste.zip"}}}
    e = ConsignesFL(12, fs=Fs(), cfg=cfg)
    t = pd.DataFrame([
        ("f#P01", "fl_TABA", "NOM", "DURANT"), ("f#P01", "fl_identite", "NOM", "DURAND"),       # nom : la decoupe serree
        ("f#P01", "fl_TABA", "PRENOM", "MARIE"), ("f#P01", "fl_identite", "PRENOM", "MARIF"),   # liste : MARIE
        ("f#P02", "fl_TABA", "PRENOM", "JEAM"), ("f#P02", "fl_identite", "PRENOM", "JEAN"),     # liste : JEAN
        ("f#P03", "fl_TABA", "PRENOM", "XYZ"), ("f#P03", "fl_identite", "PRENOM", "XYW"),       # aucune : la ligne
        ("f#P01", "fl_TABA", "SEXE", "2"), ("f", "fl_Q01", "CODE", "1")],
        columns=["cle", "sujet", "champ", "lu"])
    r, choix = e.choisir_identite(t, norm, lambda o: {"MARIE": 100, "JEAN": 200})
    lu = {(k, c): v for k, c, v in zip(r.cle, r.champ, r.lu)}
    assert lu[("f#P01", "NOM")] == "DURAND" and lu[("f#P01", "PRENOM")] == "MARIE"
    assert lu[("f#P02", "PRENOM")] == "JEAN" and lu[("f#P03", "PRENOM")] == "XYZ"
    assert len(r) == 6 and choix == {"prenom_accord": 0, "prenom_par_la_liste": 2, "prenom_ligne": 1}


def test_cas_des_deux_lectures():
    from mesure_qualite.chaine.lecture_fl import CAS_DEUX_LECTURES as C, cas_deux_lectures

    p = lambda v: "" if v.upper() == "VIDE" else v.upper()                    # noqa: E731
    assert cas_deux_lectures("JEAN-MARIE", {"ligne": "JEAN MARIE", "serree": "JEAN-MARIE"}, "JEAN MARIE", p) == C[0]
    assert cas_deux_lectures("PAUL", {"ligne": "PAUL", "serree": "PAULE"}, "PAULE", p) == C[1]
    assert cas_deux_lectures("Hélène", {"ligne": "Hélène", "serree": "HELENE"}, "HELENA", p) == C[2]
    assert cas_deux_lectures("LUC", {"ligne": "LUC", "serree": "LUCA"}, "LUCAS", p) == C[3]
    assert cas_deux_lectures("LUC", {"ligne": "LUC"}, "LUCAS", p) == C[4]

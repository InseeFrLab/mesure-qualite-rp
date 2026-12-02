"""La regle "commune la plus proche dans le departement ecrit" (consignes de saisie, C13)."""
import pandas as pd

from mesure_qualite.chaine.consignes import (
    cle_dep,
    commune_proche,
    communes_par_departement,
    ecart,
    rapprocher_communes,
)

DICO = (b"DEP|code_dep|code_commune|ncc2\n01|01|001|L ABERGEMENT CLEMENCIAT\n57|57|672|THIONVILLE\n57|57|673|THONVILLE\n"
        b"69|69|123|LYON\n69|69|124|LYONS\n98|976|608|DZAOUDZI\n976|976|608|DZAOUDZI\n")
PAR_DEP = communes_par_departement(DICO)


def test_ecart():
    assert ecart("LYON", "LYON", 2) == 0
    assert ecart("LYON", "LION", 2) == 1
    assert ecart("LYON", "LYONS", 2) == 1
    assert ecart("ABC", "XYZ", 2) > 2
    assert ecart("A", "ABCDE", 2) > 2


def test_departement_saisi():
    assert cle_dep("2") == "02" and cle_dep("02") == "02" and cle_dep("976") == "976" and cle_dep(" 2a ") == "2A"
    assert set(PAR_DEP) == {"01", "57", "69", "98", "976"}


def test_une_seule_commune_proche():
    assert commune_proche("THIONVILE", "57", PAR_DEP) == "THIONVILLE"
    assert commune_proche("L ABERGEMENT CLEMENCIA", "1", PAR_DEP) == "L ABERGEMENT CLEMENCIAT"
    assert commune_proche("DZAOUDZY", "976", PAR_DEP) == "DZAOUDZI"


def test_on_ne_change_rien():
    assert commune_proche("LYON", "69", PAR_DEP) is None             # deja une commune du departement
    assert commune_proche("LYONN", "69", PAR_DEP) is None            # LYON et LYONS a la meme distance : ambigu
    assert commune_proche("THIONVI", "57", PAR_DEP, maxi=2) is None  # trop loin
    assert commune_proche("THIONVILE", "", PAR_DEP) is None          # departement vide
    assert commune_proche("THIONVILE", "75", PAR_DEP) is None        # departement absent du dictionnaire
    assert commune_proche("THIONVILE", "99", PAR_DEP) is None        # etranger
    assert commune_proche("DZAOUDZY", "98", PAR_DEP) is None         # C13 : on ne code pas pour 98
    assert commune_proche("", "57", PAR_DEP) is None


def test_sur_un_tableau():
    t = pd.DataFrame([("b1", "naissance", "COMMUNE", "THIONVILE"), ("b1", "naissance", "DEPARTEMENT", "57"),
                      ("b2", "naissance", "COMMUNE", "LYON"), ("b2", "naissance", "DEPARTEMENT", "69"),
                      ("b3", "naissance", "COMMUNE", "THIONVILE"), ("b3", "naissance", "DEPARTEMENT", "")],
                     columns=["cle", "sujet", "champ", "lu"]).assign(corrige=False)
    r, comptes = rapprocher_communes(t, {"naissance": ("COMMUNE", "DEPARTEMENT")}, PAR_DEP, 2)
    assert list(r.lu[r.champ == "COMMUNE"]) == ["THIONVILLE", "LYON", "THIONVILE"]
    assert comptes == {"naissance.COMMUNE": 1}
    assert list(r.corrige[r.champ == "COMMUNE"]) == [True, False, False]
    assert list(t.lu[t.champ == "COMMUNE"]) == ["THIONVILE", "LYON", "THIONVILE"]     # le tableau d'entree n'est pas modifie

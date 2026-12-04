"""Consignes de saisie, « algorithme Mayotte » : le village ecrit est remplace par sa commune (table officielle)."""
import io
import zipfile

import pandas as pd

from mesure_qualite.chaine.consignes import commune_du_village, lignes_ods, table_villages, villages_vers_communes


def classeur(lignes) -> bytes:
    """Un petit classeur .ods : une feuille, les lignes donnees (une case vide = "")."""
    def rangee(cases):
        return "<table:table-row>" + "".join(f"<table:table-cell><text:p>{c}</text:p></table:table-cell>" if c else
                                             "<table:table-cell/>" for c in cases) + "</table:table-row>"
    xml = ('<office:document-content xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" '
           'xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0">'
           '<office:body><office:spreadsheet><table:table table:name="commune">' + "".join(rangee(x) for x in lignes)
           + "</table:table></office:spreadsheet></office:body></office:document-content>")
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("content.xml", xml)
    return b.getvalue()


LIGNES = [["Codification des communes et villages"],
          ["COMMUNE", "Code commune", "Code village", "Libellé village 1", "Libellé village 2 (orthographe 2012) ou abréviations possibles"],
          ["BANDRELE", "603", "001", "Bandrele"], ["", "603", "005", "Mtsamoudou", "M’tsamoudou"],
          ["DZAOUDZI", "608", "001", "Dzaoudzi"], ["", "608", "002", "Labattoir", "Labatoir, L'Abattoir"],
          ["OUANGANI", "614", "003", "Kahani"], ["SADA", "616", "001", "Sada"]]
TABLE = table_villages(lignes_ods(classeur(LIGNES)))


def test_table_lue_dans_le_classeur():
    assert TABLE["LABATTOIR"] == "DZAOUDZI" and TABLE["LABATOIR"] == "DZAOUDZI"       # variantes, commune reportee
    assert TABLE["MTSAMOUDOU"] == "BANDRELE" and TABLE["KAHANI"] == "OUANGANI"       # M'tsamoudou = Mtsamoudou
    assert TABLE["DZAOUDZI"] == "DZAOUDZI" and len(set(TABLE.values())) == 4         # une commune se designe elle-meme


def test_quand_la_regle_s_applique():
    assert commune_du_village("Labattoir", "976", "", TABLE, False) == "DZAOUDZI"     # departement ecrit
    assert commune_du_village("M'TSAMOUDOU", "", "MAYOTTE", TABLE, False) == "BANDRELE"   # pays ecrit
    assert commune_du_village("KAHANI", "", "MAYOTTE FRANCE", TABLE, False) == "OUANGANI"
    assert commune_du_village("KAHANI", "", "", TABLE, False) is None                 # rien d'ecrit, hors unite du territoire
    assert commune_du_village("KAHANI", "", "", TABLE, True) == "OUANGANI"            # rien d'ecrit, unite du territoire
    assert commune_du_village("KAHANI", "VIDE", "vide", TABLE, True) == "OUANGANI"    # « vide » ecrit par le lecteur
    assert commune_du_village("KAHANI", "", "COMORES", TABLE, True) is None           # un autre pays est ecrit
    assert commune_du_village("LABATTOIR", "974", "", TABLE, True) is None            # un autre departement est ecrit
    assert commune_du_village("PARIS", "976", "", TABLE, True) is None                # pas un village de la table
    assert commune_du_village("", "976", "", TABLE, True) is None


def test_village_mal_orthographie():
    assert commune_du_village("KAHANY", "976", "", TABLE, False) == "OUANGANI"        # 1 lettre d'ecart
    assert commune_du_village("LABATWAR", "976", "", TABLE, False) == "DZAOUDZI"      # 2 lettres, nom long
    assert commune_du_village("SAIDA", "976", "", TABLE, False) == "SADA"             # 1 lettre, nom court
    assert commune_du_village("SAIDI", "976", "", TABLE, False) is None               # 2 lettres sur un nom court : refuse
    assert commune_du_village("KAHANY", "976", "", TABLE, False, maxi=0) is None      # tolerance coupee par le reglage


def test_sur_un_tableau():
    def bulletin(cle, commune, dep, pays):
        return [(cle, "naissance", "COMMUNE", commune), (cle, "naissance", "DEPARTEMENT", dep), (cle, "naissance", "PAYS", pays)]

    t = pd.DataFrame(bulletin("9761_1", "Labattoir", "", "") + bulletin("9761_2", "KAHANI", "", "MAYOTTE")
                     + bulletin("7501_3", "KAHANI", "", "") + bulletin("7501_4", "Mtsamoudou", "976", "")
                     + bulletin("9761_5", "DZAOUDZI", "976", "") + bulletin("9762_6", "Labattoir", "", ""), columns=["cle", "sujet", "champ", "lu"]).assign(corrige=False)
    r, comptes = villages_vers_communes(t, {"naissance": ("COMMUNE", "DEPARTEMENT", "PAYS")}, TABLE, {"976"})
    lu = {(c, ch): v for c, ch, v in zip(r.cle, r.champ, r.lu)}
    assert lu[("9761_1", "COMMUNE")] == "DZAOUDZI" and lu[("9761_1", "DEPARTEMENT")] == ""       # rien d'ecrit : departement laisse vide
    assert lu[("9761_2", "COMMUNE")] == "OUANGANI" and lu[("9761_2", "DEPARTEMENT")] == "976"    # Mayotte ecrit : 976 restitue
    assert lu[("7501_3", "COMMUNE")] == "KAHANI"                                                 # autre unite, rien d'ecrit : inchange
    assert lu[("7501_4", "COMMUNE")] == "BANDRELE"                                               # 976 ecrit : partout
    assert lu[("9761_5", "COMMUNE")] == "DZAOUDZI"                                               # deja une commune : inchange
    assert lu[("9762_6", "COMMUNE")] == "DZAOUDZI"                                               # autre unite du meme territoire
    assert comptes == {"naissance.COMMUNE": 4, "naissance.DEPARTEMENT": 1}
    assert list(r.corrige) == [True, False, False, True, False, False, False, False, False, True, False, False, False, False, False, True, False, False]
    assert list(t.lu) != list(r.lu) and t.at[0, "lu"] == "Labattoir"                             # le tableau d'origine n'est pas modifie

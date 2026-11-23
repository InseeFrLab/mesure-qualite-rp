"""Les consignes donnees au lecteur pour la feuille de logement, au meme format que celles du BI (V1).

Deux sortes de decoupes :
  - une question de la page logement : le code de la case cochee (consigne de saisie C9), et les chiffres ecrits ;
  - une ligne de personne d'un tableau A-D (avec l'en-tete des colonnes) : nom, prenom, sexe, annee, liens.
Les champs sont tires du gabarit : rien n'est ecrit a la main pour une question ou un tableau donne.
"""
from __future__ import annotations

import json

REGLES_COMMUNES = """Regles :
- Recopie seulement l'ecriture manuscrite, pas les libelles ni les exemples imprimes.
- En MAJUSCULES, sans accent.
- Ne corrige rien, ne devine pas, ne complete rien de memoire.
- Si une case est vide, mets VIDE. Si c'est ecrit mais illisible, mets ILLISIBLE."""

REGLES_CASES = """Regles pour les cases a cocher (consigne de saisie) :
- Une case est marquee par toute marque intentionnelle : croix, coche, trait, case coloriee.
- Une case seulement biffee (a demi cochee) compte moins qu'une case cochee ; une tache ou une rature n'est pas une reponse.
- Si plusieurs cases sont cochees, donne le code LE PLUS ELEVE parmi les cases cochees.
- Si aucune case n'est marquee, mets VIDE.
- Le code est le PETIT chiffre imprime juste a droite de la case (0, 1, 2...), pas le texte de la reponse."""

AIDE_PERSONNE = {
    "NOM": "le nom ecrit dans la colonne Nom",
    "PRENOM": "le prenom ecrit dans la colonne Prenom",
    "SEXE": "1 si la case M est cochee, 2 si la case F est cochee, VIDE si aucune ou les deux",
    "ANNEE": "l'annee de naissance, 4 chiffres (AAAA)",
    "CONJOINT": "le numero de personne ecrit dans la case du conjoint",
    "PARENT_1": "le 1er numero de personne ecrit dans les cases des parents",
    "PARENT_2": "le 2e numero de personne ecrit dans les cases des parents (apres « et n° »)",
    "MERE_OU_PERE": "le numero de personne ecrit dans la case de la mere ou du pere",
    "AUTRE_PARENT": "1 si la case « plus de la moitie du temps » est cochee, 2 si « la moitie du temps », VIDE sinon",
    "AUTRE_COMMUNE": "1 si la case OUI est cochee, 2 si NON, VIDE sinon",
}
REGROUPES = {"SEXE_M": "SEXE", "SEXE_F": "SEXE", "AUTRE_PARENT_PLUS_MOITIE": "AUTRE_PARENT", "AUTRE_PARENT_MOITIE": "AUTRE_PARENT",
             "AUTRE_COMMUNE_OUI": "AUTRE_COMMUNE", "AUTRE_COMMUNE_NON": "AUTRE_COMMUNE"}


def champs_personne(gab_tableaux: dict) -> dict[str, list[str]]:
    """Tableau (TABA...) -> champs a lire pour une personne de ce tableau, dans l'ordre du formulaire."""
    res = {}
    for t, v in gab_tableaux["types"].items():
        noms = []
        for c in v["champs"]:
            if "personne" not in c:
                continue
            n = c["id"].split("_", 1)[1]
            if n.startswith("ANNEE_"):
                continue
            n = REGROUPES.get(n, n)
            if n in AIDE_PERSONNE and n not in noms:
                noms.append(n)
        ordre = ["NOM", "PRENOM", "SEXE", "ANNEE"]                       # l'identite d'abord, puis les liens
        res[t] = [n for n in ordre if n in noms] + [n for n in noms if n not in ordre]
    return res


def champs_question(gab_logement: dict) -> dict[str, list[str]]:
    """Q01... -> champs : CODE (cases), ANNEE ou NOMBRE (chiffres ecrits), L1..Ln (grille : une ligne par equipement)."""
    res = {}
    for c in gab_logement["types"]["LOG"]["champs"]:
        q = f"Q{c['question']:02d}"
        noms = res.setdefault(q, [])
        if c.get("ligne"):
            n = f"L{c['ligne']}"
        elif c["genre"] == "case":
            n = "CODE"
        else:
            n = "NOMBRE" if sum(1 for x in gab_logement["types"]["LOG"]["champs"]
                                if x["question"] == c["question"] and x["genre"] == "chiffre") <= 2 else "ANNEE"
        if n not in noms:
            noms.append(n)
    return res


def consigne_question(q: str, champs: list[str]) -> str:
    aides = {"CODE": "le code de la case cochee",
             "ANNEE": "l'annee ecrite a la main dans les petites cases (4 chiffres)",
             "NOMBRE": "le nombre ecrit a la main dans les petites cases"}
    liste = "\n".join(f"- {c} : " + (aides[c] if c in aides else f"ligne {c[1:]} du tableau (de haut en bas) : le code de la case cochee sur cette ligne")
                      for c in champs)
    return (f"Cette image montre la question {int(q[1:])} de la feuille de logement du recensement francais : "
            "son titre, les reponses imprimees et leurs cases a cocher, parfois des cases pour ecrire des chiffres.\n\n"
            f"Donne, champ par champ :\n{liste}\n\n{REGLES_CASES}\n\n{REGLES_COMMUNES}\n\n"
            "Attention particuliere :\n- chiffres proches (1/7, 4/9, 0/6, 3/8, 5/6) : regarde-les un par un\n\n"
            f"Reponds uniquement en JSON, avec exactement ces cles : {json.dumps({c: '...' for c in champs})}")


def consigne_personne(champs: list[str]) -> str:
    liste = "\n".join(f"- {c} : {AIDE_PERSONNE[c]}" for c in champs)
    return ("Cette image montre une ligne d'un tableau de la feuille de logement du recensement francais : en haut "
            "l'en-tete des colonnes, en dessous la ligne d'UNE personne (son numero imprime a gauche).\n"
            "Elle contient l'identite de cette personne, ecrite a la main dans les colonnes.\n\n"
            f"Recopie l'ECRITURE MANUSCRITE de cette ligne, champ par champ :\n{liste}\n\n{REGLES_COMMUNES}\n\n"
            "Attention particuliere :\n- ne remplace pas un nom rare par un nom plus courant\n"
            "- chiffres proches (1/7, 4/9, 0/6, 3/8, 5/6) : regarde-les un par un\n"
            "- recopie le nom et le prenom tels qu'ecrits, meme s'ils semblent inverses\n"
            "- Si le texte deborde d'une case a l'autre, rattache chaque morceau a sa colonne.\n\n"
            f"Reponds uniquement en JSON, avec exactement ces cles : {json.dumps({c: '...' for c in champs})}")


def consigne_identite() -> str:
    """La consigne du nom et du prenom d'une personne (decoupe serree, comme le cadre du nom du BI)."""
    return ("Cette image montre une ligne d'un tableau de la feuille de logement du recensement francais : en haut "
            "l'en-tete des colonnes (Numero de la personne, Nom, Prenom), en dessous la ligne d'UNE personne.\n"
            "Elle contient le nom et le prenom de cette personne, ecrits a la main.\n\n"
            "Recopie l'ECRITURE MANUSCRITE, champ par champ :\n- NOM : le nom ecrit dans la colonne Nom\n"
            "- PRENOM : le prenom ecrit dans la colonne Prenom\n\n"
            f"{REGLES_COMMUNES}\n\nAttention particuliere :\n- ne remplace pas un nom rare par un nom plus courant\n"
            "- recopie lettre par lettre, sans rien abreger, avec les espaces, tirets et apostrophes tels qu'ecrits\n"
            "- recopie le nom et le prenom tels qu'ecrits, meme s'ils semblent inverses\n"
            "- Si le texte deborde d'une case a l'autre, rattache chaque morceau a sa colonne.\n\n"
            'Reponds uniquement en JSON, avec exactement ces cles : {"NOM": "...", "PRENOM": "..."}')

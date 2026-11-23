"""Fabrique automatiquement le gabarit des tableaux A a D (les personnes 1 a 16) a partir du PDF vierge.

1. Dans chaque image du scanner (TABA ... TABD), placee sur le formulaire, on cherche les cases blanches.
2. On nomme chaque case en lisant le texte imprime autour (pas de liste ecrite a la main) :
   - le numero de la personne : le grand numero imprime a gauche de la ligne ;
   - la colonne : l'en-tete au-dessus ("Nom", "Prenom"), l'etiquette a gauche ("M", "F", "OUI", "NON"),
     l'etiquette a droite ("1", "2"), la phrase a gauche ("conjoint", "parents", "mere ou le pere"...) ;
   - les 4 cases sans etiquette entre le sexe et la suite : l'annee (AAAA).
3. On verifie la structure : chaque personne a NOM, PRENOM, SEXE_M, SEXE_F, ANNEE_1-4, et chaque nom est unique.
Si le formulaire change de place ou de taille, rien n'est a changer ; si ses libelles changent, une regle est a adapter.
"""
from __future__ import annotations

import re
import unicodedata

from .formulaire import Mot, boites, lignes, mots, pages

TYPES = ("TABA", "TABB", "TABC", "TABD")
OBLIGATOIRES = ("NOM", "PRENOM", "SEXE_M", "SEXE_F", "ANNEE_1", "ANNEE_2", "ANNEE_3", "ANNEE_4")


def simple(t: str) -> str:
    t = unicodedata.normalize("NFKD", t.replace("°", "o")).encode("ascii", "ignore").decode().lower()   # "n°" -> "no"
    return re.sub(r"\s+", " ", t).strip()


def meme_ligne(m: Mot, yc: float, tol: float = 20) -> bool:
    return abs(m.yc - yc) <= tol


def nommer_ligne(cases: list[tuple], ms: list[Mot], entetes: list[Mot]) -> tuple[int | None, list[str | None]]:
    """Le numero de la personne et le nom de chaque case d'une ligne (cases en coordonnees de page)."""
    haut = min(c[1] for c in cases)
    bas = max(c[1] + c[3] for c in cases)
    yc_ligne = (haut + bas) / 2
    gauche = min(c[0] for c in cases)
    numeros = [m for m in ms if m.texte.isdigit() and m.h >= 26 and m.x < gauche and haut - 25 <= m.yc <= bas + 25]
    personne = int(min(numeros, key=lambda m: abs(m.yc - yc_ligne)).texte) if numeros else None

    noms: list[str | None] = []
    parents = 0
    bord = 0                                                     # bord droit de la case precedente : debut de la cellule
    for (x, y, w, h) in cases:
        yc = y + h / 2
        a_gauche = [m for m in ms if meme_ligne(m, yc) and 0 <= x - (m.x + m.w) <= 60]
        a_droite = [m for m in ms if meme_ligne(m, yc, 25) and 0 <= m.x - (x + w) <= 40]
        etiquette = simple(max(a_gauche, key=lambda m: m.x).texte) if a_gauche else ""
        nom = None
        if etiquette in ("m", "f"):
            nom = f"SEXE_{etiquette.upper()}"
        elif etiquette in ("oui", "non"):
            nom = f"AUTRE_COMMUNE_{etiquette.upper()}"
        elif re.search(r"(^|\s)no$", etiquette):                 # "personne n°", "personnes n°", "et n°"
            cellule = " ".join(simple(m.texte) for m in ms
                               if max(bord, x - 700) <= m.x < x and yc - 75 <= m.yc <= yc + 15)
            if parents and etiquette in ("no", "et no"):           # "... et n°" : le second parent de la meme cellule
                parents += 1
                nom = f"PARENT_{parents}"
            elif "conjoint" in cellule:
                nom = "CONJOINT"
            elif "mere ou le pere" in cellule:
                nom = "MERE_OU_PERE"
            elif "parents" in cellule:
                parents += 1
                nom = f"PARENT_{parents}"
        elif a_droite and simple(min(a_droite, key=lambda m: m.x).texte) in ("1", "2"):
            nom = {"1": "AUTRE_PARENT_PLUS_MOITIE", "2": "AUTRE_PARENT_MOITIE"}[simple(min(a_droite, key=lambda m: m.x).texte)]
        elif w > 150:                                            # case de texte : l'en-tete de la colonne au-dessus
            dessus = [simple(m.texte) for m in entetes if m.x < x + w and m.x + m.w > x and m.y < y]
            if any(t.startswith("prenom") for t in dessus):
                nom = "PRENOM"
            elif any(t == "nom" for t in dessus):
                nom = "NOM"
        noms.append(nom)
        bord = x + w

    # l'annee : les cases de chiffre sans etiquette, juste apres la case F, dans l'ordre
    if "SEXE_F" in noms:
        i = noms.index("SEXE_F") + 1
        k = 0
        while i < len(noms) and noms[i] is None and cases[i][2] < 60 and k < 4:
            k += 1
            noms[i] = f"ANNEE_{k}"
            i += 1
    return personne, noms


def fabriquer(octets: bytes, positions: dict[str, dict], dpi: int = 200) -> tuple[dict, list[str]]:
    """Le gabarit des tableaux et la liste des problemes (vide si tout va bien).

    positions : pour chaque type d'image, sa place sur le formulaire {page, x, y, largeur, hauteur}.
    """
    pgs = pages(octets, dpi)
    textes = {}
    gab = {"description": "Feuille de logement : tableaux A a D (personnes 1 a 16), fabrique automatiquement depuis le "
                          "PDF vierge. Zones [x, y, largeur, hauteur] en fraction de l'image du type (decoupe du scanner).",
           "dpi": dpi, "marge_defaut": 0.004, "types": {}}
    problemes = []
    for t in TYPES:
        p = positions.get(t)
        if not p:
            problemes.append(f"{t} : place sur le formulaire inconnue")
            continue
        X, Y, W, H = p["x"], p["y"], p["largeur"], p["hauteur"]
        if p["page"] not in textes:
            textes[p["page"]] = mots(octets, p["page"], dpi)
        tous = textes[p["page"]]
        ms = [m for m in tous if X - 150 <= m.xc <= X + W + 20 and Y - 20 <= m.yc <= Y + H + 20]   # le numero de la personne est parfois hors de l'image
        image = pgs[p["page"] - 1][Y:Y + H, X:X + W]
        rangs = lignes(boites(image))
        if not rangs:
            problemes.append(f"{t} : aucune case trouvee")
            continue
        premier = min(c[1] for c in rangs[0]) + Y
        entetes = [m for m in ms if m.y < premier]
        champs = []
        for rang in rangs:
            cases = [(x + X, y + Y, w, h) for (x, y, w, h) in rang]
            texte_ligne = " ".join(simple(m.texte) for m in ms if meme_ligne(m, sum(c[1] + c[3] / 2 for c in cases) / len(cases), 30))
            if "supplementaires" in texte_ligne:
                for i, (x, y, w, h) in enumerate(rang, 1):
                    champs.append({"id": f"NB_PERSONNES_SUPPLEMENTAIRES_{i}", "zone": zone(x, y, w, h, W, H), "genre": "chiffre"})
                continue
            personne, noms = nommer_ligne(cases, ms, entetes)
            if personne is None:
                problemes.append(f"{t} : une ligne sans numero de personne (y={cases[0][1]})")
                continue
            manquants = [n for n in OBLIGATOIRES if n not in noms]
            if manquants:
                problemes.append(f"{t} personne {personne} : cases non trouvees {manquants}")
            inconnues = sum(n is None for n in noms)
            if inconnues:
                problemes.append(f"{t} personne {personne} : {inconnues} case(s) sans nom")
            annee = []
            for n, (x, y, w, h) in zip(noms, rang):
                if n is None:
                    continue
                champs.append({"id": f"P{personne:02d}_{n}", "personne": personne, "zone": zone(x, y, w, h, W, H),
                               "genre": genre(n)})
                if n.startswith("ANNEE_"):
                    annee.append((x, y, w, h))
            if len(annee) == 4:
                x0, y0 = annee[0][0], min(a[1] for a in annee)
                champs.append({"id": f"P{personne:02d}_ANNEE", "personne": personne, "genre": "nombre",
                               "zone": zone(x0, y0, annee[-1][0] + annee[-1][2] - x0, max(a[3] for a in annee), W, H)})
        ids = [c["id"] for c in champs]
        doublons = sorted({i for i in ids if ids.count(i) > 1})
        if doublons:
            problemes.append(f"{t} : noms en double {doublons}")
        gab["types"][t] = {"reference": {"largeur": W, "hauteur": H},
                           "position_formulaire": {"page": p["page"], "x": X, "y": Y}, "champs": champs}
    personnes = sorted({c["personne"] for v in gab["types"].values() for c in v["champs"] if "personne" in c})
    if personnes != list(range(1, len(personnes) + 1)):
        problemes.append(f"personnes non consecutives : {personnes}")
    gab["personnes"] = len(personnes)
    return gab, problemes


def zone(x, y, w, h, W, H) -> list[float]:
    return [round(x / W, 5), round(y / H, 5), round(w / W, 5), round(h / H, 5)]


def genre(n: str) -> str:
    if n in ("NOM", "PRENOM"):
        return "texte"
    if n.startswith(("SEXE", "AUTRE")):
        return "case"
    if n.startswith("ANNEE"):
        return "chiffre"
    return "nombre"

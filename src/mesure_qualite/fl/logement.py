"""Fabrique automatiquement le gabarit de la page logement (Q1 a Q13) a partir du PDF vierge (metropole ou outre-mer).

Comme pour les tableaux, rien n'est ecrit a la main :
  - la question : le numero imprime en tete de chaque question (1 a 13), dans sa colonne (gauche ou droite) ;
    une case appartient a la derniere question au-dessus d'elle dans sa colonne ;
  - la reponse : le petit code imprime a droite de la case (0, 1, 2...) -> Q01_1, Q01_2... ;
  - les cases de chiffres (annee, nombre de pieces), sans code -> Q08_CHIFFRE_1... dans l'ordre ;
  - une grille (meme code sur plusieurs lignes, ex. outre-mer Q11 oui/non par equipement) -> Q11_L1_1, Q11_L1_2...
On verifie : 13 questions, chaque case nommee, pas de code en double dans une question.
"""
from __future__ import annotations

from .formulaire import Mot, boites, mots, pages
from .tableaux import simple, zone

TYPE = "LOG"


def numeros_de_question(ms: list[Mot]) -> list[Mot]:
    """Les numeros de question : chiffres de taille moyenne, en bord de colonne, suivis du titre sur la meme ligne."""
    cand = [m for m in ms if m.texte.isdigit() and 18 <= m.h <= 24]
    res = []
    for m in cand:
        titre = [t for t in ms if t is not m and abs(t.yc - m.yc) <= 12 and 0 <= t.x - (m.x + m.w) <= 45 and len(t.texte) > 3]
        if titre:
            res.append(m)
    # en bord de colonne seulement : un "1" ou "2" de reponse (ex. "1 voiture") est plus a droite dans la colonne
    return [m for m in res if m.x <= min(q.x for q in res if q.x // 300 == m.x // 300) + 15]


def fabriquer(octets: bytes, position: dict, dpi: int = 200) -> tuple[dict, list[str]]:
    """Le gabarit de la page logement et la liste des problemes. position : {page, x, y, largeur, hauteur}."""
    X, Y, W, H, n = position["x"], position["y"], position["largeur"], position["hauteur"], position["page"]
    image = pages(octets, dpi)[n - 1][Y:Y + H, X:X + W]
    ms = [m for m in mots(octets, n, dpi) if X <= m.xc <= X + W and Y <= m.yc <= Y + H]
    qs = numeros_de_question(ms)
    problemes = []
    numeros = sorted(int(q.texte) for q in qs)
    if numeros != list(range(1, len(numeros) + 1)) or not numeros:
        problemes.append(f"numeros de question inattendus : {numeros}")
    colonnes = sorted({q.x // 100 for q in qs})                 # bord gauche de chaque colonne (a 100 px pres)
    bords = [min(q.x for q in qs if q.x // 100 == c) for c in colonnes]

    def question(x, y):
        col = max((b for b in bords if b <= x), default=None)
        if col is None:
            return None
        dessus = [q for q in qs if abs(q.x - col) < 100 and q.y <= y + 10]
        return int(max(dessus, key=lambda q: q.y).texte) if dessus else None

    par_question: dict[int, list] = {}
    for (bx, by, bw, bh) in boites(image):
        x, y = bx + X, by + Y
        q = question(x, y)
        if q is None:
            problemes.append(f"case sans question (x={x}, y={y})")
            continue
        code = [m for m in ms if abs(m.yc - (y + bh / 2)) <= 20 and 0 <= m.x - (x + bw) <= 30 and simple(m.texte).isdigit() and m.h <= 14]
        par_question.setdefault(q, []).append((bx, by, bw, bh, simple(min(code, key=lambda m: m.x).texte) if code else None))

    champs = []
    for q in sorted(par_question):
        cases = sorted(par_question[q], key=lambda c: (c[1] // 20, c[0]))
        codes = [c[4] for c in cases if c[4] is not None]
        grille = len(codes) != len(set(codes))       # ex. outre-mer Q11 : une ligne par equipement, oui (1) / non (2)
        rang = 0
        dernier_y = None
        chiffres = sorted((c for c in cases if c[4] is None), key=lambda c: c[0])
        for c in cases:
            if c[4] is None:
                continue
            if grille:
                if dernier_y is None or abs(c[1] - dernier_y) > 15:
                    rang, dernier_y = rang + 1, c[1]
                ident = f"Q{q:02d}_L{rang}_{c[4]}"
            else:
                ident = f"Q{q:02d}_{c[4]}"
            champs.append({"id": ident, "question": q, "zone": zone(*c[:4], W, H), "genre": "case",
                           **({"ligne": rang} if grille else {})})
        for i, c in enumerate(chiffres, 1):
            champs.append({"id": f"Q{q:02d}_CHIFFRE_{i}", "question": q, "zone": zone(*c[:4], W, H), "genre": "chiffre"})
    ids = [c["id"] for c in champs]
    doublons = sorted({i for i in ids if ids.count(i) > 1})
    if doublons:
        problemes.append(f"noms en double : {doublons}")
    manquantes = [q for q in numeros if q not in par_question]
    if manquantes:
        problemes.append(f"questions sans case : {manquantes}")
    gab = {"description": "Feuille de logement : page logement (Q1 a Q13), fabriquee automatiquement depuis le PDF vierge. "
                          "Zones [x, y, largeur, hauteur] en fraction de l'image LOG.",
           "dpi": dpi, "marge_defaut": 0.004, "questions": len(par_question),
           "types": {TYPE: {"reference": {"largeur": W, "hauteur": H},
                            "position_formulaire": {"page": n, "x": X, "y": Y}, "champs": champs}}}
    return gab, problemes

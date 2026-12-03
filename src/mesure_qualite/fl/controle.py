"""Controle automatique d'un gabarit des tableaux sur les vraies images d'un lot : mesure l'encre dans chaque case.

Chaque image est recalee sur le formulaire vierge (decalage global), puis chaque case est recalee seule (+/- 6 px) ;
on ne compte que l'encre qui n'est pas imprimee sur le vierge. Seuils mesures sur LS12 (novembre 2026) :
case M/F vide : 90e centile 4-5 % d'encre ; cochee : 12-40 %. N'utilise que des taux : rien de personnel ne sort.
"""
from __future__ import annotations

import statistics
from collections import defaultdict

import numpy as np

MARGE = 40                     # recherche du decalage global : +/- 40 px
SEUIL_NOIR, RETRAIT = 128, 2   # pixel d'encre ; bord de case exclu
SEUIL_IMPRIME = 225            # sur le vierge rendu : trait fin 113-183, fond gris 239, case blanche 255
SEUIL_REMPLI = {"texte": 0.01, "chiffre": 0.01, "nombre": 0.01, "case": 0.08}

SEUILS_DEFAUT = {"score_recalage_min": 0.40, "inscrits_min": 50, "inscrits_avec_MF_min": 0.90,
                 "inscrits_avec_annee_min": 0.90, "MF_les_deux_max": 0.05, "vides_MF_max": 0.06,
                 "nom_prenom_accord_min": 0.97, "decroissance_tolerance": 0.03}


def decalage(page: np.ndarray, pos: dict, image: np.ndarray) -> tuple[int, int, float]:
    import cv2

    x, y = pos["x"], pos["y"]
    h, w = image.shape
    x0, y0 = max(0, x - MARGE), max(0, y - MARGE)
    zone = page[y0:min(page.shape[0], y + h + MARGE), x0:min(page.shape[1], x + w + MARGE)]
    if zone.shape[0] < h or zone.shape[1] < w:
        return 0, 0, 0.0
    _, s, _, (bx, by) = cv2.minMaxLoc(cv2.matchTemplate(zone, image, cv2.TM_CCOEFF_NORMED))
    return x - (x0 + bx), y - (y0 + by), float(s)


def vierge_recale(page: np.ndarray, pos: dict, forme: tuple, dx: int, dy: int) -> np.ndarray:
    """Le vierge vu comme l'image : 0 sur le trait imprime (elargi de 2 px), 255 ailleurs."""
    import cv2

    h, w = forme
    x0, y0 = pos["x"] - dx, pos["y"] - dy
    v = np.full((h, w), 255, np.uint8)
    a, b = max(0, -y0), max(0, -x0)
    morceau = page[max(0, y0):y0 + h, max(0, x0):x0 + w]
    v[a:a + morceau.shape[0], b:b + morceau.shape[1]] = morceau
    imprime = (v < SEUIL_IMPRIME).astype(np.uint8)
    return np.where(cv2.dilate(imprime, np.ones((5, 5), np.uint8)) > 0, 0, 255).astype(np.uint8)


def recaler_case(image, vierge, x0, y0, x1, y1, r: int = 6) -> tuple[int, int]:
    import cv2

    m = 4
    if x0 - m - r < 0 or y0 - m - r < 0 or x1 + m + r > image.shape[1] or y1 + m + r > image.shape[0]:
        return 0, 0
    modele = (vierge[y0 - m:y1 + m, x0 - m:x1 + m] == 0).astype(np.float32)
    if modele.sum() == 0:
        return 0, 0
    zone = (image[y0 - m - r:y1 + m + r, x0 - m - r:x1 + m + r] < SEUIL_NOIR).astype(np.float32)
    _, _, _, (bx, by) = cv2.minMaxLoc(cv2.matchTemplate(zone, modele, cv2.TM_CCORR))
    return bx - r, by - r


def encre(image, vierge, zone, ref, dx, dy) -> float:
    W, H = ref["largeur"], ref["hauteur"]
    x, y, w, h = zone
    X0, Y0, X1, Y1 = int(x * W) + dx, int(y * H) + dy, int((x + w) * W) + dx, int((y + h) * H) + dy
    lx, ly = recaler_case(image, vierge, X0, Y0, X1, Y1)
    x0, y0 = max(0, X0 + RETRAIT), max(0, Y0 + RETRAIT)
    x1, y1 = min(image.shape[1], X1 - RETRAIT), min(image.shape[0], Y1 - RETRAIT)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    im, vi = image[y0 + ly:y1 + ly, x0 + lx:x1 + lx], vierge[y0:y1, x0:x1]
    if im.shape != vi.shape:
        return 0.0
    return float(((im < SEUIL_NOIR) & (vi > 0)).mean())


def mesurer(gabarit: dict, pages_vierges: dict[int, np.ndarray], images: dict[str, list[np.ndarray]]) -> dict:
    """Mesures agregees : recalage par type, et par personne les taux de remplissage. Que des nombres."""
    recalage, pp = {}, defaultdict(lambda: defaultdict(list))
    for t, v in gabarit["types"].items():
        ims = images.get(t, [])
        if not ims:
            continue
        page, pos = pages_vierges[v["position_formulaire"]["page"]], v["position_formulaire"]
        dec = [decalage(page, pos, im) for im in ims]
        recalage[t] = {"images": len(ims), "dx_median": statistics.median(d[0] for d in dec),
                       "dy_median": statistics.median(d[1] for d in dec), "score_median": round(statistics.median(d[2] for d in dec), 3)}
        champs = defaultdict(dict)
        for c in v["champs"]:
            if "personne" in c:
                champs[c["personne"]][c["id"].split("_", 1)[1]] = (c["zone"], c["genre"])
        for im, (dx, dy, _) in zip(ims, dec):
            vi = vierge_recale(page, pos, im.shape, dx, dy)
            for p, zs in champs.items():
                e = {k: encre(im, vi, z, v["reference"], dx, dy) for k, (z, _) in zs.items()}
                r = {k: e[k] > SEUIL_REMPLI[g] for k, (_, g) in zs.items()}
                m = pp[p]
                m["nom"].append(r["NOM"])
                m["prenom"].append(r["PRENOM"])
                m["accord_nom_prenom"].append(r["NOM"] == r["PRENOM"])
                if r["NOM"] or r["PRENOM"]:
                    m["inscrit_avec_MF"].append(r["SEXE_M"] != r["SEXE_F"])
                    m["inscrit_MF_les_deux"].append(r["SEXE_M"] and r["SEXE_F"])
                    m["inscrit_avec_annee"].append(r["ANNEE"])
                else:
                    m["vide_MF"].append(r["SEXE_M"] or r["SEXE_F"])
    personnes = {p: {k: round(sum(x) / len(x), 4) if x else None for k, x in m.items()} | {"inscrits": len(m["inscrit_avec_MF"])}
                 for p, m in sorted(pp.items())}
    tous = defaultdict(list)
    for m in pp.values():
        for k, x in m.items():
            tous[k] += x
    total = {k: round(sum(x) / len(x), 4) if x else None for k, x in tous.items()} | {"inscrits": len(tous["inscrit_avec_MF"])}
    return {"recalage": recalage, "personnes": personnes, "total": total}


def juger(mes: dict, seuils: dict | None = None) -> dict[str, bool]:
    """Les controles automatiques (True = passe), a partir des mesures et des seuils."""
    s = {**SEUILS_DEFAUT, **(seuils or {})}
    t, rec, pers = mes["total"], mes["recalage"], mes["personnes"]
    noms = [pers[p]["nom"] for p in sorted(pers) if p <= 8 and pers[p]["nom"] is not None]
    decroit = all(b <= a + s["decroissance_tolerance"] for a, b in zip(noms, noms[1:]))
    return {
        f"chaque tableau recale (score median >= {s['score_recalage_min']})":
            bool(rec) and all(r["score_median"] >= s["score_recalage_min"] for r in rec.values()),
        f"au moins {s['inscrits_min']} personnes inscrites mesurees": t["inscrits"] >= s["inscrits_min"],
        f"personnes inscrites avec une seule case M ou F >= {s['inscrits_avec_MF_min']:.0%}":
            (t.get("inscrit_avec_MF") or 0) >= s["inscrits_avec_MF_min"],
        f"personnes inscrites avec une annee >= {s['inscrits_avec_annee_min']:.0%}":
            (t.get("inscrit_avec_annee") or 0) >= s["inscrits_avec_annee_min"],
        f"M et F cochees ensemble <= {s['MF_les_deux_max']:.0%}": (t.get("inscrit_MF_les_deux") or 0) <= s["MF_les_deux_max"],
        f"personnes vides avec M ou F <= {s['vides_MF_max']:.0%}": (t.get("vide_MF") or 0) <= s["vides_MF_max"],
        f"nom et prenom remplis ensemble >= {s['nom_prenom_accord_min']:.0%}": (t.get("accord_nom_prenom") or 0) >= s["nom_prenom_accord_min"],
        "le remplissage baisse de la personne 1 a la personne 8": decroit,
    }


# ---- page logement (Q1 a Q13/14) ------------------------------------------------------------------------------
SEUILS_LOGEMENT = {"score_recalage_min": 0.40, "pages_min": 50, "une_seule_case_min": 0.85,
                   "q1_repondue_min": 0.60, "annee_emmenagement_min": 0.50}


def a_la_taille(image: np.ndarray, ref: dict) -> np.ndarray:
    """La page LOG est un scan entier dont la taille varie un peu (ex. 1668x2339 ou 1680x2344) : remise a la taille du gabarit."""
    import cv2

    W, H = ref["largeur"], ref["hauteur"]
    return image if image.shape == (H, W) else cv2.resize(image, (W, H), interpolation=cv2.INTER_AREA)


def mesurer_logement(gabarit: dict, page_vierge: np.ndarray, images: list[np.ndarray]) -> dict:
    """Par question : part des pages ou elle est repondue, part avec une seule case cochee (parmi les repondues)."""
    v = gabarit["types"]["LOG"]
    pos, ref = v["position_formulaire"], v["reference"]
    groupes = defaultdict(list)                       # (question, ligne) -> champs ; ligne 0 hors grille
    chiffres = defaultdict(list)
    for c in v["champs"]:
        (groupes if c["genre"] == "case" else chiffres)[(c["question"], c.get("ligne", 0))].append(c)
    rep, une, scores, rempli = defaultdict(list), defaultdict(list), [], defaultdict(list)
    for im in images:
        im = a_la_taille(im, ref)
        dx, dy, s = decalage(page_vierge, pos, im)
        scores.append(s)
        vi = vierge_recale(page_vierge, pos, im.shape, dx, dy)
        for g, cs in groupes.items():
            n = sum(encre(im, vi, c["zone"], ref, dx, dy) > SEUIL_REMPLI["case"] for c in cs)
            rep[g].append(n > 0)
            if n:
                une[g].append(n == 1)
        for g, cs in chiffres.items():
            rempli[g].append(any(encre(im, vi, c["zone"], ref, dx, dy) > SEUIL_REMPLI["chiffre"] for c in cs))

    def nom(g):
        return f"Q{g[0]:02d}" + (f"_L{g[1]}" if g[1] else "")

    def taux(x):
        return round(sum(x) / len(x), 4) if x else None
    questions = {nom(g): {"repondue": taux(rep[g]), "une_seule_case": taux(une[g])} for g in sorted(groupes)}
    toutes = [x for g in une for x in une[g]]
    # la question « annee » : 4 cases de chiffres et aucune case a cocher (annee d'emmenagement), ou qu'elle soit numerotee
    avec_cases = {g[0] for g in groupes}
    annees = [nom(g) + "_CHIFFRES" for g, cs in sorted(chiffres.items()) if len(cs) == 4 and g[0] not in avec_cases]
    return {"pages": len(images), "score_median": round(statistics.median(scores), 3) if scores else 0,
            "questions": questions, "chiffres": {nom(g) + "_CHIFFRES": taux(x) for g, x in sorted(rempli.items())},
            "une_seule_case": taux(toutes), "premiere_question": min(questions) if questions else None, "annees": annees}


def juger_logement(mes: dict, seuils: dict | None = None) -> dict[str, bool]:
    s = {**SEUILS_LOGEMENT, **(seuils or {})}
    premiere = mes.get("premiere_question") or "Q01"
    q1 = (mes["questions"].get(premiere) or {}).get("repondue") or 0
    nom_annee, annee = question_annee(mes)
    return {
        f"logement : page recalee (score median >= {s['score_recalage_min']})": mes["score_median"] >= s["score_recalage_min"],
        f"logement : au moins {s['pages_min']} pages mesurees": mes["pages"] >= s["pages_min"],
        f"logement : une seule case cochee par question repondue >= {s['une_seule_case_min']:.0%}":
            (mes["une_seule_case"] or 0) >= s["une_seule_case_min"],
        f"logement : Q{int(premiere[1:])} (type de logement) repondue >= {s['q1_repondue_min']:.0%}": q1 >= s["q1_repondue_min"],
        f"logement : {nom_annee} (annee d'emmenagement) remplie >= {s['annee_emmenagement_min']:.0%}": annee >= s["annee_emmenagement_min"],
    }


def question_annee(mes: dict) -> tuple[str, float]:
    """La question « annee » de la page logement et sa part de pages remplies : ("Q8", 0.93).
    Trouvee par sa forme (4 cases de chiffres, pas de case a cocher), pas par son numero : il change d'une annee a l'autre."""
    noms = mes.get("annees") or [k for k in mes["chiffres"] if k == "Q08_CHIFFRES"]      # mesures anciennes : Q08
    if not noms:
        return "aucune question", 0.0
    k = max(noms, key=lambda n: mes["chiffres"].get(n) or 0)
    return f"Q{int(k[1:3])}", mes["chiffres"].get(k) or 0

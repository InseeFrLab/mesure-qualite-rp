"""Prepare la lecture d'un formulaire a partir de son modele de page (gabarit), sans appeler de modele.

Produit deux fichiers, a partir du seul PDF vierge deja transforme en modele :
  1. --sortie : un BROUILLON de sujets de lecture (un par question) : ce que la consigne dira au lecteur.
  2. --fiche  : une FICHE pour le metier (tableau CSV) : une ligne par reponse attendue, avec la question, le type de
     reponse, les modalites, la variable proposee, et deux colonnes VIDES a remplir par le metier :
     le nom de variable et la position dans le Fiqual. Avec --precedent, la fiche dit aussi, pour chaque question,
     si elle est identique, renumerotee, probablement reformulee, nouvelle ou supprimee par rapport a l'annee d'avant.
Avec --comparer, verifie que chaque sujet ecrit a la main dans configs/lecture.yaml a son equivalent genere.
N'ecrit que des fichiers locaux. Rien dans le bucket, rien dans MLflow.

Usage :
    python generer_sujets.py --gabarit FL_2027.json --precedent FLMETRO_2026.json --document "un extrait de feuille de logement" \
        --sortie sujets_FL_2027.yaml --fiche fiche_FL_2027.csv
    python generer_sujets.py --gabarit BI_2025.json --document "un extrait de bulletin individuel" --type-ligne 3 --comparer configs/lecture.yaml
"""
from __future__ import annotations

import argparse
import csv
import difflib
import json
import re
import unicodedata
from pathlib import Path

import yaml

SEUIL_REFORMULATION = 0.55
SEUIL_MODALITES = 0.5                                    # part des mots de reponse propres a la question qui sont communs


def propre(s) -> str:
    s = re.sub(r"\.{2,}|…+", " ", str(s or ""))
    return re.sub(r"\s+", " ", s).strip(" .•-–:/")


def cle_texte(s) -> str:
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def variables_de(x: dict) -> list[str]:
    v = x.get("variables_formulaire") or []
    return [str(e).upper() for e in v] if isinstance(v, list) else []


def puces(bloc: dict) -> list[str]:
    """Les libelles imprimes apres une puce, dans l'ordre."""
    texte = " ".join(x.strip() for x in str(bloc.get("texte_complet") or "").splitlines())
    return [m for m in (propre(x) for x in texte.split("•")[1:]) if m]


def libelles_par_code(bloc: dict) -> dict[str, str]:
    """Les libelles des cases lus dans le texte de la question : « libelle ......... 3 » -> {"3": "libelle"}."""
    texte = " ".join(x.strip() for x in str(bloc.get("texte_complet") or "").splitlines())
    for debut in (bloc.get("intitule"), bloc.get("consignes")):
        debut = " ".join(str(debut or "").split())
        if debut and texte.startswith(debut):
            texte = texte[len(debut):]
    res = {}
    for lib, code in re.findall(r"(.+?)(?:\.{3,}|…)[\s.…]*(\d{1,2})(?=\s|$)", texte):
        lib = propre(lib.split("•")[-1])
        if lib and code not in res:
            res[code] = lib
    return res


def libelle_court(c: dict) -> str:
    lib = propre(c.get("libelle_gauche"))
    return lib if lib and len(lib.split()) <= 5 and not lib.isdigit() else ""


def meme_ligne(a: dict, b: dict) -> bool:
    za, zb = a.get("zone"), b.get("zone")
    return bool(za and zb) and abs(za[1] - zb[1]) < 0.6 * max(za[3], zb[3])


def groupes_de_cases(cases: list[dict]) -> list[list[dict]]:
    """Une nouvelle liste de cases commence quand le code repart (1, 2, 1, 2 -> deux listes)."""
    groupes, avant = [], None
    for c in cases:
        code = int(c["code"]) if str(c.get("code") or "").isdigit() else None
        if not groupes or (code is not None and avant is not None and code <= avant):
            groupes.append([])
        groupes[-1].append(c)
        avant = code if code is not None else avant
    return groupes


def champs_du_bloc(bloc: dict, champs: list[dict]) -> tuple[dict, list[str]]:
    """Les reponses a lire dans un bloc -> ({nom: {variables, type, aide, _reponse, _modalites}}, remarques)."""
    base = f"Q{str(bloc.get('question') or '').upper()}" if bloc.get("sorte") == "question" else re.sub(r"[^A-Z0-9]+", "_", bloc["id"].upper())
    texte = (propre(bloc.get("intitule")) + " " + propre(bloc.get("consignes"))).lower()
    brouillons, remarques = [], []                       # (nom generique, variables propres, description)
    cases = [c for c in champs if c["type"] == "case"]
    groupes = groupes_de_cases(cases)
    grille = len(groupes) >= 2 and all(len(g) == 2 and [str(c.get("code")) for c in g] == ["1", "2"] and meme_ligne(*g) for g in groupes)
    if grille:                                           # une ligne par item, deux cases cote a cote
        g0, d0 = propre(groupes[0][0].get("colonne")) or "premiere case", propre(groupes[0][1].get("colonne")) or "seconde case"
        pp = [re.sub(r"[\s\d]+$", "", x) for x in puces(bloc)]
        for i, g in enumerate(groupes, 1):
            item = (pp[i - 1] if len(pp) == len(groupes) else "") or propre(g[0].get("rangee")) or propre(g[0].get("libelle_gauche")) or f"ligne {i}"
            brouillons.append((f"{base}_L{i}", variables_de(g[0]) + variables_de(g[1]), {
                "type": "entier", "_reponse": f"{g0} / {d0}", "_modalites": f"1 = {g0} ; 2 = {d0} | ligne {i} : {item}",
                "aide": f"ligne {i} ({item}) : 1 si la case « {g0} » est cochee, 2 si la case « {d0} » est cochee, VIDE si aucune"}))
        remarques.append(f"grille de {len(groupes)} lignes ({g0} / {d0})")
    else:
        sans_court = [c for c in cases if not libelle_court(c)]
        reste = puces(bloc) if len(puces(bloc)) == len(sans_court) else []
        plusieurs = bool(re.search(r"plusieurs r.ponses", texte))
        du_texte = libelles_par_code(bloc) if len(groupes) == 1 else {}
        if not all(str(c.get("code")) in du_texte for c in cases):
            du_texte = {}                                # on ne prend le texte que s'il donne TOUTES les cases
        for i, g in enumerate(groupes, 1):
            libs, flou = [], False
            for k, c in enumerate(g, 1):
                lib = du_texte.get(str(c.get("code"))) or libelle_court(c) or (reste.pop(0) if reste else "")
                if not lib:
                    lib, flou = propre(c.get("libelle_gauche")) or f"case {k}", True
                libs.append(lib)
            if flou:
                remarques.append(f"libelles des cases a relire ({len(g)} cases)")
            liste = " ; ".join(f"{k} = {x}" for k, x in enumerate(libs, 1))
            fin = "si plusieurs cases sont cochees, tous les numeros separes par une virgule" if plusieurs else "une seule reponse"
            nom = base if len(groupes) == 1 else f"{base}_{chr(64 + i)}"
            brouillons.append((nom, [v for c in g for v in variables_de(c)], {
                "type": "texte" if plusieurs else "entier", "_reponse": f"une case parmi {len(g)}" + (" (plusieurs possibles)" if plusieurs else ""),
                "_modalites": liste, "aide": f"le numero de la case cochee (croix ou trait dans la case), VIDE si aucune ; {fin} ; {liste}"}))
    autres = [c for c in champs if c["type"] in ("chiffres", "texte", "ligne")]
    n_chiffres, n_textes = sum(c["type"] == "chiffres" for c in autres), sum(c["type"] != "chiffres" for c in autres)
    i_chiffres = i_textes = 0
    for c in autres:
        if c["type"] == "chiffres":
            i_chiffres += 1
            k = int(c.get("cases") or 0)
            annee = k == 4 and "ann" in texte
            nom = f"{base}_ANNEE" if annee and n_chiffres == 1 else f"{base}_NOMBRE{i_chiffres if n_chiffres > 1 else ''}"
            quoi = "l'annee ecrite, sur 4 chiffres" if annee else f"le nombre ecrit dans les {k} cases (un chiffre par case)" if k else "le nombre ecrit"
            brouillons.append((nom, variables_de(c), {"type": "entier", "_reponse": "annee" if annee else f"nombre ({k} chiffres)" if k else "nombre",
                                                      "_modalites": "", "aide": f"{quoi} ; VIDE si rien n'est ecrit"}))
        else:
            i_textes += 1
            lib = propre(c.get("libelle_gauche")) or propre(c.get("libelle_dessus"))
            brouillons.append((f"{base}_TEXTE{i_textes if n_textes > 1 else ''}", variables_de(c), {
                "type": "texte", "_reponse": "texte ecrit a la main", "_modalites": lib[:80],
                "aide": "le texte ecrit a la main" + (f" ({lib[:60]})" if lib else "") + ", tel qu'il est ecrit ; VIDE si rien n'est ecrit"}))
    # noms : la variable imprimee sur le PDF quand il y en a une ; sinon les variables du bloc, dans l'ordre ; sinon un nom generique
    prises = {v for _, vs, _ in brouillons for v in vs}
    restantes = [v for v in variables_de(bloc) if v not in prises]
    cadre_avec_variables = bloc.get("sorte") != "question" and (prises or restantes)
    res = {}
    for nom, vs, d in brouillons:
        if not vs and restantes:
            vs = [restantes.pop(0)]
        if not vs and cadre_avec_variables:
            continue                                     # dans un cadre, on ne lit que ce qui porte un nom de variable
        nom = vs[0] if vs else nom
        while nom in res:
            nom += "_BIS"
        res[nom] = {"variables": list(dict.fromkeys(vs)) or [nom], **d}
    return res, remarques


def texte_du_pdf(chemin: str) -> str:
    """Le texte imprime d'un PDF vierge, avec la bibliotheque disponible."""
    try:
        import fitz
        with fitz.open(chemin) as d:
            return "\n".join(page.get_text() for page in d)
    except ImportError:
        pass
    try:
        import pdfplumber
        with pdfplumber.open(chemin) as d:
            return "\n".join(page.extract_text() or "" for page in d.pages)
    except ImportError:
        from pypdf import PdfReader
        return "\n".join(page.extract_text() or "" for page in PdfReader(chemin).pages)


def questions_du_texte(texte: str) -> dict[int, tuple[str, str]]:
    """Les questions numerotees lues dans le texte d'un PDF -> {numero: (intitule, texte jusqu'a la question suivante)}."""
    lignes = [x.strip() for x in texte.splitlines() if x.strip()]
    debuts = []                                          # (rang de la ligne, numero, intitule)
    for i, ligne in enumerate(lignes):
        m = re.match(r"(\d{1,2})\s*$", ligne)            # le numero seul sur sa ligne, l'intitule a la ligne suivante
        if m and i + 1 < len(lignes):
            ligne, suite = m.group(1) + " " + lignes[i + 1], lignes[i + 2:i + 4]
        else:
            suite = lignes[i + 1:i + 3]
        m = re.match(r"(\d{1,2})\s+([A-ZÀ-Ý].{8,})$", ligne)
        if not m or not 1 <= int(m.group(1)) <= 40:
            continue
        intitule = m.group(2)
        if not intitule.rstrip().endswith(":"):           # « 6 Vous etes : » est aussi une question
            for x in suite:
                if "?" in intitule:
                    break
                intitule += " " + x
            intitule = intitule[:intitule.index("?") + 1] if "?" in intitule else ""
        if intitule and int(m.group(1)) not in {n for _, n, _ in debuts}:
            debuts.append((i, int(m.group(1)), intitule))
    res = {}
    for k, (i, n, intitule) in enumerate(debuts):
        fin = min(debuts[k + 1][0] if k + 1 < len(debuts) else len(lignes), i + 40)
        res[n] = (intitule, "\n".join(lignes[i:fin]))
    return res


def completer_precedent(prec: dict, chemin_pdf: str) -> list[int]:
    """Ajoute au modele de l'annee d'avant les questions qu'il n'a pas lues mais que le texte du PDF contient."""
    texte = texte_du_pdf(chemin_pdf)
    lues = questions_du_texte(texte)
    connues = {str(b.get("question")): b for b in prec["blocs"] if b.get("sorte") == "question"}
    ajoutees = []
    for n, (intitule, complet) in sorted(lues.items()):
        if str(n) not in connues:
            prec["blocs"].append({"id": f"pdf_q{n}", "sorte": "question", "question": n, "intitule": intitule, "texte_complet": complet})
            ajoutees.append(n)
        elif len(str(connues[str(n)].get("texte_complet") or "")) < len(complet):
            connues[str(n)]["texte_complet"] = complet    # le modele a la question mais pas ses modalites
    prec["blocs"].append({"id": "pdf_texte", "sorte": "texte", "texte_complet": texte})
    c = prec.setdefault("controle", {})
    c["questions_manquantes"] = [n for n in c.get("questions_manquantes") or [] if n not in ajoutees]
    return ajoutees


def mots_des_reponses(blocs: list[dict]) -> dict[str, set[str]]:
    """Pour chaque question, les mots de ses modalites de reponse qui lui sont propres (absents de la plupart des autres questions)."""
    brut = {}
    for b in blocs:
        complet, intitule = cle_texte(b.get("texte_complet")), cle_texte(b.get("intitule"))
        brut[b["id"]] = {m for m in complet.replace(intitule, " ").split() if len(m) >= 4 and not m.isdigit()}
    frequence = {}
    for mots in brut.values():
        for m in mots:
            frequence[m] = frequence.get(m, 0) + 1
    return {k: {m for m in mots if frequence[m] <= 2} for k, mots in brut.items()}


def cle_question(b: dict) -> str:
    v = variables_de(b)
    return "var:" + "+".join(sorted(v)) if v else "txt:" + cle_texte(b.get("intitule"))[:60]


def rapprocher(precedent: dict | None, g: dict) -> tuple[dict, list[dict]]:
    """Chaque question du nouveau formulaire face a l'annee d'avant -> ({bloc: statut}, questions supprimees)."""
    if not precedent:
        return {}, []
    nom_prec = f"{precedent['formulaire']}_{precedent['millesime']}"
    anc = [b for b in precedent["blocs"] if b.get("sorte") == "question"]
    par_cle = {cle_question(b): b for b in anc}
    statut, repris = {}, set()
    nouvelles = []
    # le modele de l'annee d'avant peut avoir mal range une question (dans un cadre) : on cherche aussi dans tout son texte
    corpus = " ".join(cle_texte(str(x.get("intitule") or "") + " " + str(x.get("texte_complet") or "")) for x in precedent["blocs"])
    manq = (precedent.get("controle") or {}).get("questions_manquantes") or []
    for b in (x for x in g["blocs"] if x.get("sorte") == "question"):
        a = par_cle.get(cle_question(b))
        if a is not None:
            repris.add(a["id"])
            statut[b["id"]] = "identique" if str(a.get("question")) == str(b.get("question")) else f"renumerotee ({a.get('question')} -> {b.get('question')})"
        else:
            nouvelles.append(b)
    # pas de correspondance exacte : la question la plus ressemblante, par son intitule OU par ses modalites de reponse
    libres = [a for a in anc if a["id"] not in repris]
    mots_n, mots_a = mots_des_reponses(nouvelles), mots_des_reponses(libres)
    paires = []
    for b in nouvelles:
        for a in libres:
            r = difflib.SequenceMatcher(None, cle_texte(a.get("intitule")), cle_texte(b.get("intitule"))).ratio()
            communs = mots_n[b["id"]] & mots_a[a["id"]]
            petit = min(len(mots_n[b["id"]]), len(mots_a[a["id"]]))
            part = len(communs) / petit if petit >= 3 and len(communs) >= 3 else 0.0
            if r >= SEUIL_REFORMULATION or part >= SEUIL_MODALITES:
                paires.append((max(r, part), r, part, sorted(communs), b, a))
    faits = set()
    for _, r, part, communs, b, a in sorted(paires, key=lambda x: -x[0]):   # les paires les plus sures d'abord
        if b["id"] in faits or a["id"] in repris:
            continue
        faits.add(b["id"])
        repris.add(a["id"])
        preuve = f"intitule ressemblant a {r:.2f}" if r >= SEUIL_REFORMULATION else f"intitule different, mais reponses communes : {', '.join(communs[:6])}"
        statut[b["id"]] = f"probablement reformulee, a confirmer : question {a.get('question')} de {nom_prec} « {propre(a.get('intitule'))[:90]} » ({preuve})"
    for b in nouvelles:
        if b["id"] not in faits:
            cle = cle_texte(b.get("intitule"))
            long = difflib.SequenceMatcher(None, corpus, cle, autojunk=False).find_longest_match(0, len(corpus), 0, len(cle)).size if cle else 0
            if len(cle) >= 15 and cle in corpus:
                statut[b["id"]] = f"deja presente dans {nom_prec} (meme intitule, numero non lu par le modele)"
            elif len(cle) >= 15 and long >= 0.6 * len(cle):
                statut[b["id"]] = f"probablement deja presente dans {nom_prec}, a confirmer (intitule proche retrouve dans le texte)"
            elif manq:
                statut[b["id"]] = f"a verifier : nouvelle, ou question existante que le modele {nom_prec} n'a pas lue (ses questions {manq})"
            else:
                statut[b["id"]] = "nouvelle"
    return statut, [a for a in anc if a["id"] not in repris]


def generer(g: dict, document: str, type_ligne: str, precedent: dict | None = None) -> tuple[dict, list[dict]]:
    """-> ({nom du sujet: sujet}, lignes de la fiche)."""
    forme = str(g["formulaire"])
    par_bloc = {}
    for c in g["champs"]:
        par_bloc.setdefault(c["bloc"], []).append(c)
    statut, supprimees = rapprocher(precedent, g)
    sujets, fiche = {}, []
    for b in g["blocs"]:
        cs = par_bloc.get(b["id"], [])
        champs, rem = champs_du_bloc(b, cs) if cs else ({}, [])
        question = b.get("sorte") == "question"
        intitule = propre(b.get("intitule")) or propre(str(b.get("texte_complet") or "").splitlines()[0] if b.get("texte_complet") else "") or b["id"]
        commun = {"bloc": b["id"], "question": b.get("question") if question else "", "intitule": intitule[:160],
                  "changement": statut.get(b["id"], "") if question else ""}
        if not champs or (not question and not any(v for c in cs for v in variables_de(c)) and not variables_de(b)):
            if cs:
                fiche.append({**commun, "champ": "", "reponse": f"{len(cs)} zones : cadre ou tableau, a traiter a part", "modalites": "", "variable": "", "remarques": ""})
            continue
        nom = f"{forme.lower()}_{b['id']}"
        sujets[nom] = {"titre": intitule[:80], "formulaire": forme, "bloc": b["id"], "type_ligne_fiqual": str(type_ligne), "document": document,
                       "cible": (f"la reponse a la question {b.get('question')} : {intitule}" if question else intitule)[:200],
                       "champs": {k: {x: y for x, y in v.items() if not x.startswith("_")} for k, v in champs.items()}}
        for k, v in champs.items():
            fiche.append({**commun, "champ": k, "reponse": v["_reponse"], "modalites": v["_modalites"], "variable": ", ".join(v["variables"]),
                          "remarques": " | ".join(rem)})
    for a in supprimees:
        fiche.append({"bloc": "", "question": "", "intitule": propre(a.get("intitule"))[:160], "champ": "", "reponse": "", "modalites": "", "variable": "",
                      "changement": f"supprimee (question {a.get('question')} de {precedent['formulaire']}_{precedent['millesime']})", "remarques": ""})
    return sujets, fiche


def comparer(sujets: dict, g: dict, fichier: str) -> None:
    """Chaque sujet ecrit a la main pour ce formulaire a-t-il son equivalent genere (meme bloc, memes variables) ?"""
    manuels = {k: v for k, v in yaml.safe_load(Path(fichier).read_text(encoding="utf-8"))["sujets"].items()
               if str(v.get("formulaire", g["formulaire"])).upper() == str(g["formulaire"]).upper()}
    par_bloc = {}
    for s in sujets.values():
        par_bloc.setdefault(s["bloc"], {}).update(s["champs"])
    blocs_ok = champs_n = champs_ok = 0
    print(f"\ncomparaison avec {fichier} : {len(manuels)} sujets ecrits a la main pour {g['formulaire']}")
    for nom, s in manuels.items():
        gen = par_bloc.get(s["bloc"])
        blocs_ok += gen is not None
        noms_gen = {v for c in (gen or {}).values() for v in c["variables"]} | set(gen or {})
        manque = []
        for ch, d in (s.get("champs") or {}).items():
            champs_n += 1
            if any(re.fullmatch(str(p).upper(), x) for p in d.get("variables", []) for x in noms_gen):
                champs_ok += 1
            else:
                manque.append(ch)
        if gen is None or manque:
            print(f"   {nom:<22} bloc {s['bloc']:<10} {'genere' if gen is not None else 'ABSENT':<7} champs manuels {len(s.get('champs') or {}):>2}, "
                  f"generes {len(gen or {}):>2} | non retrouves par leur variable : {manque}")
    print(f"blocs retrouves : {blocs_ok} / {len(manuels)} | champs retrouves par leur nom de variable : {champs_ok} / {champs_n}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gabarit", required=True, help="fichier JSON du modele de page")
    p.add_argument("--precedent", help="modele de page de l'annee precedente, pour dire ce qui a change")
    p.add_argument("--precedent-pdf", help="PDF vierge de l'annee precedente : complete son modele quand il a mal lu des questions")
    p.add_argument("--document", default="un extrait de formulaire")
    p.add_argument("--type-ligne", default="?", help="type de ligne dans le Fiqual (inconnu tant que le dessin d'enregistrement manque)")
    p.add_argument("--sortie", help="brouillon des sujets de lecture (YAML)")
    p.add_argument("--fiche", help="fiche pour le metier (CSV, separateur point-virgule)")
    p.add_argument("--comparer", help="configs/lecture.yaml : verifier les sujets ecrits a la main")
    a = p.parse_args()
    g = json.loads(Path(a.gabarit).read_text(encoding="utf-8"))
    prec = json.loads(Path(a.precedent).read_text(encoding="utf-8")) if a.precedent else None
    if prec and a.precedent_pdf:
        print(f"questions de l'annee precedente lues dans le texte du PDF et ajoutees au modele : {completer_precedent(prec, a.precedent_pdf)}")
    sujets, fiche = generer(g, a.document, a.type_ligne, prec)
    nom = f"{g['formulaire']}_{g['millesime']}"
    print(f"{nom} : {len(g['blocs'])} blocs, {len(g['champs'])} zones dans le modele -> {len(sujets)} sujets, "
          f"{sum(len(s['champs']) for s in sujets.values())} reponses a lire")
    for x in fiche:
        print(f"   {str(x['question']):>3} {x['champ']:<14} {x['reponse'][:34]:<34} {x['modalites'][:60]:<60} {x['changement'][:70]}"
              f"{(' | ' + x['remarques']) if x['remarques'] else ''}")
    if prec:
        manq = (prec.get("controle") or {}).get("questions_manquantes") or []
        if manq:
            print(f"   ATTENTION : le modele {prec['formulaire']}_{prec['millesime']} ne contient pas ses questions {manq} : "
                  "une question 'nouvelle' peut en realite exister dans ces numeros")
    if a.sortie:
        entete = (f"# BROUILLON genere a partir du modele {nom} ({g.get('source')}). A RELIRE avant usage.\n"
                  "# type_ligne_fiqual et la place dans le Fiqual restent a donner (dessin d'enregistrement).\n")
        Path(a.sortie).write_text(entete + yaml.safe_dump({"sujets": sujets}, allow_unicode=True, sort_keys=False, width=220), encoding="utf-8")
        print(f"ecrit : {a.sortie}")
    if a.fiche:
        colonnes = [("question", "question"), ("intitule", "intitule de la question"), ("champ", "reponse a lire"), ("reponse", "type de reponse"),
                    ("modalites", "modalites"), ("variable", "variable proposee"), ("variable_metier", "NOM DE VARIABLE (a remplir par le metier)"),
                    ("position", "POSITION DANS LE FIQUAL (a remplir par le metier)"),
                    ("changement", f"par rapport a {prec['formulaire']}_{prec['millesime']}" if prec else "par rapport a l'annee precedente"),
                    ("remarques", "remarques")]
        with open(a.fiche, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow([t for _, t in colonnes])
            for x in fiche:
                w.writerow([x.get(k, "") for k, _ in colonnes])
        print(f"ecrit : {a.fiche} ({len(fiche)} lignes)")
    if a.comparer:
        comparer(sujets, g, a.comparer)


if __name__ == "__main__":
    main()

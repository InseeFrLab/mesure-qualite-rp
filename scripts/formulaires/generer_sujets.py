"""Genere un BROUILLON de sujets de lecture a partir du modele de page (gabarit) d'un formulaire.

Un sujet par question : son titre, son bloc, et pour chaque reponse attendue un champ avec son type et son aide
(ce que la consigne dira au lecteur). Tout vient du PDF vierge, par des regles : aucun modele n'est appele.
Le resultat est a RELIRE avant usage (les libelles des cases viennent du texte imprime, parfois mal decoupe).
Avec --comparer, verifie que chaque sujet ecrit a la main dans configs/lecture.yaml a son equivalent genere.
N'ecrit qu'un fichier local (--sortie). Rien dans le bucket, rien dans MLflow.

Usage :
    python generer_sujets.py --gabarit /tmp/essai_2027/FL_2027.json --document "un extrait de feuille de logement" --sortie /tmp/essai_2027/sujets_FL_2027.yaml
    python generer_sujets.py --gabarit /tmp/essai_gabarit/neuf/BI_2025.json --document "un extrait de bulletin individuel" --comparer configs/lecture.yaml
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import yaml


def propre(s) -> str:
    s = re.sub(r"\.{2,}|…+", " ", str(s or ""))
    return re.sub(r"\s+", " ", s).strip(" .•-–:/")


def modalites(bloc: dict) -> list[str]:
    """Les libelles des cases, dans l'ordre : les morceaux du texte de la question qui commencent par une puce."""
    texte = " ".join(x.strip() for x in str(bloc.get("texte_complet") or "").splitlines())
    return [m for m in (propre(x) for x in texte.split("•")[1:]) if m]


def variables_de(x: dict) -> list[str]:
    v = x.get("variables_formulaire") or []
    return [str(e).upper() for e in v] if isinstance(v, list) else []


def champs_du_bloc(bloc: dict, champs: list[dict]) -> tuple[dict, list[str]]:
    """Les champs de lecture d'une question -> ({nom: {variables, type, aide}}, remarques)."""
    n = str(bloc.get("question") or bloc["id"]).upper()
    base = f"Q{n}"
    res, remarques = {}, []
    intitule = propre(bloc.get("intitule"))
    cases = [c for c in champs if c["type"] == "case"]
    if cases:
        codes = [str(c.get("code") or "") for c in cases]
        grille = len(cases) >= 4 and len(cases) % 2 == 0 and codes == ["1", "2"] * (len(cases) // 2)
        if grille:                                              # une ligne par item, deux cases (oui / non) par ligne
            g, d = propre(cases[0].get("colonne")) or "premiere case", propre(cases[1].get("colonne")) or "seconde case"
            for i in range(len(cases) // 2):
                item = propre(cases[2 * i].get("rangee")) or f"ligne {i + 1}"
                res[f"{base}_L{i + 1}"] = {"variables": variables_de(cases[2 * i]) or [f"{base}_L{i + 1}"], "type": "entier",
                                           "aide": f"ligne {i + 1} ({item}) : 1 si la case « {g} » est cochee, 2 si la case « {d} » est cochee, VIDE si aucune"}
            remarques.append(f"grille de {len(cases) // 2} lignes a deux cases ({g} / {d})")
        else:
            mods = modalites(bloc)
            plusieurs = "plusieurs" in (intitule + " " + propre(bloc.get("consignes"))).lower()
            if len(mods) == len(cases):
                liste = " ; ".join(f"{i + 1} = {m}" for i, m in enumerate(mods))
            else:
                liste = f"les cases sont numerotees de 1 a {len(cases)} dans l'ordre de lecture (de haut en bas, puis de gauche a droite)"
                remarques.append(f"{len(cases)} cases mais {len(mods)} libelles trouves : libelles a ecrire a la main")
            fin = "si plusieurs cases sont cochees, tous les numeros separes par une virgule" if plusieurs else "une seule reponse"
            res[base] = {"variables": variables_de(bloc) or [base], "type": "texte" if plusieurs else "entier",
                         "aide": f"le numero de la case cochee (croix ou trait dans la case), VIDE si aucune ; {fin} ; {liste}"}
    chiffres = [c for c in champs if c["type"] == "chiffres"]
    for i, c in enumerate(chiffres, 1):
        k = int(c.get("cases") or 0)
        annee = k == 4 and "ann" in intitule.lower()
        nom = f"{base}_ANNEE" if annee and len(chiffres) == 1 else f"{base}_NOMBRE{i if len(chiffres) > 1 else ''}"
        quoi = "l'annee ecrite, sur 4 chiffres" if annee else f"le nombre ecrit dans les {k} cases (un chiffre par case)" if k else "le nombre ecrit"
        res[nom] = {"variables": variables_de(c) or [nom], "type": "entier", "aide": f"{quoi} ; VIDE si rien n'est ecrit"}
    textes = [c for c in champs if c["type"] in ("texte", "ligne")]
    for i, c in enumerate(textes, 1):
        nom = f"{base}_TEXTE{i if len(textes) > 1 else ''}"
        lib = propre(c.get("libelle_gauche")) or propre(c.get("libelle_dessus"))
        res[nom] = {"variables": variables_de(c) or [nom], "type": "texte",
                    "aide": "le texte ecrit a la main" + (f" ({lib[:60]})" if lib else "") + ", tel qu'il est ecrit ; VIDE si rien n'est ecrit"}
    return res, remarques


def generer(g: dict, document: str, type_ligne: str) -> tuple[dict, list[dict]]:
    """-> ({nom du sujet: sujet}, lignes du compte rendu)."""
    forme = str(g["formulaire"])
    par_bloc = {}
    for c in g["champs"]:
        par_bloc.setdefault(c["bloc"], []).append(c)
    sujets, compte = {}, []
    for b in g["blocs"]:
        cs = par_bloc.get(b["id"], [])
        if b.get("sorte") != "question":
            compte.append({"bloc": b["id"], "sorte": b.get("sorte"), "champs_du_modele": len(cs), "sujet": "-",
                           "remarques": "pas une question : a traiter a part (cadre, tableau de personnes)" if cs else "titre de section"})
            continue
        champs, rem = champs_du_bloc(b, cs)
        if not champs:
            compte.append({"bloc": b["id"], "sorte": "question", "champs_du_modele": len(cs), "sujet": "-", "remarques": "aucune reponse a lire"})
            continue
        nom = f"{forme.lower()}_{b['id']}"
        intitule = propre(b.get("intitule")) or f"question {b.get('question')}"
        sujets[nom] = {"titre": intitule[:80], "formulaire": forme, "bloc": b["id"], "type_ligne_fiqual": str(type_ligne),
                       "document": document, "cible": f"la reponse a la question {b.get('question')} : {intitule}"[:200], "champs": champs}
        compte.append({"bloc": b["id"], "sorte": "question", "champs_du_modele": len(cs), "sujet": nom,
                       "champs_generes": ", ".join(champs), "remarques": " | ".join(rem)})
    return sujets, compte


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
        print(f"   {nom:<22} bloc {s['bloc']:<10} {'genere' if gen is not None else 'ABSENT':<7} champs manuels {len(s.get('champs') or {}):>2}, "
              f"generes {len(gen or {}):>2}" + (f" | non retrouves par leur variable : {manque}" if manque else ""))
    print(f"blocs retrouves : {blocs_ok} / {len(manuels)} | champs retrouves par leur nom de variable : {champs_ok} / {champs_n}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gabarit", required=True, help="fichier JSON du modele de page")
    p.add_argument("--document", default="un extrait de formulaire")
    p.add_argument("--type-ligne", default="?", help="type de ligne dans le Fiqual (inconnu tant que le dessin d'enregistrement manque)")
    p.add_argument("--sortie", help="fichier YAML local a ecrire")
    p.add_argument("--comparer", help="configs/lecture.yaml : verifier les sujets ecrits a la main")
    a = p.parse_args()
    g = json.loads(Path(a.gabarit).read_text(encoding="utf-8"))
    sujets, compte = generer(g, a.document, a.type_ligne)
    print(f"{g['formulaire']}_{g['millesime']} : {len(g['blocs'])} blocs, {len(g['champs'])} champs dans le modele -> "
          f"{len(sujets)} sujets generes, {sum(len(s['champs']) for s in sujets.values())} champs de lecture")
    for c in compte:
        print(f"   {c['bloc']:<38} {c['sorte']!s:<9} {c['champs_du_modele']:>3} champs -> {c['sujet']:<12} {c.get('champs_generes', '')} "
              f"{('| ' + c['remarques']) if c['remarques'] else ''}"[:230])
    if a.sortie:
        entete = (f"# BROUILLON genere a partir du modele {g['formulaire']}_{g['millesime']} ({g.get('source')}). A RELIRE avant usage.\n"
                  "# type_ligne_fiqual et la place dans le Fiqual restent a donner (dessin d'enregistrement).\n")
        Path(a.sortie).write_text(entete + yaml.safe_dump({"sujets": sujets}, allow_unicode=True, sort_keys=False, width=220), encoding="utf-8")
        print(f"ecrit : {a.sortie}")
    if a.comparer:
        comparer(sujets, g, a.comparer)


if __name__ == "__main__":
    main()

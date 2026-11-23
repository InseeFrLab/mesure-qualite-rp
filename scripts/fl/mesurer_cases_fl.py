"""Premier taux de justes de la feuille de logement, SANS gemma : les cases a cocher lues a l'encre, comparees au Fiqual.

Pour chaque FL du lot (images lues dans les zips, en memoire) :
  - page logement : pour chaque question, la case lue (la plus encree ; plusieurs cases -> consigne C9 : la plus elevee),
    compare a la colonne du Fiqual recu (ligne de type 1) ;
  - tableaux A-D : la personne est-elle inscrite (encre dans nom ou prenom) ? compare a la presence d'une ligne
    A/B/C/D pour ce numero de personne ; le sexe (une seule case M ou F) compare a la colonne 13.
Les gabarits sont ceux de l'etape gabarit du lot (son manifeste). Correspondance question -> colonne : metropole
(type 1, colonnes 17 a 30, LS12) et outre-mer (type 2, colonnes 18 a 38, LS02). N'affiche que des comptes et des taux. DONNEES REELLES : rien n'est ecrit.

Usage (depuis ~/work/depot-gitlab, PYTHONPATH=src) :
  python scripts/fl/mesurer_cases_fl.py --lot 12            (--limite 200 : les 200 premieres feuilles)
"""
from __future__ import annotations

import argparse
import io
import os
import sys
import zipfile
from collections import Counter, defaultdict

import numpy as np
import yaml
from PIL import Image

# Fiqual : la ligne du logement (type 1 en metropole, type 2 outre-mer) ; question (ou ligne de grille) -> colonne
TYPE_LIGNE = {"METRO": "1", "DOM": "2"}
COLONNES_CASES = {
    "METRO": {"Q01": 17, "Q02": 18, "Q03": 20, "Q05": 22, "Q06": 23, "Q07": 24, "Q09": 26, "Q10": 27, "Q11": 28,
              "Q12": 29, "Q13": 30},
    "DOM": {"Q01": 18, "Q02": 19, "Q03": 21, "Q05": 23, "Q06": 24, "Q07": 25, "Q09": 27, "Q10": 28,
            **{f"Q11_L{i}": 28 + i for i in range(1, 8)}, "Q12": 36, "Q13": 37, "Q14": 38}}
COLONNES_CHIFFRES = {"METRO": {"Q02": 19, "Q04": 21, "Q08": 25}, "DOM": {"Q02": 20, "Q04": 22, "Q08": 26}}
SEUIL_CASE, ECART = 0.015, 3.0          # regle reglee sur LS12 (1re moitie), verifiee sur la 2e moitie : 98,5 % avec C9
TYPES_PERSONNES = ("A", "B", "C", "D")
COL_PERSONNE, COL_SEXE = 10, 13


def main(argv=None):
    from mesure_qualite.chaine.controle import Controle
    from mesure_qualite.chaine.etape import configuration, connexion
    from mesure_qualite.chaine.gabarit import Gabarit
    from mesure_qualite.chaine.ingestion import Ingestion, suffixe
    from mesure_qualite.decoupage import stockage
    from mesure_qualite.fl import controle as ct
    from mesure_qualite.fl import formulaire
    from mesure_qualite.lecture.verite import POS_CAB, POS_UT, cle, cle_image

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lot", type=int, default=12)
    p.add_argument("--limite", type=int, default=None)
    p.add_argument("--diagnostic", action="store_true",
                   help="garde l'encre de chaque case et teste des regles (seuil bas, ecart avec la 2e case) : "
                        "reglees sur la 1re moitie des feuilles, verifiees sur la 2e")
    a = p.parse_args(argv)
    fs, cfg = connexion(), configuration()

    # gabarits et formulaire du lot : ceux de l'etape gabarit
    g = Gabarit(a.lot, fs=fs, cfg=cfg)
    m = g.manifeste()
    if not m or m.get("statut") != "ok":
        raise SystemExit(f"LS{a.lot:02d} : lancer d'abord  python -m mesure_qualite.chaine gabarit --lot {a.lot}")
    forme = m["comptes"]["formulaire_logement"]
    gt = yaml.safe_load(fs.cat(m["comptes"]["tableaux"]["gabarit"]))
    gl = yaml.safe_load(fs.cat(m["comptes"]["logement"]["gabarit"]))
    pdfs = {k: formulaire.pages(fs.cat(c)) for k, c in g.pdfs().items()}
    source = g.reglages().get("formulaire_tableaux", "METRO")
    print(f"[fl] LS{a.lot:02d} : formulaire {forme} | gabarits {m['comptes']['tableaux']['gabarit'].rsplit('/', 1)[-1]}, "
          f"{m['comptes']['logement']['gabarit'].rsplit('/', 1)[-1]}")
    if forme not in COLONNES_CASES:
        print(f"[fl] correspondance question -> colonne du Fiqual pas encore etablie pour {forme} : seuls les tableaux sont compares")

    # le Fiqual recu : type 1 (une ligne par FL) et types A-D (une ligne par personne)
    lignes = [x.split("|") for x in stockage.lire_octets(Controle(a.lot, fs=fs, cfg=cfg).fiqual_recu()).decode("utf-8", "replace").splitlines()]
    fl1 = {cle(x[POS_UT], x[POS_CAB]): x for x in lignes if x and x[0] == TYPE_LIGNE.get(forme, "1")}
    pers = defaultdict(dict)                                          # cle -> {numero: sexe}
    for x in lignes:
        if x and x[0] in TYPES_PERSONNES and len(x) > COL_SEXE:
            pers[cle(x[POS_UT], x[POS_CAB])][int(x[COL_PERSONNE])] = x[COL_SEXE].strip()

    # les images des FL, regroupees par feuille
    types = set(gt["types"]) | {"LOG"}
    feuilles = defaultdict(dict)
    for z in Ingestion(a.lot, fs=fs, cfg=cfg).entrees():
        with fs.open(z, "rb") as fz, zipfile.ZipFile(fz) as zz:
            for n in zz.namelist():
                s = suffixe(n)
                if s in types:
                    feuilles[cle_image(n)][s] = (z, n)            # les images d'une feuille peuvent etre dans plusieurs zips
    cles = sorted(k for k, v in feuilles.items() if k in fl1 and types <= set(v))[: a.limite]
    print(f"[fl] {len(feuilles)} feuilles dans les zips, {len(fl1)} lignes FL dans le Fiqual, {len(cles)} comparees")

    q_res = defaultdict(Counter)                                     # question -> resultat -> nombre
    c_res = defaultdict(Counter)
    p_res, s_res = defaultdict(Counter), Counter()
    vl = gl["types"]["LOG"]
    page_log = pdfs[forme][vl["position_formulaire"]["page"] - 1]
    cases_q = defaultdict(list)
    chiffres_q = defaultdict(list)
    for c in vl["champs"]:
        g_ = f"Q{c['question']:02d}" + (f"_L{c['ligne']}" if c.get("ligne") else "")
        (cases_q if c["genre"] == "case" else chiffres_q)[g_].append(c)
    zips_ouverts = {}                                                # zip -> ZipFile lu a la demande (pas tout charge)
    echantillons = []                                                # (numero de feuille, {code: encre}, vrai)
    for i, k in enumerate(cles, 1):
        f = feuilles[k]
        img = {}
        for t in types:
            chemin_zip, nom = f[t]
            if chemin_zip not in zips_ouverts:
                zips_ouverts[chemin_zip] = zipfile.ZipFile(fs.open(chemin_zip, "rb"))
            img[t] = np.asarray(Image.open(io.BytesIO(zips_ouverts[chemin_zip].read(nom))).convert("L"))
        ligne = fl1[k]
        # page logement
        im = ct.a_la_taille(img["LOG"], vl["reference"])
        dx, dy, _ = ct.decalage(page_log, vl["position_formulaire"], im)
        vi = ct.vierge_recale(page_log, vl["position_formulaire"], im.shape, dx, dy)
        for q, col in COLONNES_CASES.get(forme, {}).items():
            encres = {c["id"].rsplit("_", 1)[1]: ct.encre(im, vi, c["zone"], vl["reference"], dx, dy) for c in cases_q[q]}
            coches = [k_ for k_, e_ in encres.items() if e_ > SEUIL_CASE]
            lu = lire_case(encres)
            vrai = ligne[col].strip() if len(ligne) > col else ""
            if a.diagnostic:
                echantillons.append((i, encres, vrai))
            if len(coches) > 1:
                q_res[q]["plusieurs cases"] += 1                 # information : la regle C9 a choisi le code le plus eleve
            if lu == vrai:
                q_res[q]["juste" if vrai else "vide des deux cotes"] += 1
            elif not lu:
                q_res[q]["rien lu, Fiqual rempli"] += 1
            elif not vrai:
                q_res[q]["lu, Fiqual vide"] += 1
            else:
                q_res[q]["autre code"] += 1
        for q, col in COLONNES_CHIFFRES.get(forme, {}).items():
            encre = any(ct.encre(im, vi, c["zone"], vl["reference"], dx, dy) > ct.SEUIL_REMPLI["chiffre"] for c in chiffres_q[q])
            vrai = bool(ligne[col].strip()) if len(ligne) > col else False
            c_res[q][("encre" if encre else "vide") + " / " + ("Fiqual rempli" if vrai else "Fiqual vide")] += 1
        # tableaux
        presents = pers.get(k, {})
        for t, v in gt["types"].items():
            page = pdfs[source][v["position_formulaire"]["page"] - 1]
            im = img[t]
            dx, dy, _ = ct.decalage(page, v["position_formulaire"], im)
            vi = ct.vierge_recale(page, v["position_formulaire"], im.shape, dx, dy)
            zs = defaultdict(dict)
            for c in v["champs"]:
                if "personne" in c and c["id"].split("_", 1)[1] in ("NOM", "PRENOM", "SEXE_M", "SEXE_F"):
                    zs[c["personne"]][c["id"].split("_", 1)[1]] = c
            for n_, cs in zs.items():
                e = {x: ct.encre(im, vi, c["zone"], v["reference"], dx, dy) for x, c in cs.items()}
                inscrit = e["NOM"] > ct.SEUIL_REMPLI["texte"] or e["PRENOM"] > ct.SEUIL_REMPLI["texte"]
                dans_fiqual = n_ in presents
                p_res["A-D"][f"{'encre' if inscrit else 'vide'} / {'ligne Fiqual' if dans_fiqual else 'pas de ligne'}"] += 1
                if dans_fiqual and presents[n_] in ("1", "2"):
                    mm, ff = e["SEXE_M"] > ct.SEUIL_REMPLI["case"], e["SEXE_F"] > ct.SEUIL_REMPLI["case"]
                    if mm == ff:
                        s_res["aucune ou deux cases (sexe par le prenom)"] += 1
                    else:
                        s_res["juste" if ("1" if mm else "2") == presents[n_] else "faux"] += 1
        if i % 200 == 0:
            print(f"[fl]   {i}/{len(cles)} feuilles")

    def pc(x, n):
        return f"{100 * x / n:5.1f} %" if n else "    -"

    print(f"\n== page logement : case lue a l'encre (seuil {100 * SEUIL_CASE:.1f} %, ecart {ECART}, consigne C9), comparee au Fiqual (ligne {TYPE_LIGNE.get(forme)})")
    print(f"{'question':>8s} {'n':>5s} {'juste':>8s} {'vide/vide':>9s} {'rien lu':>8s} {'lu, F vide':>10s} {'autre':>7s} {'plusieurs':>9s} | {'justes parmi les remplis':>24s}")
    tot = Counter()
    for q in sorted(q_res):
        r = q_res[q]
        n = sum(v for k, v in r.items() if k != "plusieurs cases")
        rempli = n - r["vide des deux cotes"]
        tot.update({"n": rempli, "juste": r["juste"]})
        print(f"{q:>8s} {n:>5d} {pc(r['juste'], n):>8s} {pc(r['vide des deux cotes'], n):>9s} {pc(r['rien lu, Fiqual rempli'], n):>8s} "
              f"{pc(r['lu, Fiqual vide'], n):>10s} {pc(r['autre code'], n):>7s} {pc(r['plusieurs cases'], n):>9s} | {pc(r['juste'], rempli):>24s}")
    print(f"   toutes les questions : {pc(tot['juste'], tot['n'])} de justes parmi les reponses ({tot['n']})")
    print("\n== cases de chiffres (annee, pieces) : encre ou non, contre Fiqual rempli ou non")
    for q in sorted(c_res):
        print(f"   Q{q} : " + ", ".join(f"{k} {v}" for k, v in sorted(c_res[q].items())))
    print("\n== tableaux A-D : personne inscrite (encre nom/prenom) contre ligne A-D du Fiqual")
    r = p_res["A-D"]
    n = sum(r.values())
    for k, v in sorted(r.items()):
        print(f"   {k:32s} {v:>6d}  {pc(v, n)}")
    print(f"   accord : {pc(r['encre / ligne Fiqual'] + r['vide / pas de ligne'], n)}")
    ns = sum(s_res.values())
    print("\n== sexe (une seule case M ou F) contre colonne 13 du Fiqual")
    for k, v in sorted(s_res.items()):
        print(f"   {k:42s} {v:>6d}  {pc(v, ns)}")
    print(f"   justes parmi les cases nettes : {pc(s_res['juste'], s_res['juste'] + s_res['faux'])}")

    if a.diagnostic and echantillons:
        diagnostic(echantillons, len(cles))

    if os.environ.get("MLFLOW_TRACKING_URI"):
        try:
            import mlflow

            mlflow.set_experiment("fiqual-banc-essai")
            with mlflow.start_run(run_name=f"LS{a.lot:02d}-fl-cases"):
                mlflow.set_tags({"campagne": f"LS{a.lot:02d}", "chaine_etape": "fl-cases", "lecteur": "encre (sans gemma)",
                                 "plateforme": "LS3", "donnees": "reelles, restent sur LS3", "formulaire": forme})
                met = {f"{q.lower()}_justes_parmi_remplis": q_res[q]["juste"] / max(1, sum(v for kk, v in q_res[q].items()
                       if kk != "plusieurs cases") - q_res[q]["vide des deux cotes"]) for q in q_res}
                met.update({"feuilles": len(cles), "logement_justes": tot["juste"] / max(1, tot["n"]),
                            "personnes_accord": (r["encre / ligne Fiqual"] + r["vide / pas de ligne"]) / max(1, n),
                            "sexe_justes": s_res["juste"] / max(1, s_res["juste"] + s_res["faux"])})
                mlflow.log_metrics({k: float(v) for k, v in met.items()})
            print(f"\n[mlflow] LS{a.lot:02d}-fl-cases enregistre")
        except Exception as e:  # noqa: BLE001
            print(f"[mlflow] non enregistre ({type(e).__name__} : {str(e)[:150]})")


def lire_case(encres: dict, seuil: float = SEUIL_CASE, ecart: float = ECART) -> str:
    """La regle retenue : la case la plus encree (seuil bas, 3 fois la 2e) ; plusieurs cases -> consigne C9 :
    la modalite la plus elevee parmi les cases marquees. Vide si aucune case n'est marquee."""
    lu = regle(encres, seuil, ecart)
    if lu != "plusieurs":
        return lu
    return max((k for k, x in encres.items() if x > seuil), key=lambda k: int(k) if k.isdigit() else -1)


def regle(encres: dict, seuil: float, ecart: float) -> str:
    """La case lue : la plus encree si elle depasse le seuil ET depasse la 2e de `ecart` fois ; sinon vide ou 'plusieurs'."""
    tri = sorted(encres.items(), key=lambda kv: kv[1], reverse=True)
    if not tri or tri[0][1] <= seuil:
        return ""
    second = tri[1][1] if len(tri) > 1 else 0.0
    return tri[0][0] if tri[0][1] >= ecart * max(second, 1e-9) or second <= seuil else "plusieurs"


def diagnostic(ech: list, n_feuilles: int) -> None:
    """Encre des cases quand on ne lit rien alors que le Fiqual est rempli, et choix de la regle (moitie 1 -> moitie 2)."""
    def q(x, p):
        return f"{100 * sorted(x)[min(len(x) - 1, int(p * len(x)))]:5.1f}" if x else "    -"
    vraie = [e[v] for _, e, v in ech if v in e]
    vide_max = [max(e.values()) for _, e, v in ech if not v]
    autres = [x for _, e, v in ech if v in e for k, x in e.items() if k != v]
    print("\n== diagnostic : encre (%) des cases, centiles 10 / 50 / 90")
    print(f"   case vraie (Fiqual)                : {q(vraie, .1)} / {q(vraie, .5)} / {q(vraie, .9)}   ({len(vraie)})")
    print(f"   autres cases de la meme question   : {q(autres, .1)} / {q(autres, .5)} / {q(autres, .9)}   ({len(autres)})")
    print(f"   question vide au Fiqual (plus forte): {q(vide_max, .1)} / {q(vide_max, .5)} / {q(vide_max, .9)}   ({len(vide_max)})")
    moitie = n_feuilles // 2
    a_regler = [x for x in ech if x[0] <= moitie]
    a_verifier = [x for x in ech if x[0] > moitie]

    def score(lot_, seuil, ecart):
        c = Counter()
        for _, e, v in lot_:
            lu = regle(e, seuil, ecart)
            c["juste" if lu == v else ("rien lu" if not lu else ("plusieurs" if lu == "plusieurs" else ("lu, F vide" if not v else "faux")))] += 1
        return c
    essais = []
    for seuil in (0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08):
        for ecart in (1.5, 2.0, 3.0):
            c = score(a_regler, seuil, ecart)
            essais.append((c["juste"] - 3 * (c["faux"] + c["lu, F vide"]), seuil, ecart, c))   # une erreur coute 3 vides
    essais.sort(key=lambda x: x[0], reverse=True)
    print(f"\n== regles essayees sur les feuilles 1-{moitie} (les 5 meilleures ; une erreur compte comme 3 cases non lues)")
    print(f"   {'seuil':>6s} {'ecart':>5s} | {'juste':>6s} {'rien lu':>7s} {'faux':>5s} {'lu,F vide':>9s} {'plusieurs':>9s}")
    for _, seuil, ecart, c in essais[:5]:
        n = sum(c.values())
        print(f"   {100 * seuil:5.1f}% {ecart:>5.1f} | {100 * c['juste'] / n:5.1f}% {100 * c['rien lu'] / n:6.1f}% "
              f"{100 * c['faux'] / n:4.1f}% {100 * c['lu, F vide'] / n:8.1f}% {100 * c['plusieurs'] / n:8.1f}%")
    _, seuil, ecart, _ = essais[0]

    def c9(e, seuil, ecart, fort):
        """Consigne C9 : plusieurs cases marquees -> la modalite (code) la plus elevee parmi les cases marquees.
        fort=True : parmi les cases nettement marquees seulement (>= la plus forte / ecart), les autres sont 'biffees'."""
        lu = regle(e, seuil, ecart)
        if lu != "plusieurs":
            return lu
        haut = max(e.values())
        marquees = [k for k, x in e.items() if x > seuil and (not fort or x >= haut / ecart)]
        return max(marquees, key=lambda k: int(k) if k.isdigit() else -1)
    variantes = (("actuelle (seuil 8 %, une seule case)", None),
                 (f"retenue (seuil {100 * seuil:.1f} %, ecart {ecart})", lambda e: regle(e, seuil, ecart)),
                 ("retenue + C9 (code le plus eleve des cases marquees)", lambda e: c9(e, seuil, ecart, False)),
                 ("retenue + C9 (code le plus eleve des cases nettement marquees)", lambda e: c9(e, seuil, ecart, True)))
    for nom, lot_ in variantes:
        c = Counter()
        for _, e, v in a_verifier:
            if lot_ is None:
                co = [k for k, x in e.items() if x > 0.08]
                lu = co[0] if len(co) == 1 else ("" if not co else "plusieurs")
            else:
                lu = lot_(e)
            c["juste" if lu == v else ("rien lu" if not lu else ("plusieurs" if lu == "plusieurs" else ("lu, F vide" if not v else "faux")))] += 1
        n = sum(c.values())
        print(f"\n   feuilles {moitie + 1}-{n_feuilles}, regle {nom} :")
        print(f"     juste {100 * c['juste'] / n:5.1f}% | rien lu {100 * c['rien lu'] / n:4.1f}% | faux {100 * c['faux'] / n:4.1f}% | "
              f"lu, Fiqual vide {100 * c['lu, F vide'] / n:4.1f}% | plusieurs {100 * c['plusieurs'] / n:4.1f}%  ({n} reponses)")


if __name__ == "__main__":
    sys.exit(main())

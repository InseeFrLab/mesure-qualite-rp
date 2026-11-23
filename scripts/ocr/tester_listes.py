"""Notre modele (meilleur.pt) + les listes de l'Insee, puis comparaison avec gemma4 sur les MEMES lignes de LS12.

Aucun entrainement : on relit les lignes de validation (LS11) et de test (LS12) avec le meilleur modele deja sauve.
  1. PRENOM  : la regle prudente de la chaine (consignes.corriger : un seul voisin a une lettre pres dans la liste).
  2. COMMUNE : le dictionnaire des communes de la saisie, restreint au departement LU par le modele sur le meme
     bulletin ; quatre variantes (voisin unique a 1 lettre ; plus proche unique a 2 lettres pour les noms longs ;
     departement puis toute la France si pas de departement ; sans departement). La variante est CHOISIE SUR LS11, puis appliquee telle quelle a LS12.
  3. gemma4  : la valeur du Fiqual produit par la chaine pour LS12 (lecture + consignes), sur les memes lignes.
Le test final du modele (fin de l'entrainement) reste a faire : ici rien n'est choisi d'apres LS12.

N'affiche que des taux et des comptes. N'ecrit rien dans le bucket ; enregistre les tableaux dans MLflow
(run "ocr-maison-<nom>-listes") si MLflow est configure. N'arrete ni ne ralentit beaucoup les entrainements (--threads).
DONNEES REELLES : tout reste sur LS3.

Usage (depuis ~/work/depot-gitlab, PYTHONPATH=src) :
  python scripts/ocr/tester_listes.py --nom zero-h64-p100 --threads 8
"""
from __future__ import annotations

import argparse
import io
import os
import re
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import entrainer_crnn as ec  # noqa: E402
from reference import distance, mesurer, normaliser  # noqa: E402


def charger_modele(fs, racine, nom):
    local = ec.LOCAL / nom / "meilleur.pt"
    octets = local.read_bytes() if local.exists() else fs.cat(f"{racine}/resultats/ocr_maison/{nom}/meilleur.pt")
    ck = torch.load(io.BytesIO(octets), weights_only=False, map_location="cpu")
    alphabet = list(ck["alphabet"])
    hauteur = int(ck["reglages"]["hauteur"])
    m = ec.Crnn(len(alphabet) + 1, hauteur)
    m.load_state_dict(ck["modele"])
    ec.MODELE_ALPHABET = alphabet
    print(f"[listes] modele {nom} : epoque {ck.get('epoque')}, hauteur {hauteur}, alphabet {len(alphabet)} signes")
    return m, hauteur, ck.get("epoque")


def lire_partie(fs, modele, hauteur, d, partie):
    brutes = ec.telecharger(fs, d, partie)
    lus = ec.lire_tout(modele, [ec.image(brutes[i], hauteur) for i in d.id])
    return d.assign(lu=[normaliser(x) for x in lus])


# ---------------------------------------------------------------- les corrections
def corriger_prenoms(t, mots, idx):
    from mesure_qualite.chaine.consignes import corriger

    t = t.copy()
    m = t.champ == "PRENOM"
    t.loc[m, "lu"] = [normaliser(corriger(x, mots, idx)) for x in t.loc[m, "lu"]]
    return t


def code_dep(x: str) -> str:
    x = re.sub(r"\s+", "", x or "").upper()
    if re.fullmatch(r"\d", x):
        return "0" + x
    return x


def commune_proche(lu, candidats, max_d, long_min):
    """Le libelle du dictionnaire le plus proche, s'il est UNIQUE a la distance minimale et <= max_d ; sinon lu."""
    if not lu or lu in candidats:
        return lu
    if max_d > 1 and len(lu) < long_min:
        max_d = 1
    best, qui = max_d + 1, []
    for c in candidats:
        if abs(len(c) - len(lu)) > max_d:
            continue
        dd = distance(lu, c)
        if dd < best:
            best, qui = dd, [c]
        elif dd == best:
            qui.append(c)
    return qui[0] if best <= max_d and len(qui) == 1 else lu


def voisin_unique_1(lu, ensemble, idx):
    """Comme la regle prudente de la chaine, pour un libelle entier (espaces compris) : un seul voisin a 1 lettre."""
    from mesure_qualite.chaine.consignes import distance1

    if len(lu) < 3 or lu in ensemble:
        return lu
    cand = set(idx.get(lu, set()))
    for i in range(len(lu)):
        cand |= idx.get(lu[:i] + lu[i + 1:], set())
    cand = [c for c in cand if distance1(lu, c)]
    return cand[0] if len(cand) == 1 else lu


def corriger_communes(t, par_dep, tous, variante):
    from mesure_qualite.chaine.consignes import cle_lieu

    t = t.copy()
    dep = {k: code_dep(v) for k, c, v in zip(t.cle, t.champ, t.lu) if c == "DPNAI"}
    m = t.champ == "CNAI"
    res = []
    for k, x in zip(t.loc[m, "cle"], t.loc[m, "lu"]):
        lu = cle_lieu(x)
        if variante == "sans_departement":
            y = voisin_unique_1(lu, tous[0], tous[1])
        else:
            cand = par_dep.get(dep.get(k, ""))
            if not cand:                                  # departement absent, etranger ou inconnu
                if variante != "dep_puis_france":
                    res.append(x)                         # on ne touche pas
                    continue
                y = voisin_unique_1(lu, tous[0], tous[1])
            else:
                y = commune_proche(lu, cand, 2 if variante == "dep_2_lettres" else 1, 6)
        res.append(normaliser(y) if y != lu else x)
    t.loc[m, "lu"] = res
    return t


def taux(t, champ):
    m = mesurer(t[["champ", "attendu", "lu"]])
    r = m[m.champ == champ]
    return float(r.taux_pct.iloc[0]) if len(r) else float("nan")


# ---------------------------------------------------------------- gemma4 sur les memes lignes
def gemma_ls12(fs, cfg, te):
    from mesure_qualite.chaine.fiqual import Fiqual, colonnes_de
    from mesure_qualite.lecture.verite import lire_fiqual

    f = Fiqual(12, fs=fs, cfg=cfg)
    p = lire_fiqual([f.s3(f.fichier)], str(cfg["fiqual"].get("type_ligne", "3")))
    tout = colonnes_de(cfg["fiqual"]["colonnes"])
    col = {v: tout[k]["col"] for v, k in cfg["jeu_ocr"]["champs"].items()}
    lu = []
    for k, c in zip(te.cle, te.champ):
        ligne = p.get(k)
        lu.append(normaliser(ligne[col[c]]) if ligne is not None and len(ligne) > col[c] else "")
    absents = sum(1 for k in set(te.cle) if k not in p)
    print(f"[listes] gemma4 : Fiqual produit par la chaine pour LS12 ({len(p)} bulletins ; {absents} bulletins du test absents)")
    return te.assign(lu=lu)


def main(argv=None):
    from mesure_qualite.chaine.consignes import cle_lieu, index_suppressions, lire_communes, lire_liste
    from mesure_qualite.chaine.etape import configuration, connexion

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--nom", default="zero-h64-p100")
    p.add_argument("--threads", type=int, default=8, help="peu, pour ne pas ralentir les entrainements")
    a = p.parse_args(argv)
    torch.set_num_threads(a.threads)
    pd.set_option("display.width", 200)

    fs, cfg = connexion(), configuration()
    racine = cfg["racine_complete"]
    t = pd.read_csv(io.BytesIO(fs.cat(f"{racine}/jeux/ocr/lignes.csv")), dtype=str).fillna("")
    t["attendu"] = [normaliser(x) for x in t.texte]
    t = t[t.attendu != ""]
    va = t[t.partie == "validation"].reset_index(drop=True)
    te = t[t.partie == "test"].reset_index(drop=True)

    modele, hauteur, epoque = charger_modele(fs, racine, a.nom)
    va = lire_partie(fs, modele, hauteur, va, "validation")
    te = lire_partie(fs, modele, hauteur, te, "test")
    print(f"[listes] lu : validation LS11 {len(va)} lignes, test LS12 {len(te)} lignes")

    # les listes de l'Insee (memes fichiers que la chaine)
    r = cfg["consignes"]
    mots = lire_liste(fs.cat(f"{racine}/{r['listes']['PRENOM']}"))
    idx = index_suppressions(mots)
    lx = r["lieux"]
    communes = lire_communes(fs.cat(f"{racine}/{lx['dictionnaires']}/{lx['communes']}"))
    par_dep = {}
    for lib, deps in communes.items():
        for d in deps:
            par_dep.setdefault(code_dep(d), []).append(lib)
    tous = (set(communes), index_suppressions(communes))   # (ensemble, index des suppressions) pour 1 lettre
    print(f"[listes] prenoms : {len(mots)} mots ; communes : {len(communes)} libelles, {len(par_dep)} departements")

    # 1. choix de la variante commune sur LS11 seulement
    va_p = corriger_prenoms(va, mots, idx)
    variantes = ["dep_1_lettre", "dep_2_lettres", "dep_puis_france", "sans_departement"]
    choix_va = {v: taux(corriger_communes(va_p, par_dep, tous, v), "CNAI") for v in variantes}
    choisie = max(choix_va, key=choix_va.get)
    print("\n== commune, validation LS11 : lignes justes selon la variante")
    print(f"   sans correction : {taux(va, 'CNAI')} %")
    for v, x in choix_va.items():
        print(f"   {v:18s}: {x} %{'   <- retenue' if v == choisie else ''}")

    # 2. tableaux par champ : brut, + listes ; LS11 et LS12 ; gemma4 sur LS12
    def tableau(d, nom_partie):
        brut = mesurer(d[["champ", "attendu", "lu"]]).set_index("champ")
        avec = corriger_communes(corriger_prenoms(d, mots, idx), par_dep, tous, choisie)
        corr = mesurer(avec[["champ", "attendu", "lu"]]).set_index("champ")
        return pd.DataFrame({f"{nom_partie} n": brut.n, f"{nom_partie} brut %": brut.taux_pct,
                             f"{nom_partie} + listes %": corr.taux_pct, f"{nom_partie} CER brut": brut.cer_pct,
                             f"{nom_partie} CER + listes": corr.cer_pct}), avec

    tv, _ = tableau(va, "LS11")
    tt, te_avec = tableau(te, "LS12")
    g = gemma_ls12(fs, cfg, te)
    mg = mesurer(g[["champ", "attendu", "lu"]]).set_index("champ")
    tt["gemma4 chaine %"] = mg.taux_pct
    tt["gemma4 CER"] = mg.cer_pct

    ordre = ["JNAI", "MNAI", "ANAI", "DPNAI", "NOM", "PRENOM", "CNAI", "TOUS"]
    tv, tt = tv.reindex([x for x in ordre if x in tv.index]), tt.reindex([x for x in ordre if x in tt.index])
    print(f"\n== validation LS11 (modele de l'epoque {epoque})")
    print(tv.to_string())
    print("\n== test LS12 : notre modele, brut et avec les listes, et gemma4 (chaine complete) sur les MEMES lignes")
    print(tt[["LS12 n", "LS12 brut %", "LS12 + listes %", "gemma4 chaine %", "LS12 CER + listes", "gemma4 CER"]].to_string())

    # accord des deux lecteurs : quand ils lisent pareil, est-ce juste ?
    acc = te_avec[["champ", "attendu", "lu"]].assign(gemma=g.lu.values)
    acc["accord"] = acc.lu == acc.gemma
    from reference import juste
    acc["juste"] = [juste(x, y) for x, y in zip(acc.lu, acc.attendu)]
    s = acc.groupby("champ").apply(lambda x: pd.Series({
        "accord %": round(100 * x.accord.mean(), 1),
        "juste quand accord %": round(100 * x[x.accord].juste.mean(), 1) if x.accord.any() else float("nan")}),
        include_groups=False)
    print("\n== LS12 : notre modele (+ listes) et gemma4 lisent-ils la meme chose ?")
    print(s.reindex([x for x in ordre if x in s.index]).to_string())

    if os.environ.get("MLFLOW_TRACKING_URI"):
        try:
            import mlflow

            mlflow.set_experiment("fiqual-banc-essai")
            with mlflow.start_run(run_name=f"ocr-maison-{a.nom}-listes"):
                mlflow.set_tags({"campagne": "LS12", "chaine_etape": "ocr_listes", "modele": a.nom,
                                 "epoque_modele": str(epoque), "variante_commune": choisie, "plateforme": "LS3",
                                 "donnees": "reelles, restent sur LS3", "statut": "exploratoire",
                                 "note": "test intermediaire ; le test final reste celui de la fin de l'entrainement"})
                for ch, x in tt.iterrows():
                    b = ch.lower()
                    mlflow.log_metrics({k: float(v) for k, v in {
                        f"{b}.brut_pct": x["LS12 brut %"], f"{b}.listes_pct": x["LS12 + listes %"],
                        f"{b}.gemma_pct": x["gemma4 chaine %"]}.items() if v == v})
                mlflow.log_text(tv.to_csv(), "tableaux/validation_LS11.csv")
                mlflow.log_text(tt.to_csv(), "tableaux/test_LS12.csv")
                mlflow.log_text(s.to_csv(), "tableaux/accord_LS12.csv")
            print(f"\n[mlflow] ocr-maison-{a.nom}-listes enregistre")
        except Exception as e:  # noqa: BLE001
            print(f"[mlflow] non enregistre ({type(e).__name__} : {str(e)[:150]})")


if __name__ == "__main__":
    sys.exit(main())

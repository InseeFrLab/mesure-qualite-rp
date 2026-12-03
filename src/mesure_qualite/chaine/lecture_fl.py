"""La feuille de logement (FL) dans la chaine, lue par le lecteur de la chaine (gemma 4), comme le BI.

decoupe_fl  : chaque FL du lot -> une decoupe par question (Q1..Q13/14) et une par personne inscrite (avec l'en-tete
              du tableau), a partir des 7 images du scanner et du gabarit valide ; ecrites dans decoupes/LSNN/FL/ + index.
lecture_fl  : les decoupes lues par le lecteur (meme moteur, meme cache, meme reprise que le BI) ; consignes de
              fl/consignes_fl.py (format V1, regle C9 pour les cases) -> resultats/LSNN/lecture_fl/lectures.csv.
consignes_fl: les consignes de saisie (les memes fonctions que le BI : nom, prenom, sexe par le prenom, C9, chiffres).
controle_fl : comparaison au Fiqual recu (apres consignes), champ par champ : ligne du logement (type 1 metro, 2 outre-mer) et lignes A-D.
"""
from __future__ import annotations

import io
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import yaml

from .etape import Etape
from .gabarit import Gabarit
from .ingestion import Ingestion, suffixe
from .selection import lire_selection

SEP = "#"                      # cle d'une personne : <cle de la feuille>#P03


def gabarits_du_lot(etape: Etape) -> tuple[str, dict, dict, list, list, dict]:
    """Le formulaire du lot et ses gabarits valides (manifeste de l'etape gabarit) + pages vierges."""
    from ..fl import formulaire

    g = etape.autre(Gabarit)
    m = g.manifeste()
    if not m or m.get("statut") != "ok":
        raise SystemExit(f"[{etape.nom}] LS{etape.lot:02d} : le gabarit n'est pas valide (lancer l'etape gabarit)")
    c = m["comptes"]
    forme = c["formulaire_logement"]
    gt = yaml.safe_load(etape.fs.cat(c["tableaux"]["gabarit"]))
    gl = yaml.safe_load(etape.fs.cat(c["logement"]["gabarit"]))
    pdfs = g.pdfs()
    source = g.source_tableaux()
    octets_log = etape.fs.cat(pdfs[forme])
    return forme, gt, gl, formulaire.pages(etape.fs.cat(pdfs[source])), formulaire.pages(octets_log), {"octets_log": octets_log}


def colonnes_du_formulaire(gab_logement: dict, premiere: int) -> tuple[dict, dict]:
    """Les colonnes de la ligne du logement dans le Fiqual, deduites du formulaire : les reponses dans l'ordre des
    questions, une colonne chacune, a partir de `premiere`. Dans une question : la case cochee, puis les chiffres ecrits ;
    une grille donne une colonne par ligne.
    -> (cases {Q01: 17, Q11_L1: 29, ...}, chiffres ecrits {Q02: 19, ...}), comme les reglages colonnes et colonnes_chiffres.
    Sur les formulaires 2026, cette regle redonne exactement les colonnes relevees a la main (voir les tests)."""
    from ..fl.consignes_fl import champs_question

    cases, chiffres, col = {}, {}, int(premiere)
    for q, champs in sorted(champs_question(gab_logement).items()):
        for ch in champs:
            if ch == "CODE":
                cases[q] = col
            elif ch in ("ANNEE", "NOMBRE"):
                chiffres[q] = col
            else:                                                     # L1, L2... : une ligne de grille
                cases[f"{q}_{ch}"] = col
            col += 1
    return cases, chiffres


def reglages_du_formulaire(r: dict, forme: str, gabarit_logement) -> tuple[dict, dict]:
    """Les reglages lecture_fl completes pour le formulaire du lot, sans liste a ecrire pour un nouveau formulaire.

    - colonnes, colonnes_chiffres : ceux de la configuration s'ils sont ecrits pour ce formulaire ; sinon deduits du
      formulaire lui-meme (colonnes_du_formulaire), a partir de premiere_colonne[formulaire] (ou premiere_colonne.defaut).
    - type_ligne : celui de la configuration pour ce formulaire, sinon type_ligne.defaut.
    gabarit_logement : fonction sans argument qui renvoie le gabarit de la page logement (appelee seulement si besoin).
    -> (reglages completes, origine de chaque reglage : "configuration", "formulaire" ou "valeur par defaut")."""
    r = {**r, "type_ligne": dict(r.get("type_ligne") or {}), "colonnes": dict(r.get("colonnes") or {}),
         "colonnes_chiffres": dict(r.get("colonnes_chiffres") or {})}
    origine = {"formulaire": forme}
    if forme in r["type_ligne"]:
        origine["type_ligne"] = "configuration"
    elif "defaut" in r["type_ligne"]:
        r["type_ligne"][forme], origine["type_ligne"] = str(r["type_ligne"]["defaut"]), "valeur par defaut"
    else:
        raise SystemExit(f"[lecture_fl] formulaire {forme} : type de ligne du Fiqual inconnu\n"
                         f"  -> ajouter lecture_fl.type_ligne.{forme} (ou lecture_fl.type_ligne.defaut) dans configs/chaine.yaml")
    if forme in r["colonnes"]:
        origine["colonnes"] = "configuration"
        return r, origine
    premieres = r.get("premiere_colonne") or {}
    if forme in premieres:
        premiere, origine["premiere_colonne"] = premieres[forme], "configuration"
    elif "defaut" in premieres:
        premiere, origine["premiere_colonne"] = premieres["defaut"], "valeur par defaut"
    else:
        raise SystemExit(f"[lecture_fl] formulaire {forme} : premiere colonne des reponses dans le Fiqual inconnue\n"
                         f"  -> ajouter lecture_fl.premiere_colonne.{forme} (ou .defaut) dans configs/chaine.yaml")
    r["colonnes"][forme], r["colonnes_chiffres"][forme] = colonnes_du_formulaire(gabarit_logement(), premiere)
    origine["colonnes"] = "formulaire"
    return r, origine


def reglages_du_lot(etape: Etape, r: dict, forme: str) -> tuple[dict, dict]:
    """reglages_du_formulaire avec le gabarit de la page logement valide pour ce lot (etape gabarit)."""
    def gabarit_logement() -> dict:
        m = etape.autre(Gabarit).manifeste()
        if not m or not (m.get("comptes") or {}).get("logement", {}).get("gabarit"):
            raise SystemExit(f"[{etape.nom}] LS{etape.lot:02d} : pas de gabarit de la page logement (lancer l'etape gabarit)")
        return yaml.safe_load(etape.fs.cat(m["comptes"]["logement"]["gabarit"]))

    r, origine = reglages_du_formulaire(r, forme, gabarit_logement)
    if "valeur par defaut" in origine.values() or origine.get("colonnes") == "formulaire":
        print(f"[{etape.nom}] formulaire {forme} : reglages du Fiqual {origine}")
    return r, origine


class DecoupeFL(Etape):
    nom = "decoupe_fl"
    bloquante = False

    def entrees(self) -> list[str]:
        return [self.manifeste_de(Gabarit), self.manifeste_de(Ingestion)]

    @property
    def dossier(self) -> str:
        return self.chemin_sortie(self.reglages().get("sortie", "decoupes/LS{lot:02d}/FL"))

    @property
    def index(self) -> str:
        return f"{self.dossier}/index.csv"

    def reglages(self) -> dict:
        return self.cfg.get("decoupe_fl", {})

    def feuilles(self, types: set[str]) -> dict:
        from ..lecture.verite import cle_image

        res = defaultdict(dict)
        for z in self.autre(Ingestion).entrees():
            with self.fs.open(z, "rb") as fz, zipfile.ZipFile(fz) as zz:
                for n in zz.namelist():
                    s = suffixe(n)
                    if s in types:
                        res[cle_image(n)][s] = (z, n)
        return res

    def executer(self):
        from PIL import Image

        from ..fl.decoupes import DecoupeurFL, blocs_questions

        forme, gt, gl, pt, pl, x = gabarits_du_lot(self)
        pos = dict(gl["types"]["LOG"]["position_formulaire"], largeur=gl["types"]["LOG"]["reference"]["largeur"],
                   hauteur=gl["types"]["LOG"]["reference"]["hauteur"])
        blocs = blocs_questions(x["octets_log"], pos)
        dec = DecoupeurFL(gt, gl, pt, pl, blocs)
        types = set(gt["types"]) | {"LOG"}
        toutes = self.feuilles(types)
        completes = sorted(k for k, v in toutes.items() if types <= set(v))
        sel = lire_selection(self)                                            # demo : seulement les FL tirees
        choix = [k for k in completes if k in set(sel["FL"])] if sel else completes
        cles = choix[: self.limite] if self.limite else choix
        deja = pd.read_csv(io.BytesIO(self.fs.cat(self.index)), dtype=str) if self.fs.exists(self.index) else pd.DataFrame(
            columns=["cle", "element", "tableau", "decoupe", "formulaire"])
        el = deja.groupby("cle").element.apply(set) if len(deja) else pd.Series(dtype=object)
        faites = {k for k, e in el.items() if any(x.startswith("Q") for x in e)
                  and all(f"N{x[1:]}" in e for x in e if x.startswith("P"))}          # identite (N..) ajoutee le 23/11
        a_faire = [k for k in cles if k not in faites]
        print(f"[decoupe_fl] LS{self.lot:02d} : formulaire {forme} | {len(blocs)} questions | {len(toutes)} feuilles, "
              f"{len(completes)} completes, {len(cles)} retenues, {len(a_faire)} a decouper")
        if self.essai:
            return {"feuilles": len(toutes), "a_decouper": len(a_faire)}, {}
        lignes, ouverts = [], {}
        qualite = int(self.reglages().get("qualite_jpeg", 85))
        with ThreadPoolExecutor(int(self.reglages().get("ecritures_paralleles", 8))) as pool:
            for i, k in enumerate(a_faire, 1):
                img = {}
                for t in types:
                    z, n = toutes[k][t]
                    if z not in ouverts:
                        ouverts[z] = zipfile.ZipFile(self.fs.open(z, "rb"))
                    img[t] = np.asarray(Image.open(io.BytesIO(ouverts[z].read(n))).convert("L"))
                for element, octets in dec.decouper(img, qualite).items():
                    chemin = f"{self.dossier}/{k}_{element}.jpg"
                    pool.submit(self.ecrire, chemin, octets)
                    tab = dec.lignes[int(element[1:])][0] if element[0] in "PN" else ""
                    lignes.append({"cle": k, "element": element, "tableau": tab, "decoupe": self.s3(chemin), "formulaire": forme})
                if i % 200 == 0:
                    print(f"[decoupe_fl]   {i}/{len(a_faire)} feuilles")
        index = pd.concat([deja, pd.DataFrame(lignes)], ignore_index=True).drop_duplicates(["cle", "element"], keep="last")
        self.ecrire(self.index, index.to_csv(index=False).encode())
        idx = index[index.cle.isin(cles)]
        n_q = int(idx.element.str.startswith("Q").sum())
        n_p = int(idx.element.str.startswith("P").sum())
        n_n = int(idx.element.str.startswith("N").sum())
        comptes = {"formulaire": forme, "feuilles": len(toutes), "feuilles_completes": len(completes), "feuilles_decoupees": idx.cle.nunique(),
                   "decoupes_questions": n_q, "decoupes_personnes": n_p, "decoupes_identite": n_n,
                   "personnes_par_feuille": round(n_p / max(1, idx.cle.nunique()), 2), "index": self.index}
        controles = {"au moins 99 % des feuilles completes (5 images)": len(completes) >= 0.99 * len(toutes),
                     "chaque feuille retenue a toutes ses questions": n_q == len(blocs) * len(cles)}
        print(f"[decoupe_fl] {idx.cle.nunique()} feuilles | {n_q} decoupes de questions | {n_p} de personnes -> {self.index}")
        return comptes, controles


class LectureFL(Etape):
    nom = "lecture_fl"
    bloquante = False

    def entrees(self) -> list[str]:
        return [self.manifeste_de(DecoupeFL)]

    def reglages(self) -> dict:
        return {**self.cfg.get("lecture", {}), **(self.cfg.get("lecture_fl", {}).get("lecteur") or {})}

    @property
    def fichier(self) -> str:
        return f"{self.sortie}/lectures.csv"

    def executer(self):
        from ..decoupage import stockage
        from ..fl.consignes_fl import champs_personne, champs_question, consigne_identite, consigne_personne, consigne_question
        from ..lecture import campagne as lc
        from ..lecture.modeles import Lecteur, cle_api

        r = self.reglages()
        choix = r["lecteurs"][r["lecteur"]]
        lecteur = Lecteur(choix["modele"], choix["fournisseur"])
        version = "FL1"
        _, gt, gl, *_ = gabarits_du_lot(self)
        index = pd.read_csv(io.BytesIO(self.fs.cat(self.autre(DecoupeFL).index)), dtype=str).fillna("")
        if self.limite:
            garder = sorted(index.cle.unique())[: self.limite]
            index = index[index.cle.isin(garder)]
        cache_dossier = self.s3(self.chemin(r["cache"]) if r.get("cache") else f"{self.sortie}/cache")
        print(f"[lecture_fl] lecteur : {lecteur.nom} | {index.cle.nunique()} feuilles, {len(index)} decoupes | cache : {cache_dossier}")
        sujets = {f"fl_{q}": (consigne_question(q, ch), ch, index[index.element == q]) for q, ch in champs_question(gl).items()}
        for t, ch in champs_personne(gt).items():
            sujets[f"fl_{t}"] = (consigne_personne(ch), ch, index[index.element.str.startswith("P") & (index.tableau == t)])
        sujets["fl_identite"] = (consigne_identite(), ["NOM", "PRENOM"], index[index.element.str.startswith("N")])
        if self.essai:
            for nom, (_, ch, t) in sujets.items():
                deja = lc.lire_cache(lc.chemin_cache(cache_dossier, f"LS{self.lot:02d}", nom, lecteur, version), ch)
                cles = t.cle if not nom.startswith(("fl_TAB", "fl_identite")) else t.cle + SEP + "P" + t.element.str[1:]
                print(f"[lecture_fl] {nom} : {len(t)} decoupes, {int(cles.isin(set(deja.cle)).sum())} deja lues")
            return {"decoupes": len(index)}, {}
        try:
            cle_api(lecteur.fournisseur)
        except Exception as e:  # noqa: BLE001
            raise SystemExit(f"[lecture_fl] cle du service absente : {e}\n  -> read -s OPENAI_API_KEY && export OPENAI_API_KEY")
        pause = float(r.get("pause_s", 0) or 0)
        lire_origine = lc.lire

        def lire_avec_pause(*a, **k):
            time.sleep(pause)
            return lire_origine(*a, **k)

        morceaux, comptes, controles = [], {}, {}
        lc.lire = lire_avec_pause
        try:
            for nom, (texte, ch, t) in sujets.items():
                if t.empty:
                    continue
                cles = t.cle if not nom.startswith(("fl_TAB", "fl_identite")) else t.cle + SEP + "P" + t.element.str[1:]
                images = {k: (lambda c=c: stockage.lire_octets(c)) for k, c in zip(cles, t.decoupe)}
                cache = lc.chemin_cache(cache_dossier, f"LS{self.lot:02d}", nom, lecteur, version)
                lus, bilan = lc.lire_tout(lecteur, version, texte, ch, images, cache, lc.Compteurs(),
                                          paralleles=int(r.get("paralleles", 1)), duree_max_minutes=float(r.get("duree_max_minutes", 600)))
                ok = pd.to_numeric(lus.json_ok, errors="coerce").fillna(0).astype(bool)
                long = lc.en_long(lus, ch).merge(lus[["cle"]].assign(json_ok=ok.values), on="cle", how="left").assign(sujet=nom)
                morceaux.append(long[["cle", "sujet", "champ", "lu", "json_ok"]])
                part = float(ok.mean()) if len(lus) else 0.0
                comptes[nom] = {"decoupes": len(images), "lues": len(lus), "echecs": bilan.echecs, "part_json_ok": round(part, 4),
                                "secondes_par_appel": bilan.secondes_par_appel}
                controles[f"{nom} : toutes les decoupes lues"] = len(lus) == len(images)
                print(f"[lecture_fl] {nom} : {len(lus)}/{len(images)} lues, json ok {part:.1%}")
        finally:
            lc.lire = lire_origine
        sortie = pd.concat(morceaux, ignore_index=True) if morceaux else pd.DataFrame(columns=["cle", "sujet", "champ", "lu", "json_ok"])
        self.ecrire(self.fichier, sortie.to_csv(index=False).encode())
        print(f"[lecture_fl] ecrit : {self.fichier}")
        comptes["fichier"] = self.fichier
        return comptes, controles


class ConsignesFL(Etape):
    """Les consignes de saisie appliquees aux lectures de la FL, sans relire : les MEMES fonctions que le BI.

    - NOM, PRENOM des personnes : lecture/saisie.py (sujet identite du BI : ponctuation, civilites...), puis la liste
      des prenoms (regle prudente) si chaine.yaml consignes.listes.PRENOM ;
    - SEXE : case vide -> deduit du prenom (consignes.sexe_par_prenom, comme le BI) ;
    - chiffres (annees, pieces, numeros de personne) : colles, sans espace ;
    - cases (CODE, lignes de grille) : le code ; plusieurs codes -> le plus eleve (consigne C9) ; VIDE -> blanc.
    """
    nom = "consignes_fl"
    bloquante = False

    def entrees(self) -> list[str]:
        lf = self.autre(LectureFL)
        return [lf.manifeste_chemin, lf.fichier]

    def reglages(self) -> dict:
        c = self.cfg.get("consignes", {})
        return {"listes": {k: v for k, v in (c.get("listes") or {}).items() if k == "PRENOM"},
                "sexe_par_prenom": c.get("sexe_par_prenom"), "annee_collecte": self.cfg.get("annee_collecte")}

    @property
    def fichier(self) -> str:
        return f"{self.sortie}/consignes.csv"

    def choisir_identite(self, t: pd.DataFrame, norm, lire_liste) -> tuple[pd.DataFrame, dict]:
        """Le nom et le prenom sont lus 2 fois : sur la ligne entiere (fl_TAB*) et sur la decoupe serree (fl_identite).
        NOM : la decoupe serree (LS12, 50 FL : 74,7 % contre 72,5 %).
        PRENOM : les 2 d'accord -> garde ; sinon celle qui est dans la liste des prenoms (la plus frequente si les 2 y
        sont) ; sinon la ligne entiere (LS12 : 80,2 % contre 76,9 % pour la decoupe serree).
        Les lectures non retenues sont retirees (elles restent dans lectures.csv)."""
        source_nom = (self.cfg.get("lecture_fl", {}).get("identite") or {}).get("NOM", "identite")
        liste = (self.reglages().get("listes") or {}).get("PRENOM")
        freq = lire_liste(self.fs.cat(self.chemin(liste))) if liste else {}
        ident = t.champ.isin(["NOM", "PRENOM"])
        ligne = ident & t.sujet.str.startswith("fl_TAB")
        serree = ident & (t.sujet == "fl_identite")
        a = {(k, c): v for k, c, v in zip(t.cle[ligne], t.champ[ligne], t.lu[ligne])}
        b = {(k, c): v for k, c, v in zip(t.cle[serree], t.champ[serree], t.lu[serree])}
        retenu, choix = {}, {"prenom_accord": 0, "prenom_par_la_liste": 0, "prenom_ligne": 0}
        for (k, c) in set(a) | set(b):
            if (k, c) not in b:
                retenu[(k, c)] = "ligne"
            elif (k, c) not in a:
                retenu[(k, c)] = "identite"
            elif c == "NOM":
                retenu[(k, c)] = source_nom
            elif norm(a[(k, c)]) == norm(b[(k, c)]):
                retenu[(k, c)] = "ligne"
                choix["prenom_accord"] += 1
            else:
                fa, fb = freq.get(norm(a[(k, c)]), 0), freq.get(norm(b[(k, c)]), 0)
                retenu[(k, c)] = "identite" if fb > fa else "ligne"
                choix["prenom_par_la_liste" if (fa or fb) else "prenom_ligne"] += 1
        garder = [not i or retenu.get((k, c)) == ("ligne" if l else "identite")
                  for i, l, k, c in zip(ident, ligne, t.cle, t.champ)]
        return t[garder].reset_index(drop=True), choix

    def executer(self):
        import re

        from ..lecture.saisie import au_format_fiqual
        from ..lecture.sujets import sujet
        from .consignes import corriger, index_suppressions, lire_liste, norm, parts_masculines, sexe_par_prenom  # noqa: F401

        t = pd.read_csv(io.BytesIO(self.fs.cat(self.autre(LectureFL).fichier)), dtype=str, keep_default_na=False)
        t["lu_brut"] = t["lu"]
        collecte = int(self.cfg.get("annee_collecte") or 2026)
        personnes = t.sujet.str.startswith(("fl_TAB", "fl_identite"))
        ident = personnes & t.champ.isin(["NOM", "PRENOM"])
        for sj in sorted(set(t.loc[ident, "sujet"])):                    # les regles du BI pour le nom et le prenom
            m = ident & (t.sujet == sj)
            f = au_format_fiqual(t.loc[m, ["cle", "champ", "lu"]].copy(), sujet("identite"), collecte)
            t.loc[m, "lu"] = t.loc[m].merge(f[["cle", "champ", "lu"]], on=["cle", "champ"], how="left",
                                            suffixes=("_x", ""))["lu"].fillna("").values
        t.loc[ident & t.lu.map(norm).isin(["VIDE", "ILLISIBLE"]), "lu"] = ""
        t, choix = self.choisir_identite(t, norm, lire_liste)              # 2 lectures du nom et du prenom -> 1
        personnes = t.sujet.str.startswith(("fl_TAB", "fl_identite"))
        ident = personnes & t.champ.isin(["NOM", "PRENOM"])

        def code(v: str) -> str:
            v = norm(v)
            if v in ("", "VIDE", "ILLISIBLE"):
                return ""
            n = re.findall(r"\d+", v)
            return max(n, key=int) if n else v                         # C9 : plusieurs cases -> la plus elevee

        def chiffres(v: str) -> str:
            v = norm(v)
            if v in ("", "VIDE", "ILLISIBLE"):
                return ""
            return v.replace(" ", "") if v.replace(" ", "").isdigit() else v

        cases = (~personnes & (t.champ.eq("CODE") | t.champ.str.match(r"^L\d+$"))) | (personnes & t.champ.isin(["SEXE", "AUTRE_PARENT", "AUTRE_COMMUNE"]))
        t.loc[cases, "lu"] = t.loc[cases, "lu"].map(code)
        nombres = ~cases & ~ident
        t.loc[nombres, "lu"] = t.loc[nombres, "lu"].map(chiffres)
        comptes = {"lignes": len(t), "feuilles": int(t[~personnes].cle.nunique()), "personnes": int(t[personnes].cle.nunique()),
                   "identite": choix}
        r = self.reglages()
        t["corrige"] = False
        for champ, liste in (r.get("listes") or {}).items():
            mots = lire_liste(self.fs.cat(self.chemin(liste)))
            idx = index_suppressions(mots)
            m = personnes & (t.champ == champ)
            avant = t.loc[m, "lu"].map(norm)
            t.loc[m, "lu"] = t.loc[m, "lu"].map(lambda v: corriger(v, mots, idx))
            t.loc[m, "corrige"] = t.loc[m, "lu"] != avant
            comptes[f"{champ}_corriges_par_la_liste"] = int(t.loc[m, "corrige"].sum())
        sp = r.get("sexe_par_prenom")
        if sp:
            parts = parts_masculines(self.fs.cat(self.chemin(sp["liste"])))
            sous = t[personnes].copy()
            sous, n = sexe_par_prenom(sous, parts, "SEXE", "PRENOM", float(sp.get("seuil", 0.95)))
            t.loc[personnes, "lu"] = sous["lu"].values
            comptes["sexe_par_prenom"] = n
        print(f"[consignes_fl] {comptes}")
        if not self.essai:
            self.ecrire(self.fichier, t[["cle", "sujet", "champ", "lu_brut", "lu", "corrige"]].to_csv(index=False).encode())
            print(f"[consignes_fl] ecrit : {self.fichier}")
        return comptes, {"chaque lecture a sa valeur": len(t) > 0}


def egal(lu: str, vrai: str) -> bool:
    if lu.isdigit() and vrai.isdigit():
        return int(lu) == int(vrai)
    return lu == vrai


class ControleFL(Etape):
    nom = "controle_fl"
    bloquante = False

    def entrees(self) -> list[str]:
        return [self.manifeste_de(ConsignesFL)]

    def reglages(self) -> dict:
        return self.cfg.get("lecture_fl", {})

    def executer(self):
        from ..decoupage import stockage
        from ..lecture.comparaison import normaliser
        from ..lecture.verite import POS_CAB, POS_UT, cle
        from .controle import Controle, wilson

        lu = pd.read_csv(io.BytesIO(self.fs.cat(self.autre(ConsignesFL).fichier)), dtype=str).fillna("")
        brut = pd.read_csv(io.BytesIO(self.fs.cat(self.autre(LectureFL).fichier)), dtype=str).fillna("")
        deux = defaultdict(dict)                                           # (personne, champ) -> {ligne: v, serree: v}
        for k, s_, c, v in zip(brut.cle, brut.sujet, brut.champ, brut.lu):
            if c in ("NOM", "PRENOM") and s_.startswith(("fl_TAB", "fl_identite")):
                deux[(k, c)]["serree" if s_ == "fl_identite" else "ligne"] = v
        idx = pd.read_csv(io.BytesIO(self.fs.cat(self.autre(DecoupeFL).index)), dtype=str).fillna("")
        forme = idx.formulaire.iloc[0] if len(idx) else ""
        r, _ = reglages_du_lot(self, self.reglages(), forme)
        type_ligne, cols = str(r["type_ligne"][forme]), r["colonnes"][forme]
        chiffres = r.get("colonnes_chiffres", {}).get(forme, {})
        cols_p = r["personnes"]["colonnes"]
        col_num = int(r["personnes"]["colonne_personne"])
        recu = Controle(self.lot, fs=self.fs, cfg=self.cfg).fiqual_recu()
        if not recu:
            raise SystemExit(f"[controle_fl] LS{self.lot:02d} : pas de Fiqual recu")
        lignes = [x.split("|") for x in stockage.lire_octets(recu).decode("utf-8", "replace").splitlines()]
        fl = {cle(x[POS_UT], x[POS_CAB]): x for x in lignes if x and x[0] == type_ligne}
        pers = {}
        for x in lignes:
            if x and x[0] in cols_p and len(x) > col_num:
                pers[f"{cle(x[POS_UT], x[POS_CAB])}{SEP}P{int(x[col_num]):02d}"] = (x[0], x)

        def propre(v: str) -> str:
            v = normaliser(v)
            if v.replace(" ", "").isdigit():                  # chiffres ecrits case par case : "0 4" -> "04" (consigne)
                v = v.replace(" ", "")
            return "" if v in ("VIDE", "NONE", "NULL") else v

        lus = {(k, s.removeprefix("fl_"), c): propre(v) for k, s, c, v in zip(lu.cle, lu.sujet, lu.champ, lu.lu)}
        res = defaultdict(Counter)
        feuilles = sorted(set(idx.cle))
        for k in feuilles:                                                   # page logement
            ligne = fl.get(k)
            if ligne is None:
                res["_"]["feuille absente du Fiqual"] += 1
                continue
            for q, col in cols.items():                                    # Q01 ou Q11_L3
                qq, champ = (q.split("_")[0], q.split("_")[1]) if "_L" in q else (q, "CODE")
                compare(res[q], lus.get((k, qq, champ), ""), ligne[col].strip() if len(ligne) > col else "")
            for q, col in chiffres.items():
                v = next((lus[(k, q, c)] for c in ("ANNEE", "NOMBRE") if (k, q, c) in lus), "")
                compare(res[f"{q}_ECRIT"], v, ligne[col].strip() if len(ligne) > col else "")
        decoupees = set(idx[idx.element.str.startswith("P")].cle + SEP + idx[idx.element.str.startswith("P")].element)
        for kp in sorted(set(pers) | decoupees):                         # personnes
            if kp.split(SEP)[0] not in set(feuilles):
                continue
            if kp not in pers:
                res["personnes"]["decoupee, pas de ligne au Fiqual"] += 1
                continue
            if kp not in decoupees:
                res["personnes"]["ligne au Fiqual, pas decoupee"] += 1
                continue
            res["personnes"]["presente des deux cotes"] += 1
            tp, x = pers[kp]
            for champ, col in cols_p[tp].items():
                v = lus.get((kp, "identite", champ), lus.get((kp, f"TAB{tp}", champ), ""))
                vrai = x[int(col)].strip() if len(x) > int(col) else ""
                compare(res[f"personne.{champ}"], v, vrai)
                if champ in ("NOM", "PRENOM") and v and vrai and not egal(v, vrai):
                    autre = cols_p[tp].get("PRENOM" if champ == "NOM" else "NOM")
                    res[f"erreurs.{champ}"][type_erreur(v, normaliser(vrai), normaliser(x[int(autre)]) if autre else "")] += 1
                if champ in ("NOM", "PRENOM") and vrai:
                    res[f"deux_lectures.{champ}"][cas_deux_lectures(v, deux.get((kp, champ), {}), vrai, propre)] += 1
        table = []
        for nom, c in sorted(res.items()):
            remplis = c["juste"] + c["faux"] + c["rien lu"] + c["lu, Fiqual vide"]
            bas, haut = wilson(c["juste"], remplis) if remplis else (None, None)
            table.append({"champ": nom, **dict(c), "n_remplis": remplis,
                          "justes_pct": round(100 * c["juste"] / remplis, 1) if remplis else None, "ic_bas": bas, "ic_haut": haut})
        t = pd.DataFrame(table)
        self.ecrire(f"{self.sortie}/champs.csv", t.to_csv(index=False).encode())
        with pd.option_context("display.width", 220, "display.max_columns", 20):
            print(t.to_string(index=False))
        for champ in ("NOM", "PRENOM"):
            c = res.get(f"deux_lectures.{champ}")
            if not c:
                continue
            n = sum(c.values())
            pc = lambda x: f"{100 * x / max(1, n):5.1f} %"                          # noqa: E731
            print(f"\n== {champ} : la valeur retenue contre le Fiqual, et les deux lectures de gemma ({n} personnes)")
            for cas in CAS_DEUX_LECTURES:
                print(f"   {cas:62s} {c.get(cas, 0):>5d}  {pc(c.get(cas, 0))}")
            j, m, u = c.get(CAS_DEUX_LECTURES[0], 0), c.get(CAS_DEUX_LECTURES[1], 0), c.get(CAS_DEUX_LECTURES[2], 0)
            print(f"   -> concordance avec le Fiqual                         {pc(j)}")
            print(f"   -> le meilleur des deux lectures (choix parfait)        {pc(j + m)}")
            print(f"   -> plafond si le Fiqual se trompe dans les cas unanimes {pc(j + m + u)}  (a verifier a l'oeil)")
        log = t[t.champ.str.startswith("Q") & ~t.champ.str.endswith("_ECRIT")]
        comptes = {"formulaire": forme, "feuilles": len(feuilles),
                   "logement_justes_pct": round(100 * log.juste.sum() / max(1, log.n_remplis.sum()), 2) if len(log) else None,
                   "par_champ": {x.champ: x.justes_pct for x in t.itertuples() if x.justes_pct is not None}}
        print(f"[controle_fl] LS{self.lot:02d} {forme} : cases du logement {comptes['logement_justes_pct']} % justes")
        return comptes, {}

    def pieces_mlflow(self) -> dict:
        try:
            return {"controle_fl/champs.csv": self.fs.cat(f"{self.sortie}/champs.csv").decode()}
        except Exception:  # noqa: BLE001
            return {}


def compare(c: Counter, lu: str, vrai: str) -> None:
    if lu == "" and vrai == "":
        c["vide/vide"] += 1
    elif egal(lu, vrai):
        c["juste"] += 1
    elif not lu:
        c["rien lu"] += 1
    elif not vrai:
        c["lu, Fiqual vide"] += 1
    else:
        c["faux"] += 1


def type_erreur(lu: str, vrai: str, autre_champ: str) -> str:
    """Le genre d'une erreur de nom ou de prenom (sans afficher les valeurs)."""
    from .controle import distance

    sans = lambda v: "".join(ch for ch in v if ch not in " -'")            # noqa: E731
    if lu == autre_champ:
        return "nom et prenom inverses"
    if sans(lu) == sans(vrai):
        return "espace, tiret ou apostrophe seulement"
    ml, mv = set(lu.split()), set(vrai.split())
    if ml and mv and (ml < mv or mv < ml):
        return "un mot en plus ou en moins"
    d = distance(lu, vrai)
    return "1 lettre" if d == 1 else "2 lettres" if d == 2 else "3 lettres ou plus"


CAS_DEUX_LECTURES = (
    "retenu = Fiqual",
    "retenu different, mais l'autre lecture de gemma = Fiqual (choix)",
    "les 2 lectures de gemma d'accord, contre le Fiqual (a verifier)",
    "les 2 lectures differentes, aucune = Fiqual",
    "une seule lecture, differente du Fiqual",
)


def cas_deux_lectures(retenu: str, lectures: dict, vrai: str, propre) -> str:
    """Classe une personne (nom ou prenom) d'apres la valeur retenue, les deux lectures de gemma et le Fiqual.
    Les signes (espace, tiret, apostrophe) ne comptent pas, comme dans les consignes C4."""
    import unicodedata

    def cle(v: str) -> str:                       # sans accent (les lectures brutes en ont parfois), sans signes
        v = unicodedata.normalize("NFKD", propre(v)).encode("ascii", "ignore").decode().upper()
        return " ".join(v.replace("-", " ").replace("'", " ").replace(".", " ").split())
    r, f = cle(retenu), cle(vrai)
    if r == f:
        return CAS_DEUX_LECTURES[0]
    vals = [cle(v) for v in lectures.values()]
    if len(vals) < 2:
        return CAS_DEUX_LECTURES[4]
    if f in vals:
        return CAS_DEUX_LECTURES[1]
    if vals[0] == vals[1]:
        return CAS_DEUX_LECTURES[2]
    return CAS_DEUX_LECTURES[3]

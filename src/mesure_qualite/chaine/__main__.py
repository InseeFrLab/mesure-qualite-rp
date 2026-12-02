"""python -m mesure_qualite.chaine <etape|tout> --lot N [--essai] [--refaire] [--espace DOSSIER] [--limite N]

  ingestion    : zips recus -> images/LSNN (originaux intacts, controles)
  gabarit      : gabarit de la feuille de logement, fabrique depuis le PDF vierge et verifie sur le lot
  decoupe_fl   : feuilles de logement -> une decoupe par question et une par personne inscrite (gabarit)
  lecture_fl   : les decoupes FL lues par le lecteur de la chaine (gemma 4), consignes FL (regle C9)
  consignes_fl : consignes de saisie sur les lectures FL (nom, prenom, sexe par le prenom, C9, chiffres)
  controle_fl  : consignes_fl comparees au Fiqual recu, champ par champ (logement et lignes A-D)
  lecture_fl_encre, controle_fl_encre : les cases lues a l'encre, pour COMPARER a gemma
  divergences  : fichier des divergences recu -> references/divergences_LSNN/ (evaluation)
  decoupe      : images -> decoupes des blocs utiles (module decoupage)
  lecture      : decoupes -> lectures du lecteur choisi (gemma 4 aujourd'hui)
  consignes    : lectures -> valeurs au format du Fiqual (consignes de saisie, listes de l'Insee)
  fiqual       : valeurs -> fichier au format Fiqual + a_verifier.csv
  controle     : Fiqual produit compare au Fiqual recu (s'il existe)
  tout         : la PRODUCTION : ingestion, decoupe, lecture, consignes, fiqual
  evaluation   : seulement quand une reference existe (ex. LS12) : divergences, controle

  --espace simulation : toutes les sorties vont sous simulation/ (les fichiers recus restent lus en place)
  --limite 20         : seulement les 20 premiers bulletins (essai court)
  --sujets sexe,diplome : seulement ces sujets (pour lire par paquets ; le cache garde tout)

  bilan --lots 1-12   : rassemble les mesures des lots (par lot et au total) dans resultats/bilan/
  inventaire --lots 1-12 : verifie les lots recus (zips, Fiqual, divergences) sans rien decompresser
  jeu_ocr --lot N     : le jeu d'entrainement OCR d'un lot (une image par ligne de champ + texte attendu)
  jeu_ocr --lots 1-12 : tous ces lots, puis jeux/ocr/lignes.csv (entrainement / validation / test)
"""
import argparse

from .consignes import Consignes
from .controle import Controle
from .decoupe import Decoupe
from .divergences import Divergences
from .etape import configuration
from .fiqual import Fiqual
from .fiqual_fl import FiqualFL
from .gabarit import Gabarit
from .gabarit_bi import GabaritBI
from .ingestion import Ingestion
from .jeu_ocr import JeuOcr
from .jeu_ocr_fl import JeuOcrFL
from .lecture import Lecture
from .lecture_fl import ConsignesFL, ControleFL, DecoupeFL, LectureFL
from .lecture_fl_encre import ControleFLEncre, LectureFLEncre

ETAPES = {"ingestion": Ingestion, "gabarit": Gabarit, "decoupe_fl": DecoupeFL, "lecture_fl": LectureFL, "consignes_fl": ConsignesFL, "controle_fl": ControleFL, "lecture_fl_encre": LectureFLEncre, "controle_fl_encre": ControleFLEncre, "divergences": Divergences, "decoupe": Decoupe, "lecture": Lecture,
          "consignes": Consignes, "fiqual": Fiqual, "gabarit_bi": GabaritBI, "fiqual_fl": FiqualFL, "controle": Controle,
          "jeu_ocr": JeuOcr, "jeu_ocr_fl": JeuOcrFL}
PRODUCTION = ["ingestion", "decoupe", "lecture", "consignes", "fiqual"]
EVALUATION = ["divergences", "controle"]


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m mesure_qualite.chaine", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("etape", choices=[*ETAPES, "tout", "evaluation", "bilan", "inventaire"])
    p.add_argument("--lot", type=int, help="numero du lot, ex. 12")
    p.add_argument("--lots", default="1-12", help="pour bilan : ex. 1-12 ou 1,2,12")
    p.add_argument("--essai", action="store_true", help="compter seulement, sans rien ecrire")
    p.add_argument("--refaire", action="store_true", help="refaire meme si l'etape est deja faite")
    p.add_argument("--espace", default=None, help='dossier ou vont toutes les sorties, ex. "simulation"')
    p.add_argument("--limite", type=int, default=None, help="seulement les N premiers bulletins")
    p.add_argument("--sujets", default=None, help="sujets a lire, separes par des virgules (defaut : chaine.yaml)")
    a = p.parse_args(argv)
    cfg = configuration()
    if a.etape == "bilan":
        return faire_bilan(cfg, a)
    if a.etape == "inventaire":
        return faire_inventaire(cfg, a)
    if a.etape == "jeu_ocr" and a.lot is None:
        return faire_jeu_ocr(cfg, a)
    if a.lot is None:
        p.error("--lot est obligatoire")
    if a.sujets:
        cfg["lecture"]["sujets"] = [s.strip() for s in a.sujets.split(",") if s.strip()]
    noms = {"tout": PRODUCTION, "evaluation": EVALUATION}.get(a.etape, [a.etape])
    if a.essai and len(noms) > 1:
        p.error("--essai s'utilise etape par etape (chaque etape lit la sortie de la precedente)")
    for nom in noms:
        etape = ETAPES[nom](a.lot, cfg=cfg, essai=a.essai, refaire=a.refaire, espace=a.espace, limite=a.limite)
        m = etape.lancer()
        if m.get("statut") == "a_verifier" and not a.essai and etape.bloquante:
            print(f"[{nom}] statut a_verifier : la chaine s'arrete ici (voir le manifeste)")
            raise SystemExit(1)
    if a.etape == "evaluation" and not a.essai:     # tout le lot dans MLflow avant de passer au lot suivant
        from . import suivi_mlflow

        suivi_mlflow.verifier_lot(cfg, a.lot, ETAPES)


def lire_lots(texte: str) -> list[int]:
    lots = []
    for morceau in texte.split(","):
        if "-" in morceau:
            a, b = morceau.split("-")
            lots += list(range(int(a), int(b) + 1))
        elif morceau.strip():
            lots.append(int(morceau))
    return lots


def faire_bilan(cfg, a):
    from .controle import bilan
    from .etape import Etape, connexion

    fs = connexion()
    lots = lire_lots(a.lots)
    t = bilan(fs, cfg, lots, espace=a.espace or "")
    if t.empty:
        print("[bilan] aucune mesure trouvee")
        return
    tot = t[t.lot == "TOTAL"]
    vus = sorted(set(t.lot) - {"TOTAL"})
    print(f"[bilan] lots mesures : {', '.join(vus)}")
    for x in tot.itertuples():
        print(f"[bilan]   {x.champ:28s} {x.taux_pct!s:>6} %  [{x.ic_bas} ; {x.ic_haut}]  n={x.n}")
    e = Etape(0, fs=fs, cfg=cfg, espace=a.espace)
    chemin = e.chemin_sortie(f"resultats/bilan/bilan_LS{min(lots):02d}-{max(lots):02d}.csv")
    csv = t.to_csv(index=False).encode()
    e.ecrire(chemin, csv)
    from . import pages, suivi_mlflow

    page = pages.bilan(t)
    e.ecrire(chemin.replace(".csv", ".html"), page.encode())
    print(f"[bilan] ecrit : {chemin} et .html")
    suivi_mlflow.apres_bilan(cfg, t, lots, csv, page)


def faire_jeu_ocr(cfg, a):
    """Le jeu OCR de chaque lot de --lots (deja fait : pas refait), puis l'assemblage avec les parties."""
    from .etape import Etape, connexion
    from .jeu_ocr import JeuOcr, assembler

    fs = connexion()
    lots = lire_lots(a.lots)
    for lot in lots:
        try:
            JeuOcr(lot, fs=fs, cfg=cfg, essai=a.essai, refaire=a.refaire, espace=a.espace, limite=a.limite).lancer()
        except SystemExit as e:
            print(f"[jeu_ocr] LS{lot:02d} passe : {str(e).splitlines()[0]}")
    if a.essai:
        return
    t = assembler(fs, cfg, lots, espace=a.espace or "")
    if t.empty:
        print("[jeu_ocr] aucun lot pret")
        return
    e = Etape(0, fs=fs, cfg=cfg, espace=a.espace)
    chemin = e.chemin_sortie("jeux/ocr/lignes.csv")
    e.ecrire(chemin, t.to_csv(index=False).encode())
    resume = t.groupby(["partie", "champ"]).size().unstack(fill_value=0)
    print(resume.to_string())
    print(f"[jeu_ocr] {len(t)} lignes au total -> {chemin}")


def faire_inventaire(cfg, a):
    import pandas as pd

    from .etape import Etape, connexion
    from .inventaire import inventaire

    fs = connexion()
    t = inventaire(fs, cfg, lire_lots(a.lots))
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(t.drop(columns=["types"], errors="ignore").to_string(index=False))
    e = Etape(0, fs=fs, cfg=cfg)
    chemin = e.chemin_sortie("resultats/inventaire/inventaire_lots.csv")
    e.ecrire(chemin, t.to_csv(index=False).encode())
    print(f"[inventaire] ecrit : {chemin}")


if __name__ == "__main__":
    main()

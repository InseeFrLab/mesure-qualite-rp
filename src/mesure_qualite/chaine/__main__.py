"""python -m mesure_qualite.chaine <etape|tout> --lot N [--essai] [--refaire] [--espace DOSSIER] [--limite N]

  ingestion    : zips recus -> images/LSNN (originaux intacts, controles)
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
"""
import argparse

from .etape import configuration

from .consignes import Consignes
from .controle import Controle
from .decoupe import Decoupe
from .divergences import Divergences
from .fiqual import Fiqual
from .ingestion import Ingestion
from .lecture import Lecture

ETAPES = {"ingestion": Ingestion, "divergences": Divergences, "decoupe": Decoupe, "lecture": Lecture,
          "consignes": Consignes, "fiqual": Fiqual, "controle": Controle}
PRODUCTION = ["ingestion", "decoupe", "lecture", "consignes", "fiqual"]
EVALUATION = ["divergences", "controle"]


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m mesure_qualite.chaine", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("etape", choices=[*ETAPES, "tout", "evaluation"])
    p.add_argument("--lot", type=int, required=True, help="numero du lot, ex. 12")
    p.add_argument("--essai", action="store_true", help="compter seulement, sans rien ecrire")
    p.add_argument("--refaire", action="store_true", help="refaire meme si l'etape est deja faite")
    p.add_argument("--espace", default=None, help='dossier ou vont toutes les sorties, ex. "simulation"')
    p.add_argument("--limite", type=int, default=None, help="seulement les N premiers bulletins")
    p.add_argument("--sujets", default=None, help="sujets a lire, separes par des virgules (defaut : chaine.yaml)")
    a = p.parse_args(argv)
    cfg = configuration()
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


if __name__ == "__main__":
    main()

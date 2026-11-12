"""python -m mesure_qualite.chaine <etape|tout> --lot N [--essai] [--refaire]

  ingestion    : zips recus -> images/LSNN (originaux intacts, controles)
  divergences  : fichier des divergences recu -> references/divergences_LSNN/
  tout         : les etapes ci-dessus, dans l'ordre
"""
import argparse

from .divergences import Divergences
from .ingestion import Ingestion

ETAPES = {"ingestion": Ingestion, "divergences": Divergences}


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m mesure_qualite.chaine", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("etape", choices=[*ETAPES, "tout"])
    p.add_argument("--lot", type=int, required=True, help="numero du lot, ex. 12")
    p.add_argument("--essai", action="store_true", help="compter seulement, sans rien ecrire")
    p.add_argument("--refaire", action="store_true", help="refaire meme si l'etape est deja faite")
    a = p.parse_args(argv)
    for nom in (ETAPES if a.etape == "tout" else [a.etape]):
        ETAPES[nom](a.lot, essai=a.essai, refaire=a.refaire).lancer()


if __name__ == "__main__":
    main()

"""Demo : la selection tiree au sort par scripts/demo/tirage_demo.py, lue par l'arrivee et la decoupe FL.

Seulement dans un espace (ex. demo) : la chaine des vrais lots (sans espace) n'est jamais concernee.
"""
from __future__ import annotations

import json


def chemin_selection(etape) -> str:
    return etape.chemin_sortie(f"selection/LS{etape.lot:02d}.json")


def lire_selection(etape) -> dict | None:
    if not etape.espace:
        return None
    p = chemin_selection(etape)
    return json.loads(etape.fs.cat(p)) if etape.fs.exists(p) else None

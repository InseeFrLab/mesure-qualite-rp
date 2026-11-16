"""Inventaire des lots recus, SANS RIEN ECRIRE d'autre qu'un tableau : pour chaque lot, les zips (comptes et controles
de l'ingestion en mode essai), le Fiqual recu le plus recent (lignes de type 3 et 1) et les divergences.
Sert a verifier que les lots deposes sont conformes avant de les decompresser.
"""
from __future__ import annotations

import io

import pandas as pd

from .controle import Controle
from .divergences import Divergences, lire_csv
from .ingestion import Ingestion


def inventaire(fs, cfg: dict, lots: list[int]) -> pd.DataFrame:
    from ..lecture.verite import lire_fiqual

    lignes = []
    recu_div = None
    for lot in lots:
        print(f"[inventaire] LS{lot:02d} ...")
        r = {"lot": f"LS{lot:02d}"}
        try:
            ing = Ingestion(lot, fs=fs, cfg=cfg, essai=True)
            zips = ing.entrees()
            r["zips"] = len(zips)
            r["taille_zips_go"] = round(sum(fs.info(z)["size"] for z in zips) / 1e9, 2)
            if zips:
                comptes, controles = ing.executer()
                r["images"] = comptes["images_dans_les_zips"]
                r["BI"] = comptes["bulletins_individuels"]
                r["FL"] = comptes["feuilles_de_logement"]
                r["controles_zips_ok"] = all(controles.values())
                r["types"] = " ".join(f"{k}:{v}" for k, v in comptes["par_type"].items())
        except SystemExit as e:
            r["erreur"] = str(e)[:120]
        c = Controle(lot, fs=fs, cfg=cfg)
        f = c.fiqual_recu()
        r["fiqual"] = f.rsplit("/", 1)[-1] if f else ""
        if f:
            r["fiqual_lignes_BI"] = len(lire_fiqual([f], "3"))
            r["fiqual_lignes_logement"] = len(lire_fiqual([f], "1"))
        try:
            d = Divergences(lot, fs=fs, cfg=cfg)
            if recu_div is None:
                recu_div = lire_csv(fs.cat(d.entrees()[0]))
                recu_div.columns = [str(x).strip().upper().replace(" ", "_") for x in recu_div.columns]
            col = d.reglages().get("colonne_lot", "LS").upper()
            dl = recu_div[recu_div[col].astype(str).str.strip().str.lstrip("0") == str(lot)]
            r["divergences"] = len(dl)
            r["arbitrees"] = int((dl.get("VALEUR_ATTENDUE", pd.Series(dtype=str)).astype(str).str.strip() != "").sum())
        except SystemExit as e:
            r["divergences"] = f"erreur : {e}"[:60]
        if r.get("BI") is not None and r.get("fiqual_lignes_BI") is not None:
            r["BI_egal_fiqual"] = r["BI"] == r["fiqual_lignes_BI"]
        if r.get("FL") is not None and r.get("fiqual_lignes_logement") is not None:
            r["FL_egal_fiqual"] = r["FL"] == r["fiqual_lignes_logement"]
        lignes.append(r)
    return pd.DataFrame(lignes)

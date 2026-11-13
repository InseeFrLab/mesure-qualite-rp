"""Etape 5 : comparer le Fiqual produit au Fiqual recu, quand la campagne en a un (LS12 : oui).

C'est un controle de non-regression de la chaine : la part de valeurs identiques au Fiqual du PMQ,
par champ et par sujet (tous ses champs identiques). Seules les colonnes ecrites par la chaine sont comparees.
Ce n'est pas la mesure de qualite elle-meme (qui juge aussi avec les divergences) ; elle doit en etre proche.
"""
from __future__ import annotations

import json

from .etape import Etape
from .fiqual import Fiqual


def comparer(recu: dict, produit: dict, colonnes: dict[str, int], normaliser, groupes: dict | None = None) -> dict:
    communs = sorted(set(recu) & set(produit))
    res = {"bulletins_recus": len(recu), "bulletins_produits": len(produit), "communs": len(communs)}
    if not communs:
        return res

    def val(lig, i):
        return normaliser(lig[i]) if len(lig) > i else ""

    egal = {c: [val(recu[k], i) == val(produit[k], i) for k in communs] for c, i in colonnes.items()}
    for c, v in egal.items():
        res[f"identiques_{c}_pct"] = round(100 * sum(v) / len(v), 1)
    for g, membres in (groupes or {}).items():
        m = [c for c in membres if c in egal]
        if len(m) > 1:
            tous = [all(egal[c][j] for c in m) for j in range(len(communs))]
            res[f"identiques_sujet_{g}_pct"] = round(100 * sum(tous) / len(tous), 1)
    return res


class Controle(Etape):
    nom = "controle"
    bloquante = False

    def entrees(self) -> list[str]:
        f = self.autre(Fiqual)
        return [f.manifeste_chemin, f.fichier]

    def fiqual_recu(self) -> str | None:
        from ..decoupage import stockage
        from ..decoupage.campagne import lire_configuration, racine_donnees

        c = lire_configuration()
        camp = (c.get("campagnes") or {}).get(self.cfg["controle"]["campagne"].format(lot=self.lot)) or {}
        if not camp.get("fiqual"):
            return None
        return stockage.joindre(stockage.joindre(racine_donnees(c), camp["racine"]), camp["fiqual"])

    def executer(self):
        from ..lecture.comparaison import normaliser
        from ..lecture.sujets import sujet
        from ..lecture.verite import lire_fiqual

        recu = self.fiqual_recu()
        if not recu:
            print(f"[controle] LS{self.lot:02d} : pas de Fiqual recu dans la configuration, rien a comparer")
            return {"compare": False}, {}
        f = self.autre(Fiqual)
        colonnes = json.loads(self.fs.cat(f.manifeste_chemin))["comptes"]["colonnes_ecrites"]
        groupes = {}
        for n in self.cfg["lecture"]["sujets"]:
            s = sujet(n)
            groupes[n] = [k for k in colonnes if k in s.noms_champs or k in {f"{n}.{c}" for c in s.noms_champs}]
        type_ligne = str(f.reglages().get("type_ligne", "3"))
        res = comparer(lire_fiqual([recu], type_ligne), lire_fiqual([self.s3(f.fichier)], type_ligne),
                       colonnes, normaliser, groupes)
        for k, v in res.items():
            print(f"[controle]   {k} : {v}")
        return {"compare": True, **res}, {"tous les bulletins produits sont dans le Fiqual recu": res["communs"] == res["bulletins_produits"]}

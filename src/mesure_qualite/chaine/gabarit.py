"""Etape 0 : le gabarit de la feuille de logement (FL), fabrique et verifie AUTOMATIQUEMENT pour chaque lot.

1. Les PDF vierges de l'annee sont TOUS ceux deposes sous le nom ressources/formulaires/FL_<annee>_<NOM>.pdf (deux en
   2026 : METRO et DOM ; trois ou plus une autre annee : rien a changer). Ils sont reconnus a leur empreinte : un nouveau
   PDF (meme sous le meme nom) donne un nouveau gabarit ; un PDF deja vu reutilise le sien.
2. Gabarit absent : on place les images du scanner sur le formulaire (quelques images du lot), on trouve les cases
   et on les nomme en lisant le texte du PDF (module mesure_qualite.fl.tableaux). Ecrit dans ressources/gabarits/ :
   FL_<annee>_tableaux_<empreinte>.yaml et .png (le gabarit dessine sur le formulaire VIERGE : aucune donnee).
3. Le formulaire de logement du lot est reconnu sur la page logement (LOG), parmi tous les PDF de l'annee ; la page
   logement (ses questions, quel que soit leur nombre) a son propre gabarit par formulaire :
   FL_<annee>_logement_<NOM>_<empreinte>.yaml. Deux formulaires dont la page logement donne le meme gabarit (memes
   questions, memes cases aux memes places) sont equivalents pour la lecture : le lot est traite avec l'un d'eux.
4. Controle sur les vraies images du lot (taux d'encre par case, que des nombres) : seuils dans chaine.yaml.
   Un gabarit n'est enregistre que si TOUS ses controles passent.
Tant que la lecture de la FL n'est pas branchee, l'etape n'arrete pas la chaine (bloquante = False).
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import zipfile
from collections import defaultdict

import numpy as np
import yaml

from .etape import Etape
from .ingestion import Ingestion, suffixe


class Gabarit(Etape):
    nom = "gabarit"
    limitable = False
    bloquante = False         # a passer a True quand la lecture de la FL utilisera ce gabarit

    def formulaires_de(self, annee: int) -> dict[str, str]:
        """Les PDF vierges deposes pour cette annee : nom du formulaire -> chemin ({} s'il en manque).
        Reglage "formulaires" : un motif "dossier/FL_{annee}_*.pdf" (tous les PDF deposes, le nom est ce qui remplace *)
        ou, comme avant, une liste ecrite {nom: chemin}."""
        modeles = self.reglages()["formulaires"]
        if isinstance(modeles, dict):
            chemins = {k: self.chemin(v.format(annee=annee)) for k, v in modeles.items()}
            return chemins if all(self.fs.exists(c) for c in chemins.values()) else {}
        dossier, nom = self.chemin(str(modeles).format(annee=annee)).rsplit("/", 1)
        forme = re.compile("^" + re.escape(nom).replace(r"\*", "(.+)") + "$", re.IGNORECASE)
        trouves = {}
        for c in (self.fs.ls(dossier) if self.fs.exists(dossier) else []):
            m = forme.match(str(c).rstrip("/").rsplit("/", 1)[-1])
            if m:
                trouves[m.group(1).upper()] = str(c)
        return dict(sorted(trouves.items()))

    def annee_formulaires(self) -> int:
        """Annee des PDF vierges utilises : celle de la collecte, sinon la plus recente des 5 annees precedentes."""
        if getattr(self, "_annee_pdf", None) is None:
            annee = int(self.cfg.get("annee_collecte"))
            self._annee_pdf, self._pdfs = annee, {}
            for a in range(annee, annee - 6, -1):
                trouves = self.formulaires_de(a)
                if trouves:
                    self._annee_pdf, self._pdfs = a, trouves
                    break
            if self._annee_pdf != annee:
                print(f"[gabarit] pas de PDF vierge pour {annee} : les formulaires de {self._annee_pdf} sont utilises")
        return self._annee_pdf

    def pdfs(self) -> dict[str, str]:
        annee = self.annee_formulaires()
        if self._pdfs:
            return self._pdfs
        modeles = self.reglages()["formulaires"]
        if isinstance(modeles, dict):                                 # liste ecrite : l'entree absente sera nommee
            return {k: self.chemin(v.format(annee=annee)) for k, v in modeles.items()}
        raise SystemExit(f"[gabarit] aucun PDF vierge de feuille de logement pour {annee - 5} a {annee}\n"
                         f"  -> deposer les formulaires sous {self.chemin(str(modeles).format(annee=annee))}")

    def source_tableaux(self) -> str:
        """Le formulaire dont on lit les tableaux A-D (ils sont identiques dans tous les formulaires de l'annee) :
        celui du reglage formulaire_tableaux s'il est depose, sinon METRO, sinon le premier par ordre alphabetique."""
        noms = list(self.pdfs())
        voulu = self.reglages().get("formulaire_tableaux")
        return voulu if voulu in noms else "METRO" if "METRO" in noms else min(noms)

    def entrees(self) -> list[str]:
        return [*self.pdfs().values(), self.manifeste_de(Ingestion)]

    def echantillon(self, types: set[str], n: int) -> dict[str, list[np.ndarray]]:
        """N images de chaque type, lues dans les zips du lot, en memoire (rien n'est ecrit)."""
        from PIL import Image

        res = defaultdict(list)
        for z in self.autre(Ingestion).entrees():
            with self.fs.open(z, "rb") as fz, zipfile.ZipFile(fz) as zz:
                for nom in zz.namelist():
                    s = suffixe(nom)
                    if s in types and len(res[s]) < n:
                        res[s].append(np.asarray(Image.open(io.BytesIO(zz.read(nom))).convert("L")))
            if all(len(res[t]) >= n for t in types):
                break
        return res

    def gabarit(self, base: str, fabriquer) -> tuple[dict, list[str], bool]:
        """Le gabarit deja fabrique pour ce PDF (relu), sinon fabrique maintenant : (gabarit, problemes, nouveau)."""
        if self.fs.exists(base + ".yaml"):
            print(f"[gabarit] deja fabrique pour ce PDF : {base}.yaml")
            return yaml.safe_load(self.fs.cat(base + ".yaml")), [], False
        gab, problemes = fabriquer()
        for pb in problemes:
            print(f"[gabarit]   PROBLEME {pb}")
        return gab, problemes, True

    def enregistrer(self, base: str, gab: dict, pages, controles: dict, nouveau: bool) -> None:
        if not nouveau or self.essai:
            return
        if all(controles.values()):
            self.ecrire(base + ".yaml", yaml.safe_dump(gab, allow_unicode=True, sort_keys=False, width=200).encode())
            self.ecrire(base + ".png", apercu(pages, gab))
            print(f"[gabarit] ecrit : {base}.yaml et .png")
        else:
            print(f"[gabarit] {base.rsplit('/', 1)[-1]} NON enregistre : un controle ne passe pas")

    def executer(self):
        from ..fl import controle, formulaire, logement, tableaux

        r = self.reglages()
        annee = self.annee_formulaires()
        octets = {k: self.fs.cat(c) for k, c in self.pdfs().items()}
        empreintes = {k: hashlib.md5(o).hexdigest()[:8] for k, o in octets.items()}
        pages = {k: formulaire.pages(o) for k, o in octets.items()}
        n = int(r.get("images_par_type", 200))
        images = self.echantillon(set(tableaux.TYPES) | {logement.TYPE}, n)
        print(f"[gabarit] LS{self.lot:02d} : " + ", ".join(f"{t} {len(v)}" for t, v in sorted(images.items())) + " images")
        sortie = self.chemin(r["sortie"])

        # 1. le formulaire de logement du lot : la page LOG differe entre metropole et outre-mer
        log = formulaire.situer({k: p[:1] for k, p in pages.items()}, images.get(logement.TYPE, [])[:10])
        ecart_log = (log.get("score", 0) - (log.get("score_autre") or 0)) if log else 0
        forme = log.get("formulaire")
        equivalents = []
        if forme and ecart_log < 0.1:        # deux formulaires au meme score : ont-ils la meme page logement ?
            ref_l, _ = logement.fabriquer(octets[forme], log)
            equivalents = sorted(k for k in octets if k != forme and memes_champs(ref_l, logement.fabriquer(octets[k], log)[0]))
            autres = {k: p[:1] for k, p in pages.items() if k != forme and k not in equivalents}
            autre = formulaire.situer(autres, images.get(logement.TYPE, [])[:10]) if autres else {}
            log["score_autre"] = autre.get("score")
            ecart_log = log.get("score", 0) - (log.get("score_autre") or 0)
        print(f"[gabarit] page logement : formulaire {forme} (score {log.get('score')} contre {log.get('score_autre')})"
              + (f" | meme page logement que {', '.join(equivalents)} : equivalents pour la lecture" if equivalents else ""))

        # 2. les tableaux A-D (identiques dans les deux formulaires : on prend celui de reference)
        source = self.source_tableaux()
        base_t = f"{sortie}/FL_{annee}_tableaux_{empreintes[source]}"

        def fab_tableaux():
            positions = {}
            for t in tableaux.TYPES:
                p = formulaire.situer({source: pages[source]}, images.get(t, [])[:10])
                if p:
                    positions[t] = p
                    print(f"[gabarit]   {t} : page {p['page']}, x {p['x']}, y {p['y']}, score {p['score']}")
            g, pb = tableaux.fabriquer(octets[source], positions)
            g.update({"pdf": self.pdfs()[source], "pdf_empreinte": empreintes[source], "fabrique_sur": f"LS{self.lot:02d}"})
            return g, pb

        gab_t, pb_t, nouveau_t = self.gabarit(base_t, fab_tableaux)
        mes_t = controle.mesurer(gab_t, {i + 1: p for i, p in enumerate(pages[source])}, images)
        ctl_t = {"tableaux : gabarit sans probleme (toutes les cases nommees)": not pb_t,
                 **{f"tableaux : {k}": v for k, v in controle.juger(mes_t, r.get("seuils")).items()}}
        self.enregistrer(base_t, gab_t, pages[source], ctl_t, nouveau_t)
        t = mes_t["total"]
        print(f"[gabarit] tableaux : inscrits {t['inscrits']} | avec M/F {t.get('inscrit_avec_MF')} | avec annee "
              f"{t.get('inscrit_avec_annee')} | M et F {t.get('inscrit_MF_les_deux')} | vides avec M/F {t.get('vide_MF')}")

        # 3. la page logement, avec le gabarit du formulaire du lot
        ctl_l, mes_l, gab_l, base_l, nouveau_l, pb_l = {}, {}, {}, None, False, []
        if forme in octets:
            base_l = f"{sortie}/FL_{annee}_logement_{forme}_{empreintes[forme]}"

            def fab_logement():
                g, pb = logement.fabriquer(octets[forme], log)
                g.update({"pdf": self.pdfs()[forme], "pdf_empreinte": empreintes[forme], "formulaire": forme,
                          "fabrique_sur": f"LS{self.lot:02d}"})
                return g, pb

            gab_l, pb_l, nouveau_l = self.gabarit(base_l, fab_logement)
            p = gab_l["types"][logement.TYPE]["position_formulaire"]["page"]
            mes_l = controle.mesurer_logement(gab_l, pages[forme][p - 1], images.get(logement.TYPE, []))
            ctl_l = {"logement : gabarit sans probleme (toutes les cases nommees)": not pb_l,
                     **controle.juger_logement(mes_l, r.get("seuils_logement"))}
            self.enregistrer(base_l, gab_l, pages[forme], ctl_l, nouveau_l)
            q_annee, part_annee = controle.question_annee(mes_l)
            print(f"[gabarit] logement : {mes_l['pages']} pages | une seule case {mes_l['une_seule_case']} | "
                  f"{mes_l.get('premiere_question')} repondue {(mes_l['questions'].get(mes_l.get('premiere_question')) or {}).get('repondue')} | "
                  f"annee ({q_annee}) {part_annee}")

        controles = {"formulaire de logement du lot reconnu (ecart de score >= 0.1)": ecart_log >= 0.1, **ctl_t, **ctl_l}
        self.mesures = {"tableaux": mes_t, "logement": mes_l}
        self.gabs = {"gabarit_tableaux.yaml": gab_t, **({f"gabarit_logement_{forme}.yaml": gab_l} if gab_l else {})}
        if not self.essai:
            self.ecrire(f"{self.sortie}/mesures.json", json.dumps(self.mesures, indent=1).encode())
        comptes = {"formulaire_logement": forme, "score_logement": log.get("score"), "score_logement_autre": log.get("score_autre"),
                   "annee_formulaires": annee, "formulaires": sorted(octets), "formulaires_equivalents": equivalents,
                   "formulaire_tableaux": source,
                   "tableaux": {"gabarit": base_t + ".yaml", "nouveau": nouveau_t, "pdf_empreinte": empreintes[source],
                                "personnes": gab_t.get("personnes"), "cases": sum(len(v["champs"]) for v in gab_t["types"].values()),
                                "problemes": pb_t, "recalage": mes_t["recalage"], "total": t},
                   "logement": {"gabarit": base_l and base_l + ".yaml", "nouveau": nouveau_l, "questions": gab_l.get("questions"),
                                "cases": len(gab_l["types"][logement.TYPE]["champs"]) if gab_l else 0, "problemes": pb_l,
                                "pages": mes_l.get("pages"), "score_median": mes_l.get("score_median"),
                                "une_seule_case": mes_l.get("une_seule_case")}}
        return comptes, controles

    def pieces_mlflow(self) -> dict:
        if not getattr(self, "mesures", None):
            return {}
        return {"gabarit/mesures.json": json.dumps(self.mesures, indent=1),
                **{f"gabarit/{k}": yaml.safe_dump(g, allow_unicode=True, sort_keys=False, width=200) for k, g in self.gabs.items()}}


def memes_champs(a: dict, b: dict, tolerance_px: float = 3.0) -> bool:
    """Deux gabarits de page logement decrivent-ils la meme page : memes cases, memes noms, memes places (a 3 px pres) ?"""
    va, vb = a["types"]["LOG"], b["types"]["LOG"]
    za, zb = {c["id"]: c["zone"] for c in va["champs"]}, {c["id"]: c["zone"] for c in vb["champs"]}
    if not za or set(za) != set(zb):
        return False
    W, H = va["reference"]["largeur"], va["reference"]["hauteur"]
    return all(abs(u - v) * (W if i % 2 == 0 else H) <= tolerance_px for k in za for i, (u, v) in enumerate(zip(za[k], zb[k])))


def apercu(pages: list[np.ndarray], gab: dict) -> bytes:
    """Le gabarit dessine sur le formulaire VIERGE (aucune donnee), en PNG reduit de moitie."""
    from PIL import Image, ImageDraw

    couleur = {"texte": (220, 0, 0), "case": (0, 0, 220), "chiffre": (0, 150, 0), "nombre": (200, 120, 0)}
    num = sorted({v["position_formulaire"]["page"] for v in gab["types"].values()})
    sortie = []
    for n in num:
        im = Image.fromarray(pages[n - 1]).convert("RGB")
        d = ImageDraw.Draw(im)
        for v in gab["types"].values():
            p = v["position_formulaire"]
            if p["page"] != n:
                continue
            W, H = v["reference"]["largeur"], v["reference"]["hauteur"]
            d.rectangle([p["x"], p["y"], p["x"] + W, p["y"] + H], outline=(120, 120, 120), width=2)
            for c in v["champs"]:
                x, y, w, h = c["zone"]
                d.rectangle([p["x"] + x * W, p["y"] + y * H, p["x"] + (x + w) * W, p["y"] + (y + h) * H],
                            outline=couleur.get(c["genre"], (0, 0, 0)), width=3)
        sortie.append(im.resize((im.width // 2, im.height // 2)))
    tout = Image.new("RGB", (max(i.width for i in sortie), sum(i.height for i in sortie)), "white")
    y = 0
    for i in sortie:
        tout.paste(i, (0, y))
        y += i.height
    b = io.BytesIO()
    tout.save(b, format="PNG")
    return b.getvalue()

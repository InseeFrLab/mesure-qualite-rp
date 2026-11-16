"""Les pages HTML de l'evaluation : synthese d'un lot, erreurs d'un lot (avec les vignettes), bilan des lots.

La synthese et le bilan ne contiennent que des taux et des comptes. La page des ERREURS contient des valeurs
et des images reelles : elle reste sur LS3 (bucket et MLflow de LS3), on ne la telecharge pas sur le poste.
"""
from __future__ import annotations

import base64
import html
import io

import pandas as pd

CSS = ("body{font-family:sans-serif;margin:24px;color:#222}h1{font-size:20px}h2{font-size:16px;margin-top:28px}"
       "table{border-collapse:collapse;margin:8px 0}td,th{border:1px solid #ccc;padding:4px 10px;text-align:right}"
       "th{background:#f2f2f2}td:first-child,th:first-child{text-align:left}p.n{color:#555;font-size:13px}"
       "td.t{text-align:left;font-family:monospace}img{max-width:640px;border:1px solid #ddd}"
       "a{color:#3355aa}")

VERITE = ("Verite : A = pas de divergence, valeur du Fiqual recu ; B = divergence arbitree, valeur arbitree ; "
          "C = divergence non arbitree, exclue de la mesure. Intervalle de confiance a 95 % (Wilson).")


def _t(df: pd.DataFrame) -> str:
    return df.to_html(index=False, border=0, na_rep="", float_format=lambda x: f"{x:.1f}") if len(df) else "<p>-</p>"


def _page(titre: str, corps: str) -> str:
    return (f"<html><head><meta charset='utf-8'><title>{html.escape(titre)}</title><style>{CSS}</style></head>"
            f"<body><h1>{html.escape(titre)}</h1>{corps}</body></html>")


def synthese_lot(lot: str, table: pd.DataFrame, sujets: dict, lecture: dict, info: dict) -> str:
    """Taux et comptes seulement : pas de nom, pas d'image."""
    s = pd.DataFrame([{"sujet": g, "n": v["n"], "justes": v["justes"], "taux_pct": v["taux_pct"],
                       "ic_bas": v["ic"][0], "ic_haut": v["ic"][1]} for g, v in sujets.items()])
    lec = pd.DataFrame([{"sujet": k, **{c: v.get(c) for c in ["decoupes", "lues", "echecs", "part_json_ok",
                                                               "secondes_par_appel"]}}
                        for k, v in (lecture or {}).items() if isinstance(v, dict) and "decoupes" in v])
    infos = " | ".join(f"{k} : {html.escape(str(v))}" for k, v in info.items())
    return _page(f"Evaluation {lot}",
                 f"<p class='n'>{infos}</p><p class='n'>{VERITE}</p>"
                 f"<h2>Taux par champ</h2>{_t(table)}"
                 f"<h2>Par sujet : bulletins dont tous les champs sont justes</h2>{_t(s)}"
                 f"<h2>Lecture par le modele</h2>{_t(lec)}")


def vignette(octets: bytes | None, largeur: int = 640) -> str:
    """L'image en ligne dans la page, reduite (JPEG) pour garder une page legere."""
    if not octets:
        return "<i>vignette absente</i>"
    try:
        from PIL import Image

        im = Image.open(io.BytesIO(octets)).convert("L")
        if im.width > largeur:
            im = im.resize((largeur, max(1, round(im.height * largeur / im.width))))
        b = io.BytesIO()
        im.save(b, "JPEG", quality=70)
        return f"<img src='data:image/jpeg;base64,{base64.b64encode(b.getvalue()).decode()}'>"
    except Exception:  # noqa: BLE001
        return "<i>vignette illisible</i>"


def erreurs_lot(lot: str, erreurs: pd.DataFrame, table: pd.DataFrame, lire_vignette, max_par_champ: int = 12) -> str:
    """Pour chaque champ : les genres d'erreurs, puis au plus max_par_champ exemples avec la vignette."""
    corps = [f"<p class='n'>Donnees reelles : cette page reste sur LS3. {VERITE}</p>"
             "<p class='n'>Colonnes : produit = ce que la chaine a mis dans le Fiqual ; lu par le modele = sa reponse "
             "avant les consignes ; attendu = la verite. Genre : manquant, en trop, proche (1-2 lettres) ou different. "
             "Beaucoup d'erreurs « proche » : lecture fine (liste, consigne). Beaucoup de « different » ou de deux "
             "mots : cadrage de la vignette. Beaucoup de « manquant » : zone vide ou consigne.</p>"]
    if not len(erreurs):
        return _page(f"Erreurs {lot}", "".join(corps) + "<p>Aucune erreur.</p>")
    genres = (erreurs.pivot_table(index="champ", columns="genre", values="cle", aggfunc="count", fill_value=0)
              .reset_index())
    genres = table[["champ", "n", "taux_pct"]].merge(genres, on="champ", how="right").sort_values("taux_pct")
    liens = genres.assign(champ=[f"<a href='#{html.escape(c)}'>{html.escape(c)}</a>" for c in genres.champ])
    corps.append("<h2>Genres d'erreurs par champ (du plus faible au plus fort)</h2>"
                 + liens.to_html(index=False, border=0, escape=False, float_format=lambda x: f"{x:.1f}"))
    for champ in genres.champ:
        e = erreurs[erreurs.champ == champ]
        corps.append(f"<h2 id='{html.escape(champ)}'>{html.escape(champ)} : {len(e)} erreurs"
                     f"{f', {max_par_champ} montrees' if len(e) > max_par_champ else ''}</h2><table>"
                     "<tr><th>cle</th><th>produit</th><th>lu par le modele</th><th>attendu</th><th>source</th>"
                     "<th>genre</th><th>vignette</th></tr>")
        for x in e.head(max_par_champ).itertuples():
            corps.append(f"<tr><td class='t'>{html.escape(str(x.cle))}</td><td class='t'>{html.escape(x.produit)}</td>"
                         f"<td class='t'>{html.escape(str(getattr(x, 'lu_modele', '') or ''))}</td>"
                         f"<td class='t'>{html.escape(x.attendu)}</td><td>{x.source}</td><td>{x.genre}</td>"
                         f"<td>{vignette(lire_vignette(x.cle, x.champ))}</td></tr>")
        corps.append("</table>")
    return _page(f"Erreurs {lot}", "".join(corps))


def bilan(t: pd.DataFrame) -> str:
    """Le bilan des lots : taux par champ (lignes) et par lot (colonnes), puis le total avec son intervalle."""
    if not len(t):
        return _page("Bilan", "<p>Aucun lot mesure.</p>")
    tableau = t.pivot_table(index="champ", columns="lot", values="taux_pct", sort=False).reset_index()
    tot = t[t.lot == "TOTAL"][["champ", "n", "justes", "taux_pct", "ic_bas", "ic_haut", "n_A", "n_B", "n_C"]]
    faits = sorted(set(t.lot) - {"TOTAL"})
    return _page(f"Bilan gemma 4 : {len(faits)} lot(s) mesure(s)",
                 f"<p class='n'>Lots : {' '.join(faits)}. {VERITE}</p>"
                 f"<h2>Total, par champ</h2>{_t(tot.sort_values('taux_pct'))}"
                 f"<h2>Taux par champ et par lot (%)</h2>{_t(tableau)}")

"""Etape 3 : les consignes de saisie du PMQ appliquees aux lectures, en trois couches :
  1. lecture/saisie.py (inchange) pour les sujets qui y ont des regles (identite, sexe, naissance, adresse) ;
  2. pour les autres, des regles PAR TYPE de champ (configs/chaine.yaml, consignes.regles) :
     cases -> le code de la case (chiffre lu, ou libelle -> code d'apres l'aide du champ ; plusieurs cases -> regle
     du champ, "max" par defaut), lieu -> commune(), departement -> departement(), pays -> pays(valeur, departement) ;
  3. les filtres du questionnaire (consignes.filtres) : un champ est mis a blanc si la question devait etre sautee ;
puis les listes de l'Insee avec la regle prudente : un mot absent de la liste n'est remplace que
s'il a UN SEUL voisin a une lettre pres dans la liste ; sinon il est garde tel quel.

Sortie : resultats/LSNN/consignes/consignes.csv : cle, scan, sujet, champ, lu_brut, lu_consigne, lu, dans_liste, corrige.
"""
from __future__ import annotations

import io
import re
import unicodedata
import zipfile
from collections import defaultdict

import pandas as pd

from .etape import Etape
from .lecture import Lecture

ABSTENTIONS = ("", "VIDE", "ILLISIBLE")


# ---- listes de l'Insee (fonctions pures, testees) ----
def norm(s) -> str:
    s = "" if s is None or (isinstance(s, float) and pd.isna(s)) else str(s)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().upper().strip()
    return re.sub(r"\s+", " ", s)


def lire_liste(octets: bytes) -> dict[str, float]:
    """{mot: frequence} a partir d'un zip Insee (colonne du mot, colonnes numeriques = effectifs)."""
    z = zipfile.ZipFile(io.BytesIO(octets))
    interne = next(n for n in z.namelist() if n.lower().endswith((".csv", ".txt")))
    brut = z.read(interne)
    df = None
    for enc in ("utf-8", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(brut), sep=None, engine="python", encoding=enc, dtype=str)
            break
        except UnicodeDecodeError:
            continue
    cols = list(df.columns)
    connus = [c for c in cols if c.upper() in ("PRENOM", "PREUSUEL", "NOM")]
    col_mot = connus[0] if connus else cols[0]
    num = [c for c in cols if c != col_mot and pd.to_numeric(df[c], errors="coerce").notna().mean() > 0.9
           and c.upper() not in ("SEXE", "PERIODE", "ANNAIS", "DPT", "REG")]
    df["_f"] = df[num].apply(pd.to_numeric, errors="coerce").fillna(0).sum(axis=1) if num else 1
    df["_m"] = df[col_mot].map(norm)
    df = df[df._m.str.match(r"^[A-Z][A-Z' -]*$") & ~df._m.str.startswith(("AUTRES", "_"))]
    mots: dict[str, float] = defaultdict(float)
    for m, f in df.groupby("_m")["_f"].sum().items():   # les prenoms composes comptent aussi mot par mot
        for w in re.split(r"[ '-]+", m):
            if len(w) >= 2:
                mots[w] += f
    return dict(mots)


def index_suppressions(mots) -> dict[str, set]:
    idx: dict[str, set] = defaultdict(set)
    for w in mots:
        idx[w].add(w)
        for i in range(len(w)):
            idx[w[:i] + w[i + 1:]].add(w)
    return idx


def distance1(a: str, b: str) -> bool:
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    if len(a) > len(b):
        a, b = b, a
    return any(b[:i] + b[i + 1:] == a for i in range(len(b)))


def corriger_mot(w: str, mots, idx) -> str:
    """Regle prudente : remplace seulement s'il y a un voisin unique a une lettre pres."""
    if len(w) < 3 or w in mots or not w.isalpha():
        return w
    cand = set(idx.get(w, set()))
    for i in range(len(w)):
        cand |= idx.get(w[:i] + w[i + 1:], set())
    cand = sorted(c for c in cand if distance1(w, c))
    return cand[0] if len(cand) == 1 else w


def corriger(texte, mots, idx) -> str:
    t = norm(texte)
    if t in ABSTENTIONS:
        return t
    return re.sub(r"[A-Z]+", lambda m: corriger_mot(m.group(0), mots, idx), t)


def dans_liste(texte, mots) -> bool:
    t = norm(texte)
    return t not in ABSTENTIONS and all(w in mots for w in re.findall(r"[A-Z]+", t) if len(w) >= 2)


# ---- regles par type de champ et filtres (fonctions pures, testees) ----
def modalites(aide: str) -> list[tuple[str, str]]:
    """'1 marie, 2 pacse, 3 concubinage...' -> [('1', 'MARIE'), ('2', 'PACSE'), ...] (libelles de l'aide du champ)."""
    return [(c, l.strip()) for c, l in re.findall(r"(\d+)\s+(?:SI\s+)?([A-Z][A-Z' ]*)", norm(aide))]


def code_case(valeur, mods: list[tuple[str, str]], plusieurs: str = "max") -> str:
    """Ce que le modele a rendu pour une question a cases -> le code de la case.
    '1 MARIE' -> '1' ; 'VIDE VIDE 3' -> '3' ; 'MARIE' -> '1' (par le libelle) ; '05 07' -> '07' si plusieurs=max."""
    v = norm(valeur)
    if v in ABSTENTIONS:
        return v
    nums = re.findall(r"\d+", v)
    if len(nums) == 1:
        return nums[0]
    if len(nums) > 1:
        if plusieurs == "premier":
            return nums[0]
        if plusieurs == "a_verifier":
            return "ILLISIBLE"
        return max(nums, key=int)
    texte = " ".join(re.sub(r"[^A-Z' ]", " ", re.sub(r"\bVIDE\b", " ", v)).split())
    if not texte:                                   # 'VIDE, VIDE' : aucune case cochee
        return "VIDE"
    cand = {c for c, l in mods if l == texte or l.startswith(texte) or texte in l.split()}
    return cand.pop() if len(cand) == 1 else "ILLISIBLE"   # un texte sans code : jamais recopie tel quel


def est_departement(d) -> bool:
    """Un numero de departement francais (01-95, 2A, 2B, 971-976) ; 99 = etranger."""
    d = norm(d)
    return bool(re.fullmatch(r"(0[1-9]|[1-8]\d|9[0-5]|2A|2B|97[1-6])", d))


def appliquer_vider_si(t: pd.DataFrame, vider_si: dict) -> tuple[pd.DataFrame, int]:
    """vider_si : champ (ou sujet.champ) -> {autre_champ: [valeurs]} ; le champ est mis a blanc si l'autre champ a
    l'une de ces valeurs (ex. commune du lieu de travail vide quand ILT = 1 : la personne travaille la ou elle reside).
    Une condition sur un champ absent (pas encore lu) ne vide rien."""
    if not vider_si:
        return t, 0
    t = t.copy()
    valeurs = {}
    for k, s, c, v in zip(t.cle, t.sujet, t.champ, t.lu):
        valeurs[(k, c)] = valeurs[(k, f"{s}.{c}")] = norm(v).lstrip("0")
    blancs, nouveaux = 0, []
    for k, s, c, v in zip(t.cle, t.sujet, t.champ, t.lu):
        cond = vider_si.get(f"{s}.{c}") or vider_si.get(c)
        if cond and norm(v) not in ("", "VIDE") and any(valeurs.get((k, a)) in {str(x).lstrip("0") for x in vals}
                                                        for a, vals in cond.items()):
            nouveaux.append("")
            blancs += 1
        else:
            nouveaux.append(v)
    t["lu"] = nouveaux
    return t, blancs


# ---- communes a arrondissements (consignes de saisie : Paris, Lyon, Marseille) ----
VILLES_ARR = {"PARIS": ("75", 20), "MARSEILLE": ("13", 16), "LYON": ("69", 9)}
ROMAINS = {"I": 1, "V": 5, "X": 10}


def romain(s: str) -> int | None:
    if not s or any(c not in ROMAINS for c in s):
        return None
    n, prec = 0, 0
    for c in reversed(s):
        v = ROMAINS[c]
        n, prec = (n - v, prec) if v < prec else (n + v, v)
    return n


def forme_arrondissement(ville: str, n: int) -> str:
    return f"{ville} {n}{'ER' if n == 1 else 'E'} ARRONDISSEMENT"


def commune_arrondissement(valeur) -> tuple[str, str, bool] | None:
    """-> (commune au format du dictionnaire, departement, ecrit en code postal) pour une commune a arrondissement
    reconnue, sinon None (C11, C13 exemple 1f)."""
    v = norm(valeur).replace("-", " ").replace(".", " ")
    v = re.sub(r"\s+", " ", v).strip()
    m = re.fullmatch(r"(75|13|69)(\d{3})", v)                       # un code postal seul
    if m:
        dep, num = m.group(1), int(m.group(2))
        ville = {"75": "PARIS", "13": "MARSEILLE", "69": "LYON"}[dep]
        n = 16 if (dep == "75" and num == 116) else num
        return (forme_arrondissement(ville, n), dep, True) if 1 <= n <= VILLES_ARR[ville][1] else None
    m = re.fullmatch(r"(PARIS|MARSEILLE|LYON) (\d{1,2}|[IVX]+) ?(ER|ERE|E|EME|IEME|EM)?( ARR\w*)?", v)
    if not m:
        return None
    ville, num = m.group(1), m.group(2)
    n = int(num) if num.isdigit() else romain(num)
    if not n or not 1 <= n <= VILLES_ARR[ville][1]:
        return None
    return forme_arrondissement(ville, n), VILLES_ARR[ville][0], False


def appliquer_arrondissements(t: pd.DataFrame, champs: dict) -> tuple[pd.DataFrame, int]:
    """champs : commune (ou sujet.commune) -> son departement. Reecrit la commune au format du dictionnaire.
    C11 : seul un code postal ecrit dans la zone commune remplit le departement, et seulement s'il est vide
    (le departement reste sinon celui ecrit par la personne, meme faux : exemple 1e)."""
    if not champs:
        return t, 0
    t = t.copy()
    pos = {}
    for i, (k, s, c) in enumerate(zip(t.cle, t.sujet, t.champ)):
        pos[(k, c)] = pos[(k, f"{s}.{c}")] = i
    lu, n = list(t.lu), 0
    for i, (k, s, c) in enumerate(zip(t.cle, t.sujet, t.champ)):
        dep_champ = champs.get(f"{s}.{c}") or champs.get(c)
        if not dep_champ:
            continue
        r = commune_arrondissement(lu[i])
        if r is None or r[0] == norm(lu[i]):
            continue
        lu[i], n = r[0], n + 1
        j = pos.get((k, dep_champ))
        if r[2] and j is not None and norm(lu[j]) in ABSTENTIONS:
            lu[j] = r[1]
    t["lu"] = lu
    return t, n


def parts_masculines(octets: bytes) -> dict[str, float]:
    """Fichier des prenoms de l'Insee (zip) -> {PRENOM: part des naissances de garcons (sexe 1)}."""
    z = zipfile.ZipFile(io.BytesIO(octets))
    interne = next(n for n in z.namelist() if n.lower().endswith((".csv", ".txt")))
    brut = z.read(interne)
    df = None
    for enc in ("utf-8", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(brut), sep=None, engine="python", encoding=enc, dtype=str)
            break
        except UnicodeDecodeError:
            continue
    df.columns = [str(c).strip().lower() for c in df.columns]
    col_p = next(c for c in df.columns if "pren" in c or c == "preusuel")
    col_s = next(c for c in df.columns if "sexe" in c)
    col_n = next((c for c in df.columns if c in ("valeur", "nombre", "nb", "effectif")), None)
    df["_n"] = pd.to_numeric(df[col_n], errors="coerce").fillna(0) if col_n else 1.0
    df["_p"] = df[col_p].map(norm)
    df = df[df._p.str.match(r"^[A-Z][A-Z' -]*$") & ~df._p.str.startswith(("AUTRES", "_"))]
    tab = df.groupby(["_p", col_s])["_n"].sum().unstack(fill_value=0)
    if "1" not in tab.columns:
        return {}
    tot = tab.sum(axis=1)
    return {p: float(h / n) for p, h, n in zip(tab.index, tab["1"], tot) if n > 0}


def sexe_par_prenom(t: pd.DataFrame, parts: dict, champ="SEXE", prenom="PRENOM", seuil=0.95) -> tuple[pd.DataFrame, int]:
    """Case du sexe vide -> sexe deduit du (premier) prenom, s'il est sans ambiguite (part >= seuil). Comme la saisie
    (verifie sur LS12 : 51 justes, 2 faux sur 53 prenoms decidables)."""
    t = t.copy()
    prenoms = {k: norm(v) for k, c, v in zip(t.cle, t.champ, t.lu) if c == prenom}
    n, nouveaux = 0, []
    for k, c, v in zip(t.cle, t.champ, t.lu):
        if c == champ and norm(v) in ("", "VIDE"):
            p = prenoms.get(k, "")
            mots = [w for w in re.split(r"[ ]+", p) if w]
            h = parts.get(mots[0]) if mots else None
            if h is None and mots:
                h = parts.get(mots[0].split("-")[0])
            if h is not None and (h >= seuil or h <= 1 - seuil):
                nouveaux.append("1" if h >= seuil else "2")
                n += 1
                continue
        nouveaux.append(v)
    t["lu"] = nouveaux
    return t, n


def appliquer_regles(t: pd.DataFrame, champs: dict, regles: dict, fonctions: dict) -> pd.DataFrame:
    """t : cle, sujet, champ, lu. champs : (sujet, champ) -> (type, aide). Modifie "lu" des sujets sans regle propre."""
    deja = set(regles.get("sujets_deja_traites") or [])
    par_type = regles.get("par_type") or {}
    plusieurs = regles.get("plusieurs_cases") or {}
    pays = regles.get("pays") or {}
    si_dep = regles.get("pays_si_departement")
    garder_france = set(regles.get("pays_garder_france") or [])
    t = t.copy()
    valeurs = {(k, c): v for k, c, v in zip(t.cle, t.champ, t.lu)}
    nouveaux = []
    for k, s, c, v in zip(t.cle, t.sujet, t.champ, t.lu):
        if s in deja or (s, c) not in champs:
            nouveaux.append(v)
            continue
        typ, aide = champs[(s, c)]
        if c in pays:
            d = fonctions["departement"](valeurs.get((k, pays[c]), ""))
            if si_dep and est_departement(d):       # departement francais donne -> pays = FRANCE (comme la saisie)
                nouveaux.append(si_dep)
            elif c in garder_france and norm(v).startswith("FRANCE"):   # FRANCE ecrit : garde tel quel (saisie LS12)
                nouveaux.append("FRANCE")
            else:
                nouveaux.append(fonctions["pays"](v, d))
            continue
        regle = par_type.get(typ)
        if regle == "code":
            nouveaux.append(code_case(v, modalites(aide), plusieurs.get(c, "max")))
        elif regle in fonctions:
            nouveaux.append(fonctions[regle](v))
        else:
            nouveaux.append(norm(v))
    t["lu"] = nouveaux
    return t


def appliquer_filtres(t: pd.DataFrame, filtres: dict) -> tuple[pd.DataFrame, int]:
    """filtres : champ -> {autre_champ: [valeurs admises]}. Le champ est mis a blanc si la condition n'est pas remplie."""
    if not filtres:
        return t, 0
    t = t.copy()
    valeurs = {(k, c): norm(v) for k, c, v in zip(t.cle, t.champ, t.lu)}
    blancs = 0
    nouveaux = []
    for k, c, v in zip(t.cle, t.champ, t.lu):
        cond = filtres.get(c)
        if cond and not all(valeurs.get((k, a), "").lstrip("0") in {str(x).lstrip("0") for x in admis}
                            for a, admis in cond.items()) and norm(v) not in ("", "VIDE"):
            nouveaux.append("")
            blancs += 1
        else:
            nouveaux.append(v)
    t["lu"] = nouveaux
    return t, blancs


# ---- lieux : remettre chaque information dans son champ (consignes C11, C12, C14, CP17 ; fonctions pures, testees) ----
OUTRE_MER = {"971": "GUADELOUPE", "972": "MARTINIQUE", "973": "GUYANE", "974": "LA REUNION",
             "975": "SAINT PIERRE ET MIQUELON", "976": "MAYOTTE", "977": "SAINT BARTHELEMY", "978": "SAINT MARTIN",
             "984": "TERRES AUSTRALES", "986": "WALLIS ET FUTUNA", "987": "POLYNESIE FRANCAISE",
             "988": "NOUVELLE CALEDONIE", "989": "ILES CLIPPERTON"}          # CP17 : liste des DROM et COM
ETATS_VILLES = {"LUXEMBOURG", "ANDORRE", "MONACO", "SAINT MARIN", "VATICAN", "PANAMA", "GUATEMALA", "BELIZE",
                "DJIBOUTI", "KOWEIT", "SINGAPOUR"}                         # CP17 : commune ET pays


def cle_lieu(s) -> str:
    """Forme de comparaison d'un libelle de lieu (comme les dictionnaires de la saisie : L ABERGEMENT, SAINT ...)."""
    s = re.sub(r"[^A-Z0-9]+", " ", norm(s)).strip()
    s = re.sub(r"(^| )STE( |$)", r"\1SAINTE\2", s)
    return re.sub(r"(^| )ST( |$)", r"\1SAINT\2", s)


def _texte(octets: bytes) -> list[str]:
    try:
        t = octets.decode("utf-8")
    except UnicodeDecodeError:
        t = octets.decode("latin-1")
    return [x.strip() for x in t.replace("\r", "\n").split("\n") if x.strip()]


def lire_communes(octets: bytes) -> dict[str, set[str]]:
    """Dictionnaire des communes de la saisie (DEP|code_dep|code_commune|ncc2) -> {libelle: {codes departement}}."""
    res = defaultdict(set)
    for x in _texte(octets)[1:]:
        morceaux = x.split("|")
        if len(morceaux) >= 4 and morceaux[3]:
            res[cle_lieu(morceaux[3])].add(morceaux[1].strip())
    return dict(res)


def lire_pays(octets: bytes) -> set[str]:
    """Dictionnaire des pays de la saisie (un pays par ligne, en-tete « pays »)."""
    return {cle_lieu(x) for x in _texte(octets) if x.strip().lower() != "pays"}


def _vide(v) -> bool:
    return norm(v) in ABSTENTIONS


def retablir_lieu(commune, dep, dep_brut, pays, communes: dict, pays_connus: set) -> tuple[str, str, str, list]:
    """Une commune, un departement (deja au format), le departement LU (brut) et un pays -> les memes, chacun dans son
    champ, et la liste des regles appliquees :
      pays_dans_commune  (C11, CP17) : un pays du dictionnaire ecrit dans la commune -> PAYS ; commune a blanc,
                                       sauf les 11 Etats-villes (gardes dans les deux champs) ;
      commune_outre_mer  (C12, C13)  : 97 / 98 lus (case DOM non lue) -> 3e chiffre d'apres la commune, sans
                                       ambiguite ; jamais deduit de la seule commune (C11 : departement saisi) ;
      pays_outre_mer     (CP17)      : departement d'outre-mer et pays vide -> PAYS = libelle du territoire.
    Le dictionnaire n'est utilise que sans ambiguite (C14) ; sinon rien ne change."""
    regles = []
    kc = "" if _vide(commune) else cle_lieu(commune)
    noms_om = set(OUTRE_MER.values())
    if kc and _vide(pays) and kc in pays_connus and kc not in noms_om:
        pays = kc
        if kc not in ETATS_VILLES:
            commune, kc = "", ""
        regles.append("pays_dans_commune")
    if kc and _vide(dep):
        codes = communes.get(kc, set())
        om = {x for x in codes if x in OUTRE_MER}
        lus = re.sub(r"\D", "", norm(dep_brut))[:2]
        choix = None                    # jamais deduit de la seule commune (C11 ; LS01 : 68 faux sur 83)
        if lus in ("97", "98"):
            cand = {x for x in om if x.startswith(lus)}
            choix = next(iter(cand)) if len(cand) == 1 else None
        if choix:
            dep = choix
            regles.append("commune_outre_mer")
    if str(dep).strip() in OUTRE_MER and _vide(pays):
        pays = OUTRE_MER[str(dep).strip()]
        regles.append("pays_outre_mer")
    return commune, dep, pays, regles


def retablir_lieux(t: pd.DataFrame, groupes: dict, communes: dict, pays_connus: set) -> tuple[pd.DataFrame, dict]:
    """t : cle, sujet, champ, lu, lu_brut. groupes : sujet -> (champ commune, champ departement, champ pays)."""
    t = t.copy()
    comptes = defaultdict(int)
    for nom_sujet, (cc, dc, pc) in groupes.items():
        sous = t[t.sujet == nom_sujet]
        ou = {(k, ch): i for i, k, ch in zip(sous.index, sous.cle, sous.champ)}
        for k in sous.cle.unique():
            ic, idep, ip = ou.get((k, cc)), ou.get((k, dc)), ou.get((k, pc))
            if ic is None or idep is None or ip is None:
                continue
            c, d, p, r = retablir_lieu(t.at[ic, "lu"], t.at[idep, "lu"], t.at[idep, "lu_brut"], t.at[ip, "lu"],
                                       communes, pays_connus)
            if r:
                t.at[ic, "lu"], t.at[idep, "lu"], t.at[ip, "lu"] = c, d, p
                for x in r:
                    comptes[f"{nom_sujet}.{x}"] += 1
    return t, dict(comptes)


# ---- commune la plus proche dans le departement ecrit (consignes C13, algorithme general ; fonctions pures, testees) ----
# Mesure sur les 12 lots (commune de naissance, face au prestataire) : 68,7 % -> 79,1 %, 1 306 devenues justes, 30 abimees.
NE_PAS_CODER = {"98", "99", "984", "985", "986", "987", "988", "989"}     # C13 : departements pour lesquels on ne code pas


def cle_dep(d) -> str:
    """Departement tel qu'il est saisi : 2 -> 02, 976 -> 976, 2a -> 2A."""
    d = re.sub(r"\s+", "", str(d or "")).upper()
    return d.zfill(2) if d.isdigit() else d


def ecart(a: str, b: str, maxi: int) -> int:
    """Nombre de caracteres a changer, ajouter ou retirer pour passer de a a b ; maxi + 1 des qu'on depasse maxi."""
    if abs(len(a) - len(b)) > maxi:
        return maxi + 1
    avant = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        ligne = [i]
        for j, cb in enumerate(b, 1):
            ligne.append(min(avant[j] + 1, ligne[-1] + 1, avant[j - 1] + (ca != cb)))
        if min(ligne) > maxi:
            return maxi + 1
        avant = ligne
    return avant[-1]


def communes_par_departement(octets: bytes) -> dict[str, dict[str, str]]:
    """Dictionnaire des communes de la saisie (DEP|code_dep|code_commune|ncc2) -> {departement saisi : {cle : libelle}}."""
    res = defaultdict(dict)
    for x in _texte(octets)[1:]:
        m = x.split("|")
        if len(m) >= 4 and m[3].strip():
            res[cle_dep(m[0])].setdefault(cle_lieu(m[3]), m[3].strip().upper())
    return dict(res)


def commune_proche(commune, dep, par_dep: dict, maxi: int = 2) -> str | None:
    """Le libelle du dictionnaire a ecrire a la place de la commune lue, ou None si on ne change rien.
    On ne cherche que dans le departement ecrit. Si la commune lue n'y existe pas, on prend la commune la plus proche
    (maxi caracteres d'ecart au plus), seulement si elle est SEULE a cette distance (C13 : sans ambiguite).
    Departement vide, inconnu, etranger ou d'outre-mer non code (NE_PAS_CODER) : on ne change rien."""
    if _vide(commune) or _vide(dep):
        return None
    d = cle_dep(dep)
    noms = None if d in NE_PAS_CODER else par_dep.get(d)
    k = cle_lieu(commune)
    if not noms or not k or k in noms:
        return None
    par_ecart = defaultdict(set)
    for cle, libelle in noms.items():
        e = ecart(k, cle, maxi)
        if e <= maxi:
            par_ecart[e].add(libelle)
    if not par_ecart:
        return None
    proches = par_ecart[min(par_ecart)]
    return next(iter(proches)) if len(proches) == 1 else None


def rapprocher_communes(t: pd.DataFrame, groupes: dict, par_dep: dict, maxi: int = 2) -> tuple[pd.DataFrame, dict]:
    """t : cle, sujet, champ, lu (+ corrige). groupes : sujet -> (champ commune, champ departement).
    Remplace la commune par celle du dictionnaire quand commune_proche en trouve une ; compte les remplacements."""
    t = t.copy()
    comptes = defaultdict(int)
    for nom_sujet, champs in groupes.items():
        cc, dc = champs[0], champs[1]
        sous = t[t.sujet == nom_sujet]
        ou = {(k, ch): i for i, k, ch in zip(sous.index, sous.cle, sous.champ)}
        for k in sous.cle.unique():
            ic, idep = ou.get((k, cc)), ou.get((k, dc))
            if ic is None or idep is None:
                continue
            nouveau = commune_proche(t.at[ic, "lu"], t.at[idep, "lu"], par_dep, maxi)
            if nouveau:
                t.at[ic, "lu"] = nouveau
                if "corrige" in t.columns:
                    t.at[ic, "corrige"] = True
                comptes[f"{nom_sujet}.{cc}"] += 1
    return t, dict(comptes)


# --- villages -> communes (consignes de saisie, « algorithme Mayotte ») ----------------------------------------------
_ODS_T, _ODS_X = "{urn:oasis:names:tc:opendocument:xmlns:table:1.0}", "{urn:oasis:names:tc:opendocument:xmlns:text:1.0}"


def lignes_ods(octets: bytes) -> list[list[str]]:
    """Les lignes non vides de la feuille la plus large d'un classeur .ods (lu sans bibliotheque supplementaire)."""
    import xml.etree.ElementTree as ET

    racine = ET.fromstring(zipfile.ZipFile(io.BytesIO(octets)).read("content.xml"))
    feuilles = []
    for feuille in racine.iter(_ODS_T + "table"):
        lignes = []
        for r in feuille.iter(_ODS_T + "table-row"):
            cases = []
            for c in r.findall(_ODS_T + "table-cell"):
                texte = " ".join("".join(p.itertext()) for p in c.iter(_ODS_X + "p")).strip()
                cases += [texte] * min(int(c.get(_ODS_T + "number-columns-repeated", 1)), 30)
            while cases and not cases[-1]:
                cases.pop()
            if cases:
                lignes.append(cases)
        feuilles.append(lignes)
    return max(feuilles, key=lambda f: max((len(x) for x in f), default=0), default=[])


def cle_village(s) -> str:
    """Forme de comparaison d'un nom de village : celle des dictionnaires, sans les espaces (M'TSAMOUDOU = MTSAMOUDOU)."""
    return cle_lieu(s).replace(" ", "")


def table_villages(lignes: list[list[str]]) -> dict[str, str]:
    """Table officielle de passage -> {cle d'un village, d'une de ses variantes ou d'une commune : COMMUNE}.
    Colonnes attendues : COMMUNE (ecrite sur la premiere ligne de chaque commune), puis une ou plusieurs colonnes
    « Libelle village ... » (plusieurs orthographes separees par une virgule, « ou », / ou ;)."""
    debut = next((i for i, x in enumerate(lignes) if x and x[0].strip().upper() == "COMMUNE"), None)
    if debut is None:
        raise SystemExit("[consignes] table des villages : pas de ligne d'en-tete commencant par COMMUNE")
    entete = [x.lower() for x in lignes[debut]]
    colonnes = [i for i, x in enumerate(entete) if x.startswith("libell")]
    table, commune = {}, ""
    for x in lignes[debut + 1:]:
        x = x + [""] * (len(entete) - len(x))
        commune = x[0].strip().upper() or commune
        if not commune:
            continue
        table.setdefault(cle_village(commune), commune)
        for i in colonnes:
            for nom in re.split(r"\s*(?:,|;|/|\bou\b)\s*", x[i]):
                if cle_village(nom):
                    table.setdefault(cle_village(nom), commune)
    return table


def commune_du_village(commune, dep, pays, table: dict, sans_mention: bool, departement: str = "976", nom_pays: str = "MAYOTTE",
                       maxi: int = 2) -> str | None:
    """La commune a ecrire a la place du village lu, ou None si la regle ne s'applique pas.
    S'applique si le departement ecrit est `departement`, ou si le pays ecrit est `nom_pays`, ou encore, quand
    sans_mention est vrai (bulletin d'une unite du territoire), si ni departement ni pays ne sont ecrits.
    Le village est cherche tel quel dans la table, sinon a 1 caractere pres (jusqu'a 5 lettres) ou `maxi` caracteres
    (au-dela), seulement si une seule commune est possible a cette distance."""
    k = cle_village(commune)
    if not k:
        return None
    if not (cle_dep(dep) == departement or nom_pays in cle_village(pays) or (sans_mention and _vide(dep) and _vide(pays))):
        return None
    if k in table:
        return table[k]
    if len(k) < 4:
        return None
    tolere, par_ecart = (min(1, maxi) if len(k) <= 5 else maxi), defaultdict(set)
    for c, nom in table.items():
        e = ecart(k, c, tolere)
        if e <= tolere:
            par_ecart[e].add(nom)
    if not par_ecart:
        return None
    proches = par_ecart[min(par_ecart)]
    return next(iter(proches)) if len(proches) == 1 else None


def villages_vers_communes(t: pd.DataFrame, groupes: dict, table: dict, unites: set, departement: str = "976",
                           nom_pays: str = "MAYOTTE", maxi: int = 2) -> tuple[pd.DataFrame, dict]:
    """t : cle, sujet, champ, lu (+ corrige). groupes : sujet -> (champ commune, champ departement, champ pays).
    Remplace le village lu par sa commune (commune_du_village). L'unite du bulletin est le debut de sa cle
    (« 9761_5300000184 » -> 9761) ; sans_mention vaut pour les unites qui commencent par un des debuts de `unites`
    (« 976 » : 9761, 9762...).
    Le departement n'est ecrit que s'il est vide ET que le pays ecrit est `nom_pays` : mesure sur LS01 et LS02, c'est
    ce que fait la saisie (l'ecrire des que rien n'est ecrit abime une centaine de departements par lot)."""
    t = t.copy()
    comptes = defaultdict(int)
    for nom_sujet, champs in groupes.items():
        cc, dc, pc = champs[0], champs[1], champs[2]
        sous = t[t.sujet == nom_sujet]
        ou = {(k, ch): i for i, k, ch in zip(sous.index, sous.cle, sous.champ)}
        for k in sous.cle.unique():
            ic, idep, ip = ou.get((k, cc)), ou.get((k, dc)), ou.get((k, pc))
            if ic is None:
                continue
            dep = t.at[idep, "lu"] if idep is not None else ""
            pays = t.at[ip, "lu"] if ip is not None else ""
            nouveau = commune_du_village(t.at[ic, "lu"], dep, pays, table, str(k).split("_")[0].startswith(tuple(unites)), departement, nom_pays, maxi)
            if not nouveau:
                continue
            if cle_village(nouveau) != cle_village(t.at[ic, "lu"]):
                t.at[ic, "lu"] = nouveau
                if "corrige" in t.columns:
                    t.at[ic, "corrige"] = True
                comptes[f"{nom_sujet}.{cc}"] += 1
            if idep is not None and _vide(dep) and nom_pays in cle_village(pays):
                t.at[idep, "lu"] = departement
                comptes[f"{nom_sujet}.{dc}"] += 1
    return t, dict(comptes)


class Consignes(Etape):
    nom = "consignes"

    def entrees(self) -> list[str]:
        lec = self.autre(Lecture)
        return [lec.manifeste_chemin, lec.fichier]

    def reglages(self) -> dict:
        return {**self.cfg["consignes"], "annee_collecte": self.cfg.get("annee_collecte")}

    @property
    def fichier(self) -> str:
        return f"{self.sortie}/consignes.csv"

    def executer(self):
        from ..lecture import saisie
        from ..lecture.saisie import au_format_fiqual
        from ..lecture.sujets import sujet

        lec = pd.read_csv(io.BytesIO(self.fs.cat(self.autre(Lecture).fichier)), dtype=str, keep_default_na=False)
        collecte = int(self.cfg.get("annee_collecte") or 2026)
        morceaux = []
        for nom, d in lec.groupby("sujet"):
            f = au_format_fiqual(d[["cle", "champ", "lu"]].copy(), sujet(nom), collecte)
            if "lu_brut" not in f.columns:                  # sujet sans consigne particuliere : recopie
                f["lu_brut"] = f["lu"]
            f = f.merge(d[["cle", "scan"]].drop_duplicates("cle"), on="cle", how="left").assign(sujet=nom)
            morceaux.append(f)
        t = pd.concat(morceaux, ignore_index=True)
        t["lu"] = t["lu"].fillna("")
        champs = {(n, c.nom): (c.type, c.aide) for n in t.sujet.unique() for c in sujet(n).champs}
        fonctions = {"commune": saisie.commune, "departement": saisie.departement, "pays": saisie.pays}
        t = appliquer_regles(t, champs, self.reglages().get("regles") or {}, fonctions)
        t, blancs = appliquer_filtres(t, self.reglages().get("filtres") or {})
        t, vides = appliquer_vider_si(t, self.reglages().get("vider_si") or {})
        blancs += vides
        t, n_arr = appliquer_arrondissements(t, self.reglages().get("arrondissements") or {})
        print(f"[consignes] {n_arr} communes a arrondissement mises au format du dictionnaire")
        t["lu_consigne"] = t["lu"].fillna("")
        t["dans_liste"], t["corrige"] = "", False
        comptes = {"lignes": len(t), "bulletins": int(t.cle.nunique()), "mis_a_blanc_par_filtre": blancs,
                   "arrondissements": n_arr}
        print(f"[consignes] regles par type appliquees | {blancs} valeurs mises a blanc par les filtres")
        lx = self.reglages().get("lieux")
        if lx:                                      # C11, CP17 : chaque information de lieu dans son champ
            dossier = str(lx["dictionnaires"]).rstrip("/")
            communes = lire_communes(self.fs.cat(self.chemin(f"{dossier}/{lx['communes']}")))
            pays_connus = lire_pays(self.fs.cat(self.chemin(f"{dossier}/{lx['pays']}")))
            t, nl = retablir_lieux(t, {s: tuple(v) for s, v in lx["groupes"].items()}, communes, pays_connus)
            t["lu_consigne"] = t["lu"].fillna("")
            comptes["lieux"] = nl
            print(f"[consignes] lieux remis dans leur champ (C11, CP17) : {nl}")
            vl = lx.get("villages")
            if vl:                                  # « algorithme Mayotte » : le village ecrit -> sa commune (table officielle)
                chemin_table = self.chemin(f"{dossier}/{vl['table']}")
                if not self.fs.exists(chemin_table):
                    raise SystemExit(f"[consignes] table des villages absente : {chemin_table}\n"
                                     f"  -> la deposer, ou retirer consignes.lieux.villages de configs/chaine.yaml")
                table = table_villages(lignes_ods(self.fs.cat(chemin_table)))
                t, nv = villages_vers_communes(t, {s: tuple(v) for s, v in vl["groupes"].items()}, table,
                                               {str(u) for u in vl.get("unites") or []}, str(vl.get("departement", "976")),
                                               str(vl.get("pays", "MAYOTTE")), int(vl.get("caracteres", 2)))
                comptes["villages"] = nv
                print(f"[consignes] villages remplaces par leur commune ({len(table)} noms dans la table) : {nv}")
            cp = lx.get("commune_proche")
            if cp:                                  # C13 : la commune la plus proche, dans le departement ecrit
                par_dep = communes_par_departement(self.fs.cat(self.chemin(f"{dossier}/{lx['communes']}")))
                t, npr = rapprocher_communes(t, {s: tuple(v) for s, v in cp["groupes"].items()}, par_dep,
                                             int(cp.get("caracteres", 2)))
                comptes["communes_rapprochees"] = npr
                print(f"[consignes] communes rapprochees du dictionnaire, dans le departement ecrit (C13) : {npr}")
        for champ, liste in (self.reglages().get("listes") or {}).items():
            mots = lire_liste(self.fs.cat(self.chemin(liste)))
            idx = index_suppressions(mots)
            m = t.champ == champ
            t.loc[m, "lu"] = t.loc[m, "lu_consigne"].map(lambda v: corriger(v, mots, idx))
            t.loc[m, "corrige"] = t.loc[m, "lu"] != t.loc[m, "lu_consigne"].map(norm)
            t.loc[m, "dans_liste"] = t.loc[m, "lu"].map(lambda v: str(dans_liste(v, mots)))
            comptes[champ] = {"liste": liste, "mots_liste": len(mots), "corriges": int(t.loc[m, "corrige"].sum()),
                              "dans_liste": int((t.loc[m, "dans_liste"] == "True").sum()), "lignes": int(m.sum())}
            print(f"[consignes] {champ} : {comptes[champ]['corriges']} corriges par la liste, "
                  f"{comptes[champ]['dans_liste']}/{int(m.sum())} dans la liste")
        sp = self.reglages().get("sexe_par_prenom")
        if sp:
            parts = parts_masculines(self.fs.cat(self.chemin(sp["liste"])))
            t, n = sexe_par_prenom(t, parts, sp.get("champ", "SEXE"), sp.get("prenom", "PRENOM"), float(sp.get("seuil", 0.95)))
            comptes["sexe_par_prenom"] = n
            print(f"[consignes] {n} sexes deduits du prenom (case vide)")
        colonnes = ["cle", "scan", "sujet", "champ", "lu_brut", "lu_consigne", "lu", "dans_liste", "corrige"]
        if not self.essai:
            self.ecrire(self.fichier, t[colonnes].to_csv(index=False).encode())
            print(f"[consignes] ecrit : {self.fichier}")
        controles = {"chaque lecture a sa valeur": len(t) == len(lec),
                     "aucun bulletin sans scan": bool(t.scan.notna().all() and (t.scan != "").all())}
        return comptes, controles

    def pieces_mlflow(self) -> dict:
        """Les valeurs avant / apres consignes (donnees reelles : restent dans le MLflow de LS3)."""
        return {"detail/consignes.csv": self.fs.cat(self.fichier)} if self.fs.exists(self.fichier) else {}

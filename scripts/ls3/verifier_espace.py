"""Place utilisee et controle des fichiers ORIGINAUX (lecture seule : ce script n'ecrit rien dans le bucket).

1. Taille par dossier de la racine de travail, et du projet entier.
2. Les originaux = tout ce que la chaine ne produit pas (zips, Fiqual, divergences recues...).
   La premiere fois : une photo (nom, taille, empreinte, date) est gardee dans ~/work/outils_ls3/originaux_reference.csv
   (des noms de fichiers seulement, aucune donnee). Les fois suivantes : on compare a la photo.
Usage : /tmp/mqrp-venv/bin/python ~/work/outils_ls3/verifier_espace.py
"""
import csv
from collections import defaultdict
from pathlib import Path

from mesure_qualite.chaine.etape import connexion, configuration

PRODUITS = {"images", "decoupes", "resultats", "references", "simulation"}   # dossiers ecrits par la chaine
PHOTO = Path.home() / "work/outils_ls3/originaux_reference.csv"
GO = 1e9

fs, cfg = connexion(), configuration()
racine = cfg["racine_complete"]
projet = "/".join(racine.split("/")[:2])
tous = fs.find(racine, detail=True)
par_dossier = defaultdict(lambda: [0, 0, ""])
originaux = {}
for chemin, info in tous.items():
    rel = chemin[len(racine) + 1:]
    haut = rel.split("/", 1)[0] if "/" in rel else "(fichiers a la racine)"
    d = par_dossier[haut]
    d[0] += info.get("size") or 0
    d[1] += 1
    d[2] = max(d[2], str(info.get("LastModified", ""))[:16])
    if haut not in PRODUITS:
        originaux[rel] = {"taille": str(info.get("size")), "empreinte": str(info.get("ETag", "")).strip('"'),
                          "date": str(info.get("LastModified", ""))[:19]}

print("=== place par dossier de la racine de travail")
print(f"  {'dossier':28s} {'Go':>7} {'fichiers':>9}  derniere modif (UTC)  qui")
for k, (t, n, m) in sorted(par_dossier.items(), key=lambda x: -x[1][0]):
    print(f"  {k[:28]:28s} {t / GO:7.2f} {n:9d}  {m:19s}  {'chaine' if k in PRODUITS else 'ORIGINAL / autre'}")
total = sum(v[0] for v in par_dossier.values())
prod = sum(v[0] for k, v in par_dossier.items() if k in PRODUITS)
print(f"  {'TOTAL racine':28s} {total / GO:7.2f}   (chaine {prod / GO:.2f} Go, originaux {(total - prod) / GO:.2f} Go)")
try:
    print(f"  {'TOTAL projet ' + projet.split('/')[-1]:28s} {fs.du(projet) / GO:7.2f}")
except Exception as e:  # noqa: BLE001
    print(f"  projet entier : non lisible ({type(e).__name__})")

faits = {k[len(racine) + 1:].split("/")[1] for k in tous if k[len(racine) + 1:].startswith("decoupes/LS")}
reste = 11 - len({x for x in faits if x != "LS12"})
print(f"=== estimation : encore {max(reste, 0)} lot(s) a decouper, environ {max(reste, 0) * 2.5:.0f} Go de plus")
print("    le quota du bucket ne se lit pas par S3 : le demander a la plateforme ou au chef de projet")

print("=== fichiers originaux")
if not PHOTO.exists():
    with PHOTO.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["fichier", "taille", "empreinte", "date"])
        for k, v in sorted(originaux.items()):
            w.writerow([k, v["taille"], v["empreinte"], v["date"]])
    print(f"  photo de reference prise : {len(originaux)} fichiers originaux ({PHOTO})")
    print("  relancer ce script plus tard : il dira si un original a change ou disparu")
else:
    ref = {r["fichier"]: r for r in csv.DictReader(PHOTO.open())}
    manquants = sorted(set(ref) - set(originaux))
    changes = sorted(k for k in set(ref) & set(originaux)
                     if (ref[k]["taille"], ref[k]["empreinte"]) != (originaux[k]["taille"], originaux[k]["empreinte"]))
    nouveaux = sorted(set(originaux) - set(ref))
    print(f"  reference : {len(ref)} | aujourd hui : {len(originaux)}")
    print(f"  disparus : {len(manquants)} | modifies : {len(changes)} | nouveaux : {len(nouveaux)}")
    for k in (manquants + changes)[:20]:
        print(f"  !!! {'DISPARU' if k in manquants else 'MODIFIE'} : {k}")
    for k in nouveaux[:10]:
        print(f"  nouveau (depose depuis la photo) : {k}")
    if not manquants and not changes:
        print("  OK : aucun original n a ete modifie ni supprime")

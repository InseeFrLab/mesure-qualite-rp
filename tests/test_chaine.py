"""La chaine : ingestion et divergences sur un stockage en memoire (aucun acces a S3)."""
import io
import json
import zipfile

import pandas as pd
import pytest

from mesure_qualite.chaine.divergences import Divergences
from mesure_qualite.chaine.ingestion import Ingestion, suffixe


class FauxStockage:
    """Le strict necessaire de s3fs, en memoire."""

    def __init__(self):
        self.f, self.version = {}, 0

    def pipe(self, c, octets):
        self.version += 1
        self.f[c.strip("/")] = (bytes(octets), self.version)

    def cat(self, c):
        return self.f[c.strip("/")][0]

    def open(self, c, mode="rb"):
        return io.BytesIO(self.cat(c))

    def exists(self, c):
        c = c.strip("/")
        return c in self.f or any(k.startswith(c + "/") for k in self.f)

    def info(self, c):
        o, v = self.f[c.strip("/")]
        return {"size": len(o), "ETag": f"e{v}"}

    def find(self, c):
        return sorted(k for k in self.f if k.startswith(c.strip("/") + "/"))

    def ls(self, c):
        c = c.strip("/")
        return sorted({c + "/" + k[len(c) + 1:].split("/")[0] for k in self.f if k.startswith(c + "/")})


CFG = {"racine_complete": "seau/travail", "resultats": "resultats/LS{lot:02d}",
       "ingestion": {"motif_zips": "BIE26{lot:02d}", "dossier_zips": "", "dossier_images": "images/LS{lot:02d}",
                     "types_logement": ["IDE", "ADR", "TABA", "TABB", "TABC", "TABD", "LOG"], "type_par_logement": "ADR"},
       "divergences": {"fichier_recu": "ListeDivergences.csv", "colonne_lot": "LS",
                       "sortie": "references/divergences_LS{lot:02d}/divergences_LS{lot:02d}.xlsx"}}


def zip_de(noms):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for n in noms:
            z.writestr(f"dossier/{n}", b"image")
    return b.getvalue()


@pytest.fixture
def fs():
    fs = FauxStockage()
    fl = [f"F1_{t}.jpg" for t in CFG["ingestion"]["types_logement"]]
    fs.pipe("seau/travail/BIE2612_a.zip", zip_de(["B1_BI.jpg", "B2_BI.jpg"] + fl))
    fs.pipe("seau/travail/BIE2611_autre_lot.zip", zip_de(["X_BI.jpg"]))
    fs.pipe("seau/travail/ListeDivergences.csv",
            "LS;VARIABLE;NOM IMAGE;VALEUR PAD;VALEUR ATTENDUE;AUTRE\n12;NOM;i1;A;B;x\n12;PRENOM;i2;C;;x\n11;NOM;i3;E;F;x\n".encode())
    return fs


def test_suffixe():
    assert suffixe("abc_12_BI.jpg") == "BI" and suffixe("abc_TABA.png") == "TABA" and suffixe("sans.jpg") == "?"


def test_ingestion_ecrit_controle_et_ne_refait_pas(fs, capsys):
    m = Ingestion(12, fs=fs, cfg=CFG).lancer()
    assert m["statut"] == "ok" and m["comptes"]["ecrites"] == 9 and m["comptes"]["bulletins_individuels"] == 2
    assert m["comptes"]["feuilles_de_logement"] == 1
    assert len(fs.find("seau/travail/images/LS12")) == 9 and not fs.exists("seau/travail/images/LS12/X_BI.jpg")
    assert fs.exists("seau/travail/BIE2612_a.zip")                                  # l'original est toujours la
    assert json.loads(fs.cat("seau/travail/resultats/LS12/ingestion/manifeste.json"))["entrees"]
    Ingestion(12, fs=fs, cfg=CFG).lancer()
    assert "deja faite" in capsys.readouterr().out                                  # rien n'est refait


def test_ingestion_essai_n_ecrit_rien(fs):
    m = Ingestion(12, fs=fs, cfg=CFG, essai=True).lancer()
    assert m["comptes"]["ecrites"] == 9 and not fs.exists("seau/travail/images/LS12")
    assert not fs.exists("seau/travail/resultats/LS12/ingestion/manifeste.json")


def test_ingestion_signale_une_feuille_incomplete(fs):
    fs.pipe("seau/travail/BIE2612_b.zip", zip_de(["F2_IDE.jpg"]))                   # il manque 6 images de la feuille
    m = Ingestion(12, fs=fs, cfg=CFG).lancer()
    assert m["statut"] == "a_verifier" and not m["controles"]["7 images par feuille de logement"]


def test_divergences_garde_le_lot(fs):
    m = Divergences(12, fs=fs, cfg=CFG).lancer()
    assert m["statut"] == "ok" and m["comptes"]["divergences"] == 2 and m["comptes"]["arbitrees"] == 1
    d = pd.read_excel(io.BytesIO(fs.cat("seau/travail/references/divergences_LS12/divergences_LS12.xlsx")))
    assert {"VARIABLE", "NOM_IMAGE", "VALEUR_PAD", "VALEUR_PMQ", "VALEUR_ATTENDUE"} <= set(d.columns)
    assert fs.cat("seau/travail/ListeDivergences.csv").startswith(b"LS;")        # le fichier recu n'a pas change


def test_configuration_suit_la_plateforme(tmp_path, monkeypatch):
    import yaml
    from mesure_qualite.chaine.etape import configuration
    f = tmp_path / "ls3.yaml"
    f.write_text(yaml.safe_dump({"stockage": {"bucket": "seau", "prefixe": "projet/confidentiel"},
                                 "chaine": {"racine": "donnees", "divergences": {"fichier_recu": "Liste.csv"}}}))
    monkeypatch.setenv("MQRP_ENVIRONNEMENT", str(f))
    c = configuration()
    assert c["racine_complete"] == "seau/projet/confidentiel/donnees"
    assert c["divergences"]["fichier_recu"] == "Liste.csv" and c["divergences"]["colonne_lot"] == "LS"
    assert c["ingestion"]["motif_zips"] == "BIE26{lot:02d}"

"""L'environnement : sans variable, rien ne change ; avec un fichier, seuls ses chemins changent."""
import yaml

from mesure_qualite import environnement as env

BASE = {
    "bucket": "projet-mesure-qualite-rp",
    "decoupage": {"gabarits": "data/decoupes/gabarits", "decoupes": "data/decoupes", "format": "jpg"},
    "campagnes": {"RG25": {"racine": "data/raw/RG25", "decoupage": {"BI": {"gabarit": "BI_2025"}}}},
}


def test_sans_variable_rien_ne_change(monkeypatch):
    monkeypatch.delenv(env.VARIABLE, raising=False)
    assert env.nom() == "sspcloud"
    assert env.appliquer_campagnes(BASE) == BASE
    assert env.appliquer_lecture({"a": 1}) == {"a": 1}
    assert env.autorise("eden") is True


def test_fichier_ls3_prefixe_les_chemins(tmp_path, monkeypatch):
    f = tmp_path / "ls3.yaml"
    f.write_text(yaml.safe_dump({
        "stockage": {"bucket": "travail", "prefixe": "projet/confidentiel"},
        "decoupage": {"gabarits": "ressources/gabarits", "decoupes": "decoupes"},
        "campagnes": {"LS12": {"racine": "donnees", "fiqual": "F.txt",
                               "decoupage": {"BI": {"gabarit": "BI_2025", "scans": "donnees/images/LS12"}}}},
        "lecture": {"fournisseurs": {"interne": {"url": "https://interne/api"}}},
        "autorise": {"eden": False, "mlflow_partage": False},
    }), encoding="utf-8")
    monkeypatch.setenv(env.VARIABLE, str(f))
    c = env.appliquer_campagnes(BASE)
    assert c["bucket"] == "travail"
    assert c["decoupage"]["gabarits"] == "projet/confidentiel/ressources/gabarits"
    assert c["decoupage"]["format"] == "jpg"                       # le reste est garde
    assert c["campagnes"]["RG25"] == BASE["campagnes"]["RG25"]     # les campagnes communes aussi
    assert c["campagnes"]["LS12"]["racine"] == "projet/confidentiel/donnees"
    assert c["campagnes"]["LS12"]["fiqual"] == "F.txt"             # relatif a racine : pas de prefixe
    assert c["campagnes"]["LS12"]["decoupage"]["BI"]["scans"] == "projet/confidentiel/donnees/images/LS12"
    lec = env.appliquer_lecture({"fournisseurs": {"interne": {"url": "https://ssp", "cle": "K"}}})
    assert lec["fournisseurs"]["interne"] == {"url": "https://interne/api", "cle": "K"}
    assert env.autorise("eden") is False and env.autorise("mlflow_partage") is False
    assert env.autorise("inconnu") is True
    assert env.nom() == "ls3"


def test_fichier_absent_erreur_claire(monkeypatch):
    monkeypatch.setenv(env.VARIABLE, "/nulle/part/ls3.yaml")
    try:
        env.fichier()
    except FileNotFoundError as e:
        assert "introuvable" in str(e)
    else:
        raise AssertionError("un fichier absent doit lever une erreur")

#!/usr/bin/env bash
# Ou en est le calcul ? N affiche que des comptes, des statuts et des taux (aucune donnee).
#   bash ~/work/outils_ls3/etat.sh
cd ~/work/depot-gitlab
export PYTHONPATH="$HOME/work/depot-gitlab/src" MQRP_ENVIRONNEMENT="$HOME/work/config_ls3/ls3.yaml"
PY=/tmp/mqrp-venv/bin/python
if [ -f ~/.aws/credentials ] && command -v aws >/dev/null; then
  export AWS_ACCESS_KEY_ID="$(aws configure get aws_access_key_id)" AWS_SECRET_ACCESS_KEY="$(aws configure get aws_secret_access_key)" AWS_SESSION_TOKEN="$(aws configure get aws_session_token)"
fi
echo "=== $(TZ=Europe/Paris date '+%a %d/%m %H:%M') (heure de Paris ; les journaux sont en UTC = Paris - 1 h)"
echo "=== processus (il faut 1 de chaque, 0 = arrete)"
for s in lancer_tous_les_lots lancer_decoupes; do
  n=$(ps -eo pid,ppid,cmd | grep "[b]ash .*$s.sh" | awk '{pid[NR]=$1; pp[NR]=$2; q[$1]=1} END{n=0; for(i in pid) if(!(pp[i] in q)) n++; print n}')
  echo "  $s : $n"
done
ps -eo etime,cmd | grep "[m]esure_qualite.chaine" | sed 's|/tmp/mqrp-venv/bin/python -m mesure_qualite.chaine|  en cours :|' | cut -c1-90
echo "=== jetons S3"
[ -n "${AWS_SESSION_TOKEN:-}" ] && $PY -c "
import os, json, base64, datetime
p = os.environ['AWS_SESSION_TOKEN'].split('.')[1]; p += '=' * (-len(p) % 4)
f = datetime.datetime.fromtimestamp(json.loads(base64.urlsafe_b64decode(p))['exp'])
r = f - datetime.datetime.now()
print(f'  valables jusqu au {f:%a %d/%m %H:%M} (UTC), encore {r.days} j {r.seconds // 3600} h' + ('  <-- A RENOUVELER' if r.days < 1 else ''))" 2>/dev/null || echo "  pas de jetons dans ~/.aws/credentials"
echo "=== etapes par lot (ok / a_verifier / - pas encore)"
$PY - <<'FIN' 2>/dev/null || echo "  stockage inaccessible : jetons expires ?"
import json
from mesure_qualite.chaine.etape import connexion, configuration
from mesure_qualite.chaine.__main__ import ETAPES, PRODUCTION, EVALUATION
fs, cfg = connexion(), configuration()
noms = PRODUCTION + EVALUATION
print("  lot  " + " ".join(f"{n[:10]:>10}" for n in noms))
for lot in range(1, 13):
    cases = []
    for n in noms:
        e = ETAPES[n](lot, fs=fs, cfg=cfg)
        try:
            m = json.loads(fs.cat(e.manifeste_chemin))
            s = m.get("statut", "?") + (f"(lim{m['limite']})" if m.get("limite") else "")
        except FileNotFoundError:
            s = "-"
        cases.append(f"{s[:10]:>10}")
    print(f"  LS{lot:02d} " + " ".join(cases))
r = cfg["racine_complete"]
print(f"  place : {sum(fs.du(f'{r}/{d}') for d in ['images', 'decoupes', 'resultats'] if fs.exists(f'{r}/{d}')) / 1e9:.1f} Go (images + decoupes + resultats)")
FIN
echo "=== lecture en cours (derniers sujets termines)"
grep -a -E "^\[lecture\] [a-z_]+ : [0-9]+/[0-9]+ lues" ~/work/journaux/tous_les_lots.log 2>/dev/null | tail -3 | sed 's/^/  /'
echo "=== derniers evenements"
grep -a -E "=====|!!!!!|arretee|ECHEC|Traceback|Error|TERMINE" ~/work/journaux/tous_les_lots.log ~/work/journaux/decoupes.log 2>/dev/null | tail -8 | sed 's|/home/onyxia/work/journaux/||; s/^/  /'
echo "=== bilan (total sur les lots finis, 8 champs les plus faibles)"
$PY - <<'FIN' 2>/dev/null || echo "  pas encore de bilan"
import io, pandas as pd
from mesure_qualite.chaine.etape import connexion, configuration
fs, cfg = connexion(), configuration()
t = pd.read_csv(io.BytesIO(fs.cat(f"{cfg['racine_complete']}/resultats/bilan/bilan_LS01-12.csv")))
print("  lots :", " ".join(sorted(set(t.lot) - {"TOTAL"})))
print(t[t.lot == "TOTAL"].sort_values("taux_pct")[["champ", "n", "taux_pct", "ic_bas", "ic_haut"]].head(8).to_string(index=False))
FIN

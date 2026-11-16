#!/usr/bin/env bash
# Ingestion (BI seulement) puis decoupe de tous les lots, SANS le modele : tourne en meme temps que la lecture.
# Quand lancer_tous_les_lots.sh arrivera a ces lots, ingestion et decoupe seront "deja faites".
#   nohup bash ~/work/outils_ls3/lancer_decoupes.sh > ~/work/journaux/decoupes.log 2>&1 &
set -uo pipefail
LOTS="${LOTS:-1 2 3 4 5 6 7 8 9 10 11}"
cd ~/work/depot-gitlab
export PYTHONPATH="$HOME/work/depot-gitlab/src"
export MQRP_ENVIRONNEMENT="$HOME/work/config_ls3/ls3.yaml"
PY=/tmp/mqrp-venv/bin/python
jetons() {
  if [ -f ~/.aws/credentials ] && command -v aws >/dev/null; then
    export AWS_ACCESS_KEY_ID="$(aws configure get aws_access_key_id)"
    export AWS_SECRET_ACCESS_KEY="$(aws configure get aws_secret_access_key)"
    export AWS_SESSION_TOKEN="$(aws configure get aws_session_token)"
  fi
}
for LOT in $LOTS; do
  echo "===== LS$LOT : debut $(date '+%a %d %H:%M') ====="
  for etape in ingestion decoupe; do
    for essai in 1 2 3; do
      jetons
      $PY -m mesure_qualite.chaine $etape --lot "$LOT" && break
      echo "----- LS$LOT $etape : arretee (essai $essai/3), reprise dans 10 min -----"; sleep 600
    done
  done
  $PY - <<'FIN'
from mesure_qualite.chaine.etape import connexion, configuration
fs = connexion(); r = configuration()["racine_complete"]
print(f"[place] images + decoupes + resultats : {sum(fs.du(f'{r}/{d}') for d in ['images', 'decoupes', 'resultats'] if fs.exists(f'{r}/{d}')) / 1e9:.1f} Go")
FIN
  echo "===== LS$LOT : fin $(date '+%a %d %H:%M') ====="
done
echo "TERMINE $(date '+%a %d %H:%M')"

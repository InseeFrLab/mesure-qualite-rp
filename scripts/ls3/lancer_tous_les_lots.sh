#!/usr/bin/env bash
# Tous les lots avec gemma 4 : pour chaque lot, la production (tout) puis l evaluation, puis le bilan (+ MLflow).
# A relancer sans risque : une etape deja faite n est pas refaite, la lecture reprend grace au cache,
# et un run deja dans MLflow n est pas renvoye.
# Jetons S3 : relus dans ~/.aws/credentials avant chaque essai. S ils ont expire, le script ATTEND (sans rien casser)
# qu on recolle le bloc d Onyxia dans un terminal, puis repart tout seul.
# Service de modeles : s il ne repond plus (panne), le script ATTEND qu il revienne (sonde toutes les 10 min),
# sans compter d essai et sans passer au lot suivant.
# Usage (dans le terminal qui a la cle du service et les variables MLflow) :
#   nohup bash ~/work/outils_ls3/lancer_tous_les_lots.sh > ~/work/journaux/tous_les_lots.log 2>&1 &
set -uo pipefail
LOTS="${LOTS:-12 1 2 3 4 5 6 7 8 9 10 11}"
[ -n "${OPENAI_API_KEY:-}" ] || { echo "cle absente : read -s OPENAI_API_KEY && export OPENAI_API_KEY"; exit 1; }
[ -n "${MLFLOW_TRACKING_URI:-}" ] || echo "ATTENTION : MLflow non configure, les runs seront envoyes a une prochaine relance"
cd ~/work/depot-gitlab
export PYTHONPATH="$HOME/work/depot-gitlab/src"
export MQRP_ENVIRONNEMENT="$HOME/work/config_ls3/ls3.yaml"
PY=/tmp/mqrp-venv/bin/python
export PYTHONUNBUFFERED=1
[ -x "$PY" ] || { echo "venv absent : bash ~/work/demarrer_ls3.sh"; exit 1; }

jetons() {   # relit les jetons du fichier ecrit par le bloc d Onyxia (rien n est affiche)
  if [ -f ~/.aws/credentials ] && command -v aws >/dev/null; then
    export AWS_ACCESS_KEY_ID="$(aws configure get aws_access_key_id)"
    export AWS_SECRET_ACCESS_KEY="$(aws configure get aws_secret_access_key)"
    export AWS_SESSION_TOKEN="$(aws configure get aws_session_token)"
  fi
}
stockage_ok() {
  $PY - >/dev/null 2>&1 <<'FIN'
from mesure_qualite.chaine.etape import connexion, configuration
connexion().ls(configuration()["racine_complete"])
FIN
}
attendre_jetons() {   # jusqu a 3 jours d attente, verification toutes les 10 min
  for i in $(seq 1 432); do
    jetons
    stockage_ok && return 0
    [ "$i" = 1 ] && echo "!!!!! $(date '+%a %d %H:%M') JETONS S3 EXPIRES : recoller le bloc d Onyxia (Mon compte > Connexion au stockage) dans un terminal LS3 ; le calcul reprendra tout seul"
    sleep 600
  done
  echo "jetons toujours expires apres 3 jours : arret"; exit 1
}

attendre_service() {   # jusqu a 3 jours d attente, sonde toutes les 10 min
  for i in $(seq 1 432); do
    $PY ~/work/outils_ls3/sonde_service.py >/dev/null 2>&1 && { [ "$i" -gt 1 ] && echo "+++++ $(date '+%a %d %H:%M') service de modeles revenu"; return 0; }
    [ "$i" = 1 ] && echo "!!!!! $(date '+%a %d %H:%M') SERVICE DE MODELES INDISPONIBLE : on attend qu il revienne (sonde toutes les 10 min)"
    sleep 600
  done
  echo "service toujours indisponible apres 3 jours : arret"; exit 1
}

for LOT in $LOTS; do
  echo "===== LS$LOT : debut $(date '+%a %d %H:%M') ====="
  ok=0; essai=0
  while [ "$essai" -lt 5 ]; do
    attendre_jetons
    attendre_service
    if $PY -m mesure_qualite.chaine tout --lot "$LOT"; then ok=1; break; fi
    if ! $PY ~/work/outils_ls3/sonde_service.py >/dev/null 2>&1; then
      echo "----- LS$LOT : arret du au service de modeles (essai non compte), on attend qu il revienne -----"
      continue
    fi
    essai=$((essai + 1))
    echo "----- LS$LOT : production arretee (essai $essai/5), reprise dans 10 min -----"
    sleep 600
  done
  if [ "$ok" = 1 ]; then
    attendre_jetons
    $PY -m mesure_qualite.chaine evaluation --lot "$LOT" || echo "----- LS$LOT : evaluation a verifier -----"
    $PY -m mesure_qualite.chaine bilan --lots 1-12 || true
  else
    echo "----- LS$LOT : production non terminee apres 5 essais, on passe au lot suivant -----"
  fi
  echo "===== LS$LOT : fin $(date '+%a %d %H:%M') ====="
done
echo "TERMINE $(date '+%a %d %H:%M')"

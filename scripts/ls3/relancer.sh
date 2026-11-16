#!/usr/bin/env bash
# Apres un redemarrage du service (ou en cas de doute) : remet ce qui manque et relance ce qui ne tourne pas.
# Ne lance JAMAIS un script deja en cours (pas de doublon). Les secrets sont demandes, jamais ecrits.
# AVANT : si les jetons S3 ont expire, coller le bloc d Onyxia (Mon compte > Connexion au stockage).
#   bash ~/work/outils_ls3/relancer.sh
set -u
[ -x /tmp/mqrp-venv/bin/python ] || bash ~/work/demarrer_ls3.sh
if [ -f ~/.aws/credentials ] && command -v aws >/dev/null; then
  export AWS_ACCESS_KEY_ID="$(aws configure get aws_access_key_id)" AWS_SECRET_ACCESS_KEY="$(aws configure get aws_secret_access_key)" AWS_SESSION_TOKEN="$(aws configure get aws_session_token)"
fi
export PYTHONPATH="$HOME/work/depot-gitlab/src" MQRP_ENVIRONNEMENT="$HOME/work/config_ls3/ls3.yaml"
/tmp/mqrp-venv/bin/python - >/dev/null 2>&1 <<'FIN' || { echo "STOCKAGE INACCESSIBLE : coller d abord le bloc d Onyxia (jetons S3), puis relancer ce script"; exit 1; }
from mesure_qualite.chaine.etape import connexion, configuration
connexion().ls(configuration()["racine_complete"])
FIN
echo "stockage : ok"
tourne() { pgrep -f "bash .*$1.sh" >/dev/null; }
garder() { [ -f "$1" ] && [ ! -L "$1" ] && mv "$1" "${1%.log}_avant_$(date +%Y%m%d_%H%M).log"; true; }   # l ancien journal est garde
mkdir -p ~/work/journaux
if tourne lancer_tous_les_lots; then
  echo "tous les lots : deja en cours, rien a faire"
else
  [ -n "${OPENAI_API_KEY:-}" ] || { read -s -p "Cle du service de modeles : " OPENAI_API_KEY; echo; export OPENAI_API_KEY; }
  export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-https://projet-mesure-qualite-rp-gpu-mlflow.ls3.kube.insee.fr}"
  [ -n "${MLFLOW_TRACKING_USERNAME:-}" ] || { read -p "Utilisateur MLflow : " MLFLOW_TRACKING_USERNAME; export MLFLOW_TRACKING_USERNAME; }
  [ -n "${MLFLOW_TRACKING_PASSWORD:-}" ] || { read -s -p "Mot de passe MLflow : " MLFLOW_TRACKING_PASSWORD; echo; export MLFLOW_TRACKING_PASSWORD; }
  J=~/work/journaux/tous_les_lots_$(date +%Y%m%d_%H%M).log
  nohup bash ~/work/outils_ls3/lancer_tous_les_lots.sh > "$J" 2>&1 &
  garder ~/work/journaux/tous_les_lots.log; ln -sf "$J" ~/work/journaux/tous_les_lots.log
  echo "tous les lots : relance (journal $J)"
fi
if tourne lancer_decoupes; then
  echo "decoupes : deja en cours, rien a faire"
elif grep -aq "^TERMINE" ~/work/journaux/decoupes.log 2>/dev/null; then
  echo "decoupes : deja terminees"
else
  J=~/work/journaux/decoupes_$(date +%Y%m%d_%H%M).log
  nohup bash ~/work/outils_ls3/lancer_decoupes.sh > "$J" 2>&1 &
  garder ~/work/journaux/decoupes.log; ln -sf "$J" ~/work/journaux/decoupes.log
  echo "decoupes : relancees (journal $J)"
fi
sleep 3; bash ~/work/outils_ls3/etat.sh | head -8

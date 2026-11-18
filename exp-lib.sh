# Fonctions communes aux scripts d'expérience. À charger avec `source`, pas à exécuter.
# Prérequis : lancé depuis la racine d'infer-eval (uv run infer-gpu ...), OUT défini.

COOL_C=${COOL_C:-55}     # température de départ de chaque run (°C)
HZ=${HZ:-5}              # NVML ne rafraîchit qu'à 2 Hz : 5 Hz suffit

gpu_temp() { nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits -i 0 | tr -d ' '; }

# Attend que le GPU repasse sous COOL_C (10 min au plus). Une horloge verrouillée reste haute
# au repos et chauffe le GPU (~55-59 °C mesurés) : on la libère pendant l'attente, puis on la remet.
cool_down() {
  local t0=$SECONDS t
  t=$(gpu_temp)
  [ "$t" -gt "$COOL_C" ] || return 0
  sudo nvidia-smi -rgc > /dev/null
  while t=$(gpu_temp); [ "$t" -gt "$COOL_C" ]; do
    if [ $((SECONDS - t0)) -gt 600 ]; then
      echo "  refroidissement : encore $t °C après 10 min, on continue"; break
    fi
    sleep ${COOL_POLL_S:-5}
  done
  echo "  refroidi en $((SECONDS - t0)) s"
  [ -n "${CUR_CLOCK:-}" ] && set_clock "$CUR_CLOCK"
}

# set_clock free | <MHz>
set_clock() {
  CUR_CLOCK=$1
  if [ "$1" = free ]; then
    sudo nvidia-smi -rgc > /dev/null
  else
    sudo nvidia-smi -lgc "$1,$1" > /dev/null || { echo "verrouillage à $1 MHz refusé"; return 1; }
  fi
}

# sudo une fois, gardé actif pendant tout le script ; horloges rendues au pilote à la fin.
start_sudo() {
  sudo -v || return 1
  sudo nvidia-smi -pm 1 > /dev/null
  ( while kill -0 $$ 2> /dev/null; do sudo -n true; sleep 50; done ) > /dev/null 2>&1 &
  SUDO_KEEPALIVE=$!
  trap 'sudo nvidia-smi -rgc > /dev/null; sudo nvidia-smi -rmc > /dev/null 2>&1; kill $SUDO_KEEPALIVE 2> /dev/null' EXIT
}

# run_one <nom> <étiquette modèle> <chemin modèle> <horloge> <régime> <build> <kv> <dossier binaires> -- <args bench>
# Lance llama-batched-bench sous `infer-gpu record` et ajoute une ligne à $OUT/runs.tsv.
run_one() {
  local name=$1 label=$2 path=$3 clock=$4 regime=$5 build=$6 kv=$7 bin=$8
  shift 9
  local trace="$OUT/$name.csv" log="$OUT/$name.log" temp0 status rows
  temp0=$(gpu_temp)
  echo "[$(date +%H:%M:%S)] $name (départ à $temp0 °C)"
  uv run infer-gpu record -o "$trace" --hz "$HZ" -- "$bin/llama-batched-bench" "$@" > "$log" 2>&1
  rows=$(grep -cE '^\|[ ]+[0-9]' "$log")
  if [ "$rows" -gt 0 ]; then
    status=ok
    grep -E '^\|[ ]+[0-9]' "$log" | awk -F'|' '{printf "    S_TG %s t/s\n", $9}' | tr -s ' '
  else
    status=echec
    echo "  pas de résultat, fin du log :"; tail -n 15 "$log"
  fi
  [ -f "$OUT/runs.tsv" ] || printf 'name\tmodel\tpath\tbytes\tclock\tregime\tbuild\tkv\ttemp0\tstatus\n' > "$OUT/runs.tsv"
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$name" "$label" "$path" "$(stat -c %s "$path")" \
    "$clock" "$regime" "$build" "$kv" "$temp0" "$status" >> "$OUT/runs.tsv"
}

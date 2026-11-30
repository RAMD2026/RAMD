#!/usr/bin/env bash
# Offline smoke test (no API key): runs every RAMD step that does not call the LLM.
cd "$(dirname "$0")/.." || exit 1
PY="${PYTHON:-python3}"
MODEL="An-AADL-Model-of-Smart-Home-System_smart_home_system"
COMP="zigbee_device_controller"
export PYTHONWARNINGS=ignore TOKENIZERS_PARALLELISM=false
fails=0

step() {
  local name="$1"; shift
  if "$@" > "out/smoke/${name}.log" 2>&1; then
    echo "OK    $name"
  else
    echo "FAIL  $name (see out/smoke/${name}.log)"
    fails=$((fails + 1))
  fi
}

mkdir -p out/smoke
step preprocess  "$PY" -m ramd preprocess --domain iot --model "$MODEL" --component "$COMP" --out out/smoke/cleaned
step ra-db       "$PY" -m ramd ra-db --domain iot
step km-db       "$PY" -m ramd km-db --domain iot --model "$MODEL"
step retrieve    "$PY" -m ramd retrieve --domain iot --model "$MODEL" --component "$COMP"
step prompt      "$PY" -m ramd prompt --domain iot --variant ramd-km --model "$MODEL" --component "$COMP"
step validate    "$PY" -m ramd validate --domain iot --model "$MODEL" --mapping ground-truth
step evaluate    "$PY" -m ramd evaluate results/RQ3_known_mappings
step baselines   "$PY" -m ramd baselines --domain sp

echo
if [ "$fails" -eq 0 ]; then
  echo "Smoke test passed."
else
  echo "Smoke test: $fails step(s) failed."
  exit 1
fi

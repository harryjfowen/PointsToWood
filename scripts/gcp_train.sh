#!/usr/bin/env bash
# Zero-idle-cost ephemeral GCP GPU training for PointsToWood v3.0.
# Between runs only GCS (~14 GB zstd library + checkpoints) and GitHub exist (~$0.30/mo).
#
# Usage:
#   scripts/gcp_train.sh create     Create an ephemeral L4 VM (auto-tries EU zones; auto-DELETEs at MAX)
#   scripts/gcp_train.sh setup      Clone GitHub branch, install ptw-env (uv), pull fast split cache (or library) from GCS
#   scripts/gcp_train.sh cache      Build pre-thinned split-cache.tar.zst on VM and upload to GCS for ~15s future boots
#   scripts/gcp_train.sh speed      Run tests/speed.py benchmark on the VM GPU
#   scripts/gcp_train.sh start      Start training detached with periodic GCS sync (+ optional self-delete)
#   scripts/gcp_train.sh logs       Follow live training log on the VM
#   scripts/gcp_train.sh tb         Open TensorBoard via SSH tunnel at http://localhost:6006
#   scripts/gcp_train.sh fetch      Download model/ and results/$RUN/ from GCS to this machine
#   scripts/gcp_train.sh delete     Delete the VM and boot disk immediately ($0 idle cost)
#   scripts/gcp_train.sh up         create + setup + start
#
# Common overrides:
#   RUN=ptw3 ARGS="--epochs 100" MAX=30h SPOT=1 AUTO_DELETE=1 scripts/gcp_train.sh up
#   RUN=ptw3 ARGS="--resume" scripts/gcp_train.sh up   # resume on a fresh Spot VM after preemption
set -euo pipefail
cd "$(dirname "$0")/.."

PROJECT=${PROJECT:-isle-of-man-514212}
VM=${VM:-ptw3-train}
TYPE=${TYPE:-g2-standard-12}
SPOT=${SPOT:-1}
DISK_GB=${DISK_GB:-200}
MAX=${MAX:-30h}
IMAGE_FAMILY=${IMAGE_FAMILY:-pytorch-2-9-cu129-ubuntu-2404-nvidia-580}
IMAGE_PROJECT=${IMAGE_PROJECT:-deeplearning-platform-release}
ZONES=${ZONES:-"europe-west2-a europe-west2-b europe-west4-a europe-west4-b europe-west4-c europe-west1-b europe-west1-c europe-west3-b europe-west6-b"}

REPO=${REPO:-https://github.com/harryjfowen/PointsToWood.git}
BRANCH=${BRANCH:-version3.0}
GCS_LIB=${GCS_LIB:-gs://coan-iom-processed/pointstowood-v3/library-zst}
GCS_CACHE=${GCS_CACHE:-gs://coan-iom-processed/pointstowood-v3/split-cache.tar.zst}
GCS_RUNS=${GCS_RUNS:-gs://coan-iom-processed/pointstowood-v3/runs}
REBUILD_SPLIT=${REBUILD_SPLIT:-0}

RUN=${RUN:-ptw3}
ARGS=${ARGS:-}
PORT=${PORT:-6006}
AUTO_DELETE=${AUTO_DELETE:-1}

find_zone() {
  if [[ -n "${ZONE:-}" ]]; then
    echo "$ZONE"
    return
  fi
  local z
  z=$(gcloud compute instances list \
    --project="$PROJECT" \
    --filter="name=$VM" \
    --format="value(zone.basename())" \
    --limit=1 \
    --quiet)
  if [[ -z "$z" ]]; then
    echo "No VM named '$VM' found in project '$PROJECT'. Run: $0 create" >&2
    exit 1
  fi
  echo "$z"
}

on_vm() {
  local z
  z=$(find_zone)
  gcloud compute ssh "$VM" \
    --project="$PROJECT" \
    --zone="$z" \
    --quiet \
    --command="$1" \
    -- -o ServerAliveInterval=15
}

cmd_create() {
  local target_zones="${ZONE:-$ZONES}"
  local prov_model="STANDARD"
  [[ "$SPOT" == "1" ]] && prov_model="SPOT"
  for z in $target_zones; do
    echo "Trying $TYPE ($prov_model) in $z (max-run-duration=$MAX, action=DELETE)..."
    if gcloud compute instances create "$VM" \
      --project="$PROJECT" \
      --zone="$z" \
      --machine-type="$TYPE" \
      --provisioning-model="$prov_model" \
      --image-family="$IMAGE_FAMILY" \
      --image-project="$IMAGE_PROJECT" \
      --boot-disk-size="${DISK_GB}GB" \
      --boot-disk-type=pd-balanced \
      --maintenance-policy=TERMINATE \
      --max-run-duration="$MAX" \
      --instance-termination-action=DELETE \
      --scopes=storage-rw,compute-rw \
      --quiet; then
      echo "Created $VM ($prov_model) in $z."
      return 0
    fi
  done
  echo "No capacity for $TYPE ($prov_model) in any configured zone: $target_zones" >&2
  exit 1
}

cmd_setup() {
  local z
  z=$(find_zone)
  echo "Waiting for SSH on $VM ($z)..."
  for _ in $(seq 1 12); do
    if on_vm "true" >/dev/null 2>&1; then break; fi
    sleep 5
  done

  local script
  script=$(cat <<EOF
set -euo pipefail
ROOT_SRC=\$(findmnt -no SOURCE /)
if [[ "\$ROOT_SRC" =~ ^(/dev/[^0-9]+|(/dev/nvme[0-9]+n[0-9]+)p)([0-9]+)\$ ]]; then
  DISK=\${ROOT_SRC%p*}; PART=\${ROOT_SRC##*[^0-9]}
  [[ "\$ROOT_SRC" != *nvme* ]] && DISK=\${ROOT_SRC%%[0-9]*}
  sudo growpart "\$DISK" "\$PART" 2>/dev/null || true
  sudo resize2fs "\$ROOT_SRC" 2>/dev/null || true
fi
sudo apt-get update -qq && sudo apt-get install -y -qq zstd g++ git >/dev/null 2>&1 || true

if ! command -v uv >/dev/null 2>&1 && [[ ! -x "\$HOME/.local/bin/uv" ]]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="\$HOME/.local/bin:\$PATH"
if [[ ! -f "\$HOME/ptw-env/.ready" ]]; then
  [[ -x "\$HOME/ptw-env/bin/python" ]] || uv venv --python 3.11 "\$HOME/ptw-env"
  uv pip install --python "\$HOME/ptw-env/bin/python" torch==2.8.0 --index-url https://download.pytorch.org/whl/cu129
  uv pip install --python "\$HOME/ptw-env/bin/python" torch_scatter --find-links https://data.pyg.org/whl/torch-2.8.0+cu129.html
  uv pip install --python "\$HOME/ptw-env/bin/python" 'warp-lang>=1.20' numpy pandas numba tqdm 'laspy[lazrs]' plyfile networkx scikit-learn scipy scikit-fmm tensorboard pytest
  touch "\$HOME/ptw-env/.ready"
fi

if [[ ! -d "\$HOME/PointsToWood/.git" ]]; then
  git clone --branch '$BRANCH' --single-branch '$REPO' "\$HOME/PointsToWood"
else
  git -C "\$HOME/PointsToWood" fetch origin '$BRANCH'
  git -C "\$HOME/PointsToWood" checkout '$BRANCH'
  git -C "\$HOME/PointsToWood" pull --ff-only
fi

cd "\$HOME/PointsToWood"
if [[ ! -d data/train ]]; then
  if [[ '$REBUILD_SPLIT' != '1' ]] && gcloud storage ls '$GCS_CACHE' >/dev/null 2>&1; then
    echo "Pulling fast pre-thinned split cache from $GCS_CACHE..."
    gcloud storage cat '$GCS_CACHE' | zstd -dq | tar -xf -
  else
    mkdir -p library
    gcloud storage cp --no-clobber '$GCS_LIB/*.zst' library/ --quiet
    ls library/*.zst | xargs -P \$(nproc) -I{} sh -c 'zstd -dq --rm "\$1"' _ {}
    "\$HOME/ptw-env/bin/python" split_library.py library
  fi
fi

"\$HOME/ptw-env/bin/python" -c 'import torch, torch_scatter, warp; from torch.utils.tensorboard import SummaryWriter; assert torch.cuda.is_available(); print("OK:", torch.cuda.get_device_name(0), "torch", torch.__version__, "warp", warp.__version__)'
df -h /
EOF
)
  on_vm "$script"
}

cmd_cache() {
  local script
  script=$(cat <<EOF
set -euo pipefail
cd "\$HOME/PointsToWood"
"\$HOME/ptw-env/bin/python" -c 'from src.trainer import _plots; _plots(".", "train"); _plots(".", "val")'
find data/train data/val data/eval \( -path 'data/train/*' -name '*.ptw.npz' -o -path 'data/val/*' \( -name '*.ptw.npz' -o -name '*.ply' \) -o -path 'data/eval/*' -name '*.ply' \) | sort > /tmp/cache_files.txt
echo "Packing \$(wc -l < /tmp/cache_files.txt) files to $GCS_CACHE..."
tar -h -T /tmp/cache_files.txt -cf - | zstd -T0 -6 -q | gcloud storage cp - '$GCS_CACHE' --quiet
rm -f /tmp/cache_files.txt
gcloud storage du --summarize --readable-sizes '$GCS_CACHE' --quiet
EOF
)
  on_vm "$script"
}

cmd_speed() {
  on_vm 'cd ~/PointsToWood && PLOT=$(find data/train -name "*.ply" | head -n 1) && ~/ptw-env/bin/python tests/speed.py "$PLOT"'
}

cmd_start() {
  local z
  z=$(find_zone)
  local gcs_dst="$GCS_RUNS/$RUN"
  local runner
  runner=$(cat <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd "\$HOME/PointsToWood"
RUN='$RUN'
GCS_DST='$gcs_dst'
AUTO_DELETE='$AUTO_DELETE'
VM='$VM'
ZONE='$z'
PROJECT='$PROJECT'

sync_gcs() {   # fails when anything could not be uploaded
  local failed=0 f
  gcloud storage rsync "results/\$RUN" "\$GCS_DST/results" --recursive --quiet 2>/dev/null || failed=1
  for f in "model/\$RUN.pth" "model/\$RUN-last.pth"; do
    if [[ -f "\$f" ]]; then gcloud storage cp "\$f" "\$GCS_DST/model/" --quiet 2>/dev/null || failed=1; fi
  done
  return \$failed
}

cleanup() {
  local rc=\$? saved=0 try
  kill "\$SYNC_PID" 2>/dev/null || true
  for try in 1 2 3; do
    if sync_gcs; then saved=1; break; fi
    sleep 20
  done
  if [[ "\$saved" == "0" ]]; then
    echo "Finished with exit \$rc, but the upload to \$GCS_DST failed: VM \$VM is kept, and still costs money, until you delete it or it reaches its time limit."
  elif [[ "\$AUTO_DELETE" == "1" ]]; then
    echo "Finished with exit \$rc and synced to \$GCS_DST. Self-deleting VM \$VM (\$ZONE)..."
    gcloud compute instances delete "\$VM" --zone="\$ZONE" --project="\$PROJECT" --quiet
  fi
  exit \$rc
}

( while sleep 120; do sync_gcs || true; done ) &
SYNC_PID=\$!
trap cleanup EXIT

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "\$HOME/ptw-env/bin/python" train.py --name "\$RUN" $ARGS &
TRAIN_PID=\$!
trap 'kill -TERM "\$TRAIN_PID" 2>/dev/null || true; wait "\$TRAIN_PID" 2>/dev/null || true; exit 143' TERM INT
wait "\$TRAIN_PID"
EOF
)
  local runner_b64
  runner_b64=$(printf '%s' "$runner" | base64 -w 0)
  local launch
  launch=$(cat <<EOF
set -euo pipefail
cd "\$HOME/PointsToWood"
mkdir -p model "results/$RUN"
if [[ '$ARGS' == *--resume* ]]; then
  gcloud storage cp '$gcs_dst/model/${RUN}-last.pth' model/ --quiet || true
  gcloud storage cp '$gcs_dst/model/${RUN}.pth' model/ --quiet || true
  gcloud storage rsync '$gcs_dst/results' "results/$RUN" --recursive --quiet || true
fi
echo '$runner_b64' | base64 -d > /tmp/run_ptw3.sh
chmod +x /tmp/run_ptw3.sh
setsid -f /tmp/run_ptw3.sh > "results/$RUN/train.log" 2>&1 < /dev/null
echo "Started run '$RUN' on $VM ($z) -> syncing to $gcs_dst (AUTO_DELETE=$AUTO_DELETE)"
EOF
)
  on_vm "$launch"
}

cmd_logs() {
  on_vm "tail -n 60 -f ~/PointsToWood/results/$RUN/train.log"
}

cmd_tb() {
  local z
  z=$(find_zone)
  on_vm "pgrep -f 'tensorboard.*6006' >/dev/null || setsid -f ~/ptw-env/bin/tensorboard --logdir ~/PointsToWood/results --host 127.0.0.1 --port 6006 > ~/tb.log 2>&1 < /dev/null"
  echo "TensorBoard forwarding to http://localhost:$PORT (Ctrl+C to close tunnel)..."
  gcloud compute ssh "$VM" \
    --project="$PROJECT" \
    --zone="$z" \
    --quiet \
    -- -N -L "${PORT}:127.0.0.1:6006" -o ServerAliveInterval=15
}

cmd_fetch() {
  local gcs_dst="$GCS_RUNS/$RUN"
  mkdir -p model "results/$RUN"
  gcloud storage cp "$gcs_dst/model/${RUN}.pth" model/ --project="$PROJECT" --quiet || true
  gcloud storage cp "$gcs_dst/model/${RUN}-last.pth" model/ --project="$PROJECT" --quiet || true
  gcloud storage rsync "$gcs_dst/results" "results/$RUN" --recursive --project="$PROJECT" --quiet
  ls -la model "results/$RUN"
}

cmd_delete() {
  local z
  z=$(find_zone)
  gcloud compute instances delete "$VM" --project="$PROJECT" --zone="$z" --quiet
  gcloud compute instances list --project="$PROJECT" --limit=20 --format="table(name,zone.basename(),machineType.basename(),status)" --quiet
}

case "${1:-}" in
  create) cmd_create ;;
  setup)  cmd_setup ;;
  cache)  cmd_cache ;;
  speed)  cmd_speed ;;
  start)  cmd_start ;;
  logs)   cmd_logs ;;
  tb)     cmd_tb ;;
  fetch)  cmd_fetch ;;
  delete) cmd_delete ;;
  up)     cmd_create && cmd_setup && cmd_start ;;
  *)      sed -n '2,18p' "$0" ;;
esac

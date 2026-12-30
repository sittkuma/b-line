#!/usr/bin/env bash
# Dory 2.0 on an Intel Arc B390 (Panther Lake, Core Ultra X7 358H) with rootless Podman: made for hosts where nothing
# can be installed, such as Fedora Silverblue. docs/ptl-b390.md, "Dory 2.0 (4B), with Podman".
#
#   scripts/b390-dory2.sh check                 the host side: the render node and the xe driver
#   scripts/b390-dory2.sh build                 build the image, kernels compiled for ptl-h
#   scripts/b390-dory2.sh fetch                 download the model pack
#   scripts/b390-dory2.sh serve [--ui] [server args]
#                                               serve on 127.0.0.1; --ui opens the chat page (scripts/ui/dory.html) once
#                                               it is ready; the other arguments go last, so they win
#
# Settings (environment): PACK=Q8_0|W4_G32-Q8|Q8_0-abliterated [Q8_0], MODELS=DIR [~/models/dory2-4b], PORT [8000], JOBS [4],
# IMAGE [localhost/bline-b390]. XEN_* variables that are set are passed to the server.
set -euo pipefail
cd "$(dirname "$0")/.."
IMAGE=${IMAGE:-localhost/bline-b390}
MODELS=${MODELS:-$HOME/models/dory2-4b}
PACK=${PACK:-Q8_0}
PORT=${PORT:-8000}
JOBS=${JOBS:-4}
REPO=nxtlvltech/NVIDIA-Nemotron-Labs-Dory2.0-4B-B-Line
# Dory 2.0 with its refusals removed (not by NVIDIA), unquantized; this exact version of it
ABL_REPO=javiermtinez/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16-abliterated
ABL_REV=c1513ffe5ace674f52b0929e9f194425615946fd

die() { echo "b390-dory2: $*" >&2; exit 1; }
[[ $PACK == Q8_0 || $PACK == W4_G32-Q8 || $PACK == Q8_0-abliterated ]] || die "PACK=$PACK (Q8_0, W4_G32-Q8 or Q8_0-abliterated)"

check() {
  local node driver found=0
  for node in /sys/class/drm/renderD*; do
    [[ -e $node/device/vendor && $(<"$node/device/vendor") == 0x8086 ]] || continue
    driver=$(basename "$(readlink -f "$node/device/driver")")
    echo "b390-dory2: /dev/dri/${node##*/}: Intel $(<"$node/device/device"), driver $driver"
    [[ $driver == xe ]] || { echo "b390-dory2:   the engine needs the xe driver, not $driver" >&2; continue; }
    [[ -r /dev/dri/${node##*/} && -w /dev/dri/${node##*/} ]] ||
      { echo "b390-dory2:   this user cannot open it: join the group that owns it" >&2; continue; }
    found=1
  done
  ((found)) || die "no usable Intel GPU render node"
}

# Opens the chat page once the server answers; gives up when the server's process ($$: serve ends in an exec) is gone.
open_ui() {
  local page="file://$PWD/scripts/ui/dory.html"
  [[ $PORT == 8000 ]] || page+="?server=http://127.0.0.1:$PORT"
  until curl -sf -o /dev/null -m 2 "http://127.0.0.1:$PORT/health"; do
    kill -0 $$ 2>/dev/null || return 0
    sleep 1
  done
  xdg-open "$page" >/dev/null 2>&1 || echo "b390-dory2: no browser opened; the chat page is $page" >&2
}

# Downloads the unquantized checkpoint (8.2 GB), makes the Q8_0 pack from it and deletes the download.
fetch_abliterated() {
  local src=$MODELS/.abliterated-bf16
  [[ ! -f $MODELS/$PACK/model.safetensors ]] || return 0
  mkdir -p "$src"
  podman run --rm --security-opt label=disable -v "$MODELS:/models" -v "$PWD/scripts/pack-dory2.py:/pack.py:ro" \
    docker.io/library/python:3.13-slim sh -ec '
      pip install -q --root-user-action=ignore huggingface_hub numpy
      hf download "$1" --revision "$2" --local-dir /models/.abliterated-bf16
      hf download "$3" --include Q8_0/pack_meta.json --local-dir /models/.abliterated-bf16/recipe
      cd /models/.abliterated-bf16
      printf "%s\n" "34e85071c637cbedb289aeec05dc7579d2f7c397eb8758a517a9e1d73d577fd9  model-00001-of-00002.safetensors" \
        "727a7470e908fd0ba2448167499cafe8c4fbeaf353e7e6c644237c87b55fe82f  model-00002-of-00002.safetensors" | sha256sum -c --quiet
      [ ! -f /models/Q8_0/model.safetensors ] || set -- --compare /models/Q8_0
      case $1 in --compare) ;; *) set -- ;; esac
      python3 /pack.py . /models/Q8_0-abliterated --recipe recipe/Q8_0/pack_meta.json "$@"' \
    sh "$ABL_REPO" "$ABL_REV" "$REPO"
  rm -rf "$src"
}

cmd=${1:-}
[[ $# -eq 0 ]] || shift
[[ $cmd == check ]] || command -v podman >/dev/null || die "podman not found (run this on the host, not in a toolbox)"
case $cmd in
  check) check ;;
  build)
    podman build -f docker/Dockerfile --target runtime -t "$IMAGE" \
      --build-arg BASE=docker.io/library/ubuntu:26.04 \
      --build-arg XEN_SYCL_DEVICE=ptl-h \
      --build-arg XEN_BUILD_JOBS="$JOBS" \
      --build-arg "XEN_BUILD_TARGETS=xenithium-server xenithium-bench" \
      --build-arg XEN_BUILD_REV="$(git describe --always --dirty 2>/dev/null || echo unknown)" .
    ;;
  fetch)
    mkdir -p "$MODELS"
    # label=disable: SELinux would otherwise keep the container out of the folder, and relabelling it is not ours to do
    if [[ $PACK == Q8_0-abliterated ]]; then
      fetch_abliterated
    else
      podman run --rm --security-opt label=disable -v "$MODELS:/models" docker.io/library/python:3.13-slim \
        sh -c 'pip install -q --root-user-action=ignore huggingface_hub && exec hf download "$1" --include "$2/*" --local-dir /models' \
        sh "$REPO" "$PACK"
    fi
    [[ -f $MODELS/$PACK/config.json ]] || die "$MODELS/$PACK/config.json is missing after the download"
    if [[ -f $MODELS/$PACK/SHA256SUMS ]]; then (cd "$MODELS/$PACK" && sha256sum -c --quiet SHA256SUMS); fi
    echo "b390-dory2: $MODELS/$PACK is ready"
    ;;
  serve)
    ui=0 args=()
    for a in "$@"; do if [[ $a == --ui ]]; then ui=1; else args+=("$a"); fi; done
    check
    [[ -f $MODELS/$PACK/config.json ]] || die "no model in $MODELS/$PACK (run: PACK=$PACK $0 fetch)"
    export XEN_QUEUE_PRIORITY=${XEN_QUEUE_PRIORITY:-low}  # the B390 also draws the desktop
    envs=()
    while IFS= read -r v; do envs+=(-e "$v"); done < <(compgen -e | grep '^XEN_' || true)
    if ((ui)); then open_ui & fi
    exec podman run --rm --init --name bline-dory2 --network host --security-opt label=disable \
      --device /dev/dri --group-add keep-groups -v "$MODELS:/models:ro" ${envs[@]+"${envs[@]}"} "$IMAGE" \
      build/xenithium-server --model "/models/$PACK" --tp 1 --card 0 --slots 1 --context 262144 --kv int8 \
      --dory-loop-draft 0 --thinking-budget 32768 --prefix-live 1 --prefix-mark-min 256 --host 127.0.0.1 --port "$PORT" ${args[@]+"${args[@]}"}
    ;;
  *) sed -n '2,13p' "$0" >&2; exit 2 ;;
esac

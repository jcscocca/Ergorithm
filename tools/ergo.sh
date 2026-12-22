#!/bin/sh
# Ergo at 3 bits across two Macs. ergo.sh host (the first Mac) | worker (the second) | ask "<question>" | status | dump | stop
# On one 512 GB Mac: ergo.sh solo, in place of host and worker. Nobody has run that yet. For several agents at once: host agents, or solo agents.
# Settings: ergo.env beside this file, or the environment. Stop the host first, then the worker: RUNNING.md says why.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
[ ! -f "$HERE/ergo.env" ] || . "$HERE/ergo.env"
MLX=${MLX:-$HERE/mlx-serve-ergo/mlx-serve}       # bundle.sh's folder
MODELS=${MODELS:-$HERE/models}                   # holds ergo-3bit, this Mac's half, and nothing else
DRAFTER=${DRAFTER-$HERE/ergo-dspark}             # the first Mac's; empty: no drafting
case "${1:-}" in host | worker)
  LINK=${LINK:?set LINK in ergo.env: the first Mac\'s Thunderbolt address and a free port, as 10.0.1.1:7600}
  DEVICE=${DEVICE:?set DEVICE in ergo.env: the Thunderbolt port\'s RDMA device, as rdma_en3 (ibv_devices lists them). Two cables: rdma_en3+rdma_en4}
  DEVICE=$(echo "$DEVICE" | tr , +)               # older ergo.env files have a comma
esac
case "${1:-} ${2:-}" in
  "host agents" | "solo agents") CHUNK=${CHUNK:-2048} DISK=${DISK-40GB} ;; # ergo.env's own win
  "host "?* | "solo "?*) echo "ergo.sh $1 takes only: agents" >&2; exit 2 ;;
esac
PORT=${PORT:-8091}
NAME=ergo-3bit
DISK=${DISK:-}                                   # as 30GB: how much of each Mac's SSD may hold conversations that no longer fit in memory
RUN=$HERE/run
mkdir -p "$RUN/home"

# The fastest settings that keep the answers. Both Macs need the same ones.
on() { for v in "$@"; do eval "export ERGO_$v=\${ERGO_$v-1}"; done; }
on TFQ_BANK_VIEW TFQ_SHUFFLE TFQ_ALU TFQ_PROMPT_64 WIDE_8BIT_SCALES FUSED_NORMS DENSE_FEW_F32 DECODE_PIPELINE FUSE_QKV FUSE_ROUTE FUSE_ROUTE_ROT \
  DSPARK_NUCLEUS DSPARK_CATCHUP DSPARK_JOINT DSPARK_PAIR DSPARK_FAST_LAW DSPARK_CHAIN WIDE_ROWS VERIFY_PIPELINE ROUTER_FEW SANDWICH_WIDE MERGE_CAST
export ERGO_HEAD_FEW="${ERGO_HEAD_FEW-tensor}" ERGO_DSPARK_MAX="${ERGO_DSPARK_MAX-7}" ERGO_DSPARK_JOINT_MAX="${ERGO_DSPARK_JOINT_MAX-4}"
if [ "${1:-}" = solo ]; then
  CHUNK=2048 POOL=2147483648
else
  CHUNK=${CHUNK:-4096} POOL=6442450944              # how much of a prompt is read at a time
  on GATHER_ROWS TP_COPY SHARED_BALANCE FUSE_SUM_PACK PROMPT_SUM_OVERLAP
  export ERGO_PROMPT_SUM_BITS="${ERGO_PROMPT_SUM_BITS-12}" ERGO_VERIFY_SUM_BITS="${ERGO_VERIFY_SUM_BITS-12}" ERGO_BALANCE_SHARED_NS="${ERGO_BALANCE_SHARED_NS-100000}"
fi
# Skipping the experts' zeros, with sparse_down.py's file.
if [ -f "$MODELS/$NAME/ergo-sparse-down.ergo" ]; then
  on SPARSE_DOWN SPARSE_OUT SPARSE_LIVE_SPLIT ROUTE_WIDE
  export ERGO_BALANCE_EXPERT_NS="${ERGO_BALANCE_EXPERT_NS-25000}"
fi
export ERGO_BALANCE_EXPERT_NS="${ERGO_BALANCE_EXPERT_NS-34000}"
[ -z "$DRAFTER" ] || export ERGO_DSPARK_PACK="$DRAFTER"
[ ! -f "$HERE/draft-vocab.json" ] || export ERGO_DSPARK_VOCAB="${ERGO_DSPARK_VOCAB-$HERE/draft-vocab.json}"
export MLX_SERVE_CACHE_LIMIT="${MLX_SERVE_CACHE_LIMIT-$POOL}" # MLX's own pool, 8 GiB by default

ours() { [ -f "$RUN/$1.pid" ] && ps -p "$(cat "$RUN/$1.pid")" -o command= 2>/dev/null | grep -qF "$MLX"; }
case "${1:-}" in
  host | solo)
    ! ours host || { echo "already running"; exit 1; }
    # For two Macs, no --model: it would load before the worker joins.
    if [ "$1" = solo ]; then set -- solo --model "$MODELS/$NAME"; else set -- host --dist-model "$MODELS/$NAME" --dist tensor --dist-coordinator "$LINK" --dist-device "$DEVICE"; fi
    mode=$1; shift
    HOME="$RUN/home" nohup "$MLX" --serve --host 127.0.0.1 --port "$PORT" --model-dir "$MODELS" "$@" \
      --max-concurrent 4 --ctx-size 131072 --prefill-chunk "$CHUNK" --kv-quant off --prefix-cache-entries 8 --prefix-cache-mem 8GB \
      $([ -z "$DISK" ] || echo --prefix-cache-disk "$DISK") --no-pld --no-mtp $([ -n "$DRAFTER" ] || echo --no-drafter) --no-plugins --log-file off \
      > "$RUN/host.log" 2>&1 < /dev/null &
    echo $! > "$RUN/host.pid"
    nohup caffeinate -i -s -w "$(cat "$RUN/host.pid")" > /dev/null 2>&1 &
    [ "$mode" = solo ] || echo "started; now start the worker on the other Mac"
    echo "Log: $RUN/host.log"
    ;;
  worker)
    ! ours worker || { echo "already running"; exit 1; }
    caffeinate -i -s -w $$ &
    HOME="$RUN/home" "$MLX" worker --coordinator "$LINK" --device "$DEVICE" --model-dir "$MODELS" &
    echo $! > "$RUN/worker.pid"
    wait "$(cat "$RUN/worker.pid")"
    ;;
  ask)
    curl -s -m 1800 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
      -d "$(python3 -c 'import json, sys; print(json.dumps({"model": sys.argv[1], "max_tokens": 2000, "temperature": 1.0, "top_p": 0.99, "enable_thinking": False, "messages": [{"role": "user", "content": sys.argv[2]}]}))' "$NAME" "${2:?a question}")" |
      python3 -c 'import json, sys; d = json.load(sys.stdin); print(d["choices"][0]["message"]["content"] if "choices" in d else d)'
    ;;
  status)
    for n in host worker; do ours $n && echo "$n is running, pid $(cat "$RUN/$n.pid")"; done
    vm_stat | awk '/page size/ {p = $8} /wired down/ {printf "wired %.0f GiB\n", $4 * p / 2^30}'
    ;;
  dump)
    for n in host worker; do
      ours $n || continue
      out=$RUN/$n-$(date +%Y%m%d-%H%M%S).txt
      { ps -p "$(cat "$RUN/$n.pid")" -o pid=,etime=,%cpu=; sample "$(cat "$RUN/$n.pid")" 3; [ $n = worker ] || tail -n 500 "$RUN/host.log"; } > "$out" 2>&1
      echo "$n: $out"
    done
    ;;
  stop)
    for n in host worker; do
      ours $n || continue
      kill "$(cat "$RUN/$n.pid")"
      i=0; while ours $n && [ $i -lt 90 ]; do sleep 1; i=$((i + 1)); done
      if ours $n; then echo "$n has not stopped yet. Don't kill it: see RUNNING.md"; else echo "stopped $n"; fi
    done
    ;;
  *) sed -n 2,4p "$0"; exit 2 ;;
esac

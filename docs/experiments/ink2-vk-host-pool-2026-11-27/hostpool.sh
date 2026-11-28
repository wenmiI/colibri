#!/usr/bin/env bash
# hostpool.sh <tag> [env...]: Q4_K_XL on the hand-off branch, a code prompt (512 out) and the 8K needle, greedy,
# with the lowest MemAvailable seen while it runs
E=$KIT; T=${TREE_OVR:-$FIX}; tag=$1; shift
port=$((18700 + RANDOM % 90))
pid=$(TREE=$T HIST=$E/q4/hist MDIR=$MODEL $E/step1/coli_serve.sh 24576 $port $tag COLI_PREFIX_STORE=0 COLI_VK_STAGED=1 "$@") || { echo "$tag: server failed"; exit 1; }
$E/step1/watchdog.sh $pid $E/logs/coli-$tag.log > $E/q4/$tag.watchdog 2>&1 & w=$!
( lo=999999; while kill -0 $pid 2>/dev/null; do a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo); [ $a -lt $lo ] && lo=$a && echo $lo > $E/q4/$tag.memlo; sleep 2; done ) & mw=$!
model=$(curl -s http://127.0.0.1:$port/v1/models | python3 -I -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
curl -s -m 600 http://127.0.0.1:$port/v1/chat/completions -H 'Content-Type: application/json' -d "{\"model\":\"$model\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hello.\"}],\"max_tokens\":16,\"temperature\":0}" -o /dev/null
NB_EXTRA='{"temperature": 0}' python3 -I $E/step1/nbench.py run http://127.0.0.1:$port "$model" $E/mtp/prompts/code.txt 0 $E/q4/$tag-c.json ${MAXC:-512} | python3 -I -c 'import json,sys; r=json.loads(sys.stdin.read()); print("  code: prefill", r["prefill_s"], "s, decode", r["decode_tok_s"], "tok/s over", r["completion_tokens"])'
[ -n "$SKIPN" ] || NB_EXTRA='{"enable_thinking": true, "temperature": 0}' python3 -I $E/step1/nbench.py run http://127.0.0.1:$port "$model" $E/mtp/prompts/needle8k.txt 0 $E/q4/$tag-n.json 2500 | python3 -I -c 'import json,sys; r=json.loads(sys.stdin.read()); print("  8k needle: prefill", r["prefill_s"], "s, decode", r["decode_tok_s"], "tok/s over", r["completion_tokens"], ", needle", r["score"], "/5")'
(cd $T/c && timeout 90 python3 ./coli stop --port $port | tail -1) >/dev/null; sleep 3; kill $w $mw 2>/dev/null; kill -0 $pid 2>/dev/null && kill -9 $pid
L=$(sed 's/\x1b\[[0-9;]*m//g' $E/logs/coli-$tag.log)
echo "$L" | grep -E 'RAM plan|host pool|tier inkling: on' | sed 's/^/  /' | cut -c1-330
echo "$L" | grep -E 'inkling2 chain: [0-9]+ forwards' | tail -1 | grep -oE "[0-9]+ forwards|[0-9.]+ ms waiting|[0-9.]+ ms of routed experts on the host|[0-9]+ layer steps' experts in the frame|[0-9.]+ MiB on the device" | paste -sd, | sed 's/^/  chain: /'
echo "$L" | grep -E 'tier inkling turn' | tail -1 | grep -oE 'CPU RAM hits [0-9]+, disk loads [0-9]+|uploads [0-9]+ \([0-9.]+ GiB|CPU share [0-9.]+ ms|hybrid[^|]*' | paste -sd, | sed 's/^/  tier: /' | cut -c1-400
echo "  lowest MemAvailable: $(cat $E/q4/$tag.memlo 2>/dev/null) MiB"
[ -s $E/q4/$tag.watchdog ] && cat $E/q4/$tag.watchdog
true

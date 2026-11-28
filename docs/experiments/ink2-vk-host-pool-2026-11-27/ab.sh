#!/usr/bin/env bash
# ab2.sh: dev against the host pool change at default settings. Q4_K_XL: the code answer (512 tokens) and
# the 8K needle (thinking on), greedy, two interleaved rounds; Q3_K_XL (every expert on the card): the same once each
Q=$KIT/q4; E=$KIT; DEV=$DEV
one(){ q=$1 arm=$2 tag=$3; t=$(sensors | awk '/Tctl/{gsub(/[+°C]/,"",$2); print int($2)}'); [ "$t" -ge 80 ] && { echo "Tctl $t: stop"; exit 1; }
  T=$FIX; [ $arm = dev ] && T=$DEV; H=$Q/hist; [ $q = q3 ] && H=$E/step1/hist
  port=$((18900 + RANDOM % 90))
  pid=$(TREE=$T HIST=$H MDIR=$MODEL $E/step1/coli_serve.sh 24576 $port $tag COLI_PREFIX_STORE=0 COLI_VK_STAGED=1) || { echo "$tag: server failed"; return; }
  $E/step1/watchdog.sh $pid $E/logs/coli-$tag.log > $Q/$tag.watchdog 2>&1 & w=$!
  ( lo=999999; while kill -0 $pid 2>/dev/null; do a=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo); [ $a -lt $lo ] && lo=$a && echo $lo > $Q/$tag.memlo; sleep 2; done ) & mw=$!
  model=$(curl -s http://127.0.0.1:$port/v1/models | python3 -I -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
  curl -s -m 600 http://127.0.0.1:$port/v1/chat/completions -H 'Content-Type: application/json' -d "{\"model\":\"$model\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hello.\"}],\"max_tokens\":16,\"temperature\":0}" -o /dev/null
  c=$(NB_EXTRA='{"temperature": 0}' python3 -I $E/step1/nbench.py run http://127.0.0.1:$port "$model" $E/mtp/prompts/code.txt 0 $Q/$tag-c.json 512 | python3 -I -c 'import json,sys; r=json.loads(sys.stdin.read()); print(r["decode_tok_s"], r["completion_tokens"])')
  n=$(NB_EXTRA='{"enable_thinking": true, "temperature": 0}' python3 -I $E/step1/nbench.py run http://127.0.0.1:$port "$model" $E/mtp/prompts/needle8k.txt 0 $Q/$tag-n.json 2500 | python3 -I -c 'import json,sys; r=json.loads(sys.stdin.read()); print(r["prompt_tokens"], r["prefill_s"], r["decode_tok_s"], r["completion_tokens"], r["score"])')
  (cd $T/c && timeout 90 python3 ./coli stop --port $port | tail -1) >/dev/null; sleep 3; kill $w $mw 2>/dev/null; kill -0 $pid 2>/dev/null && kill -9 $pid
  pool=$(sed 's/\x1b\[[0-9;]*m//g' $E/logs/coli-$tag.log | grep -oE 'host pool (on, [0-9]+ experts in [0-9.]+ GiB|off[^(]*)' | head -1)
  echo "$tag code_tok_s,tokens: $c | needle prompt,prefill_s,decode_tok_s,tokens,score: $n | memlo $(cat $Q/$tag.memlo) MiB | ${pool:-no pool}"
}
for r in 1 2; do for arm in dev fix; do one q4 $arm ab2-q4-$arm-r$r; done; done
for arm in dev fix; do one q3 $arm ab2-q3-$arm; done
echo "done $(date +%T)"

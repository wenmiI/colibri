#!/usr/bin/env bash
# matrix.sh: Q4 decode (a 256-token code answer, greedy), the pool's memory, the hybrid and the pool sizing apart
Q=$KIT/q4; DEV=$DEV
run(){ tag=$1; shift; t=$(sensors | awk '/Tctl/{gsub(/[+°C]/,"",$2); print int($2)}'); [ "$t" -ge 80 ] && { echo "Tctl $t: stop"; exit 1; }
  r=$(MAXC=256 SKIPN=1 bash $Q/hostpool.sh $tag "$@" 2>&1 | grep -E 'code:'); L=$(sed 's/\x1b\[[0-9;]*m//g' $KIT/logs/coli-$tag.log)
  f=$(echo "$L" | grep -E 'tier inkling turn' | tail -1 | grep -oE 'failed [0-9]+'); fr=$(echo "$L" | grep -E 'inkling2 chain: [0-9]+ forwards' | tail -1 | grep -oE '[0-9]+ forwards, [0-9]+ frames')
  echo "$tag |$r | $f | $fr"; }
run m-import1  COLI_VK_TIER_HOST=1 COLI_VK_HYBRID=0
run m-import0  COLI_VK_TIER_HOST=1 COLI_VK_HYBRID=0 COLI_VK_HOST_POOL_IMPORT=0
run m-import0-hyb COLI_VK_TIER_HOST=1 COLI_VK_HOST_POOL_IMPORT=0
TREE_OVR=$DEV run m-dev-import0 COLI_VK_TIER_HOST=1 COLI_VK_HYBRID=0 COLI_VK_HOST_POOL_IMPORT=0
echo "done $(date +%T)"

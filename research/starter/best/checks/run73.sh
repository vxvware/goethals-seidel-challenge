#!/bin/sh
# order-73 units.  First 11: (0,0) plus random.Random(20261215): sample(range(512),10), then randrange(542) per class.
# Last 10: random.Random(20261216): random D row with a signature, random piece, random A code in it,
# class = label(A) xor label(D), new classes only (weights units by the pairs they own).
S=${WORK:?set WORK to the scratch directory}
export BIN=$S/bin
for u in 0:0 364:289 123:46 496:254 274:111 337:541 137:421 236:493 67:152 264:459 95:336 288:256 489:477 149:300 57:455 263:482 502:164 280:180 461:481 150:268 31:464; do
  c=${u%%:*}; p=${u##*:}
  echo "== n=73 unit class $c piece $p $(date +%T)"
  sh "$(dirname "$0")/run_unit_check.sh" 73 9 542 $c $p 3000 7 $S/dlist73.bin $S/n73 4 2>&1 | tail -6
done
echo "ALL DONE $(date +%T)"

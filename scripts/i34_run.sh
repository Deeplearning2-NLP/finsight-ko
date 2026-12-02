#!/bin/bash
# I3 (big-dev reranker check) + I4 (out-of-domain retrieval). No test split. Resumable (.done_i34_*). Log outputs/midterm/logs/i34.log
cd /mnt/urp_jwl_shared/bk/finsight-ko
export HF_HOME=/mnt/urp_jwl_shared/bk/hf_cache TOKENIZERS_PARALLELISM=false
L=outputs/midterm/logs/i34.log; D=outputs/midterm/logs; P=.venv/bin/python
log(){ echo "[$(date '+%F %T')] $*" | tee -a $L; }
step(){ n=$1; g=$2; shift 2; [ -f $D/.done_i34_$n ] && return 0; log "start $n (gpu $g)"; CUDA_VISIBLE_DEVICES=$g "$@" >> $D/i34_$n.log 2>&1 && { touch $D/.done_i34_$n; log "done $n"; } || { log "FAIL $n"; return 1; }; }
( step rr_bge_s43 2 $P scripts/train_reranker_m.py --base BAAI/bge-reranker-v2-m3 --tag bge_s43 --seed 43 ) &
( step rr_bge_s44 3 $P scripts/train_reranker_m.py --base BAAI/bge-reranker-v2-m3 --tag bge_s44 --seed 44 ) &
( step dl_kostrategy 1 $P scripts/download_kostrategyqa.py ) &
wait
step i4 1 $P scripts/i4_out_of_domain.py
step i3 2 $P scripts/i3_bigdev_rerank.py
log "I34 FINISHED"

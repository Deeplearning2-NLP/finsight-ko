#!/bin/bash
# I1/I2/I5 dev run (no test). Resumable via .done_i125_*. Log: outputs/midterm/logs/i125.log
cd /mnt/urp_jwl_shared/bk/finsight-ko
export HF_HOME=/mnt/urp_jwl_shared/bk/hf_cache TOKENIZERS_PARALLELISM=false VLLM_USE_FLASHINFER_SAMPLER=0 CUDA_VISIBLE_DEVICES=${GPU:-0}
L=outputs/midterm/logs/i125.log; D=outputs/midterm/logs
log(){ echo "[$(date '+%F %T')] $*" | tee -a $L; }
step(){ n=$1; shift; [ -f $D/.done_i125_$n ] && return 0; log "start $n"; "$@" >> $D/i125_$n.log 2>&1 && { touch $D/.done_i125_$n; log "done $n"; } || { log "FAIL $n"; exit 1; }; }
step contexts .venv/bin/python scripts/numeric_qa_v2.py contexts
step generate /mnt/urp_jwl_shared/bk/vllm-venv/bin/python scripts/numeric_qa_v2.py generate
step grade .venv/bin/python scripts/numeric_qa_v2.py grade
log "I125 FINISHED"

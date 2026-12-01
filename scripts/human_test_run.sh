#!/bin/bash
# Human-written new test: build -> retrieval -> numeric (once each, locked) -> figures. Run in tmux so a VPN drop does
# not stop it:   tmux new -d -s human "bash scripts/human_test_run.sh"   ; log outputs/midterm/logs/human_test.log
# Precondition: docs/deliverables/human_test/human_test_sheet.csv filled by the team (protocol: docs/human_test_protocol.md)
cd /mnt/urp_jwl_shared/bk/finsight-ko
export HF_HOME=/mnt/urp_jwl_shared/bk/hf_cache TOKENIZERS_PARALLELISM=false VLLM_USE_FLASHINFER_SAMPLER=0
L=outputs/midterm/logs/human_test.log; V=/mnt/urp_jwl_shared/bk/vllm-venv/bin/python; P=.venv/bin/python
GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2<1000{print $1; exit}')
[ -z "$GPU" ] && { echo "no free GPU" | tee -a $L; exit 1; }
log(){ echo "[$(date '+%F %T')] $*" | tee -a $L; }
run(){ log "start $1"; shift; "$@" >> $L 2>&1 && log "done" || { log "FAIL"; exit 1; }; }
run build $P scripts/human_test_build.py
run retrieval env CUDA_VISIBLE_DEVICES=$GPU $P scripts/human_test_eval.py retrieval
run numeric_gen env CUDA_VISIBLE_DEVICES=$GPU $V scripts/human_test_eval.py numeric_gen
run numeric_grade $P scripts/human_test_eval.py numeric_grade
run figures $P scripts/final_figures.py
log "HUMAN TEST FINISHED (results: outputs/midterm/human_test/, figure: docs/final/fig_main_gain.png)"

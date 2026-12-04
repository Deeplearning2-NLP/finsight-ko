#!/bin/bash
# Human-written new test: lock check -> retrieval -> numeric (once each, locked) -> report -> figures. Run in tmux so a
# VPN drop does not stop it:   tmux new -d -s human "bash scripts/human_test_run.sh"   ; log outputs/midterm/logs/human_test.log
# --dryrun: same pipeline on own dev items (scripts/human_test_dryrun_data.py), everything under outputs/dryrun/, no
#           human item is read, docs/final is not touched, the stage locks live in outputs/dryrun/ and are cleared first.
# Items: data/eval/human_test_v1.jsonl (locked 12/5, hashes in docs/human_test_lock.sha256; any mismatch stops the run).
cd /mnt/urp_jwl_shared/bk/finsight-ko
export HF_HOME=/mnt/urp_jwl_shared/bk/hf_cache TOKENIZERS_PARALLELISM=false VLLM_USE_FLASHINFER_SAMPLER=0
V=/mnt/urp_jwl_shared/bk/vllm-venv/bin/python; P=.venv/bin/python
if [ "$1" = "--dryrun" ]; then
  D=outputs/dryrun; mkdir -p $D/human_test $D/figures; rm -f $D/human_test/.ran_*
  export FINSIGHT_HT_OUT=$D/human_test FINSIGHT_HT_DATA=$D/dev_as_human.jsonl FINSIGHT_FIG_OUT=$D/figures
  L=$D/human_test_dryrun.log; : > $L
else
  L=outputs/midterm/logs/human_test.log
fi
GPU=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2<1000{print $1; exit}')
log(){ echo "[$(date '+%F %T')] $*" | tee -a $L; }
[ -z "$GPU" ] && { log "no free GPU"; exit 1; }
log "GPU $GPU · HF_HOME $HF_HOME · disk: $(df -h --output=avail /mnt/urp_jwl_shared/bk | tail -1 | tr -d ' ') free on /mnt, $(df -h --output=avail $HOME | tail -1 | tr -d ' ') on \$HOME"
run(){ log "start $1"; shift; "$@" >> $L 2>&1 && log "done" || { log "FAIL"; exit 1; }; }
if [ "$1" = "--dryrun" ]; then
  run dryrun_data $P scripts/human_test_dryrun_data.py $FINSIGHT_HT_DATA
  [ -f docs/human_test_lock.sha256 ] && run lock_verify $P scripts/human_test_lock.py verify
else
  run lock_verify $P scripts/human_test_lock.py verify
fi
run retrieval env CUDA_VISIBLE_DEVICES=$GPU $P scripts/human_test_eval.py retrieval
run numeric_gen env CUDA_VISIBLE_DEVICES=$GPU $V scripts/human_test_eval.py numeric_gen
run numeric_grade $P scripts/human_test_eval.py numeric_grade
run report $P scripts/human_test_report.py
run figures $P scripts/final_figures.py
log "HUMAN TEST FINISHED (results: ${FINSIGHT_HT_OUT:-outputs/midterm/human_test}/, figure: ${FINSIGHT_FIG_OUT:-docs/final}/fig_main_gain.png)"

#!/bin/bash
# 13-week dev experiments (no test). 4 GPU lanes, resumable via .done_g13_* markers; survives VPN drops (run in tmux).
#   lane0 GPU0: LLM judge -> judge variants -> RAG unit-normalisation (dev) -> f_judge embeddings
#   lane1 GPU1: f_rule embeddings (3 seeds)      lane2 GPU2: r_rule embeddings (3 seeds)
#   lane3 GPU3: bge reranker on f_rule, then (after judge) bge on f_judge, r_judge embeddings
#   final GPU0: dev comparison (g3_dev_eval.py)
# Log: outputs/midterm/logs/g13.log
cd /mnt/urp_jwl_shared/bk/finsight-ko
export HF_HOME=/mnt/urp_jwl_shared/bk/hf_cache TOKENIZERS_PARALLELISM=false VLLM_USE_FLASHINFER_SAMPLER=0
L=outputs/midterm/logs/g13.log; D=outputs/midterm/logs; V=/mnt/urp_jwl_shared/bk/vllm-venv/bin/python; P=.venv/bin/python
log(){ echo "[$(date '+%F %T')] $*" | tee -a $L; }
step(){ n=$1; g=$2; shift 2; [ -f $D/.done_g13_$n ] && return 0; log "start $n (gpu $g)"
  CUDA_VISIBLE_DEVICES=$g "$@" >> $D/g13_$n.log 2>&1 && { touch $D/.done_g13_$n; log "done  $n"; } || { log "FAIL  $n"; return 1; }; }
waitfor(){ until [ -f $D/.done_g13_$1 ]; do [ -f $D/.fail_g13 ] && exit 1; sleep 30; done; }
emb(){ v=$1; s=$2; g=$3
  step tr_${v}_s$s $g $P scripts/train_embedding_m.py --neg hard --pairs data/train/pairs_m1_$v.jsonl --seed $s --tag ${v}_s$s || return 1
  step en_${v}_s$s $g $P scripts/eval_m.py --encode outputs/midterm/kure-m-${v}_s$s emb_m_${v}_s$s.npy || return 1; }
step sel_rule 1 $P scripts/pair_filter_select.py || exit 1
( step judge 0 $V scripts/pair_judge.py && step sel_judge 0 $P scripts/pair_filter_select.py && \
  step norm_gen 0 $V scripts/numeric_qa_norm.py generate && step norm_grade 0 $P scripts/numeric_qa_norm.py grade && \
  for s in 42 43 44; do emb f_judge $s 0 || exit 1; done ) || touch $D/.fail_g13 &
( for s in 42 43 44; do emb f_rule $s 1 || exit 1; done ) || touch $D/.fail_g13 &
( for s in 42 43 44; do emb r_rule $s 2 || exit 1; done ) || touch $D/.fail_g13 &
( step rr_f_rule 3 $P scripts/train_reranker_m.py --base BAAI/bge-reranker-v2-m3 --tag bge_f_rule --pairs data/train/pairs_m1_f_rule.jsonl && \
  waitfor sel_judge && \
  step rr_f_judge 3 $P scripts/train_reranker_m.py --base BAAI/bge-reranker-v2-m3 --tag bge_f_judge --pairs data/train/pairs_m1_f_judge.jsonl && \
  for s in 42 43 44; do emb r_judge $s 3 || exit 1; done ) || touch $D/.fail_g13 &
wait
[ -f $D/.fail_g13 ] && { log "SOME LANE FAILED (see $D/g13_*.log)"; }
step dev_eval 0 env FINSIGHT_EVALSET=evalset_v1_1 $P scripts/g3_dev_eval.py
log "G13 FINISHED"

# Server-specific paths: copy to scripts/local_env.sh (git-ignored) and fill in. Sourced by the run scripts.
export HF_HOME="<HF 캐시 경로>"                 # Hugging Face cache (models, datasets)
export VLLM_PY="<vLLM 가상환경>/bin/python"     # separate venv with vllm for EXAONE generation
# Only for a fresh clone that reuses an existing data/ and outputs/: then run `bash scripts/link_data.sh`.
export FINSIGHT_DATA=""                       # existing data/ folder
export FINSIGHT_OUTPUTS=""                    # existing outputs/ folder

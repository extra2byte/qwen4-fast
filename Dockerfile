# qwen4-fast: vllm/vllm-openai:qwen4 with the patch series applied to the installed vLLM package.
#   docker build -t qwen4-fast:dev .
#   IMAGE=qwen4-fast:dev bench/field_report.sh recipes/fast-4bit-head.env
# Each patch is applied with --fuzz 0: a hunk whose context has moved fails the build by name.
FROM vllm/vllm-openai:qwen4
COPY patches /opt/qwen4-fast/patches
RUN set -e; site=$(python3 -c 'import os, vllm; print(os.path.dirname(os.path.dirname(vllm.__file__)))'); \
    test "$(python3 -c 'import vllm; print(vllm.__version__)')" = "0.1.dev26393+gf247de72b" \
      || { echo "this series is cut against vLLM 0.1.dev26393+gf247de72b"; exit 1; }; \
    while read -r p; do echo "applying $p"; patch -p1 --fuzz 0 --no-backup-if-mismatch -d "$site" < "/opt/qwen4-fast/patches/$p"; done \
      < /opt/qwen4-fast/patches/series; \
    python3 -m compileall -q "$site/vllm/models/qwen4_exp" "$site/vllm/v1/worker/gpu/spec_decode" >/dev/null

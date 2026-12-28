#!/usr/bin/env bash
# 그래프 규칙을 하나씩 적용하고, 규칙마다 출력 일치 확인 → 엔진 빌드와 시간 측정을 차례로 실행한다.
# 측정이 서로 방해하지 않도록 모든 단계를 순서대로 하나씩만 돌린다.
#
# 사용법: ./scripts/run_graph_rules.sh [먼저 끝나기를 기다릴 프로세스 번호]
#   예) nohup ./scripts/run_graph_rules.sh 512871 > graph_rules.log 2>&1 &
set -u
cd "$(dirname "$0")/.."

BASE=models/ecdet_s_pcld          # 원본: ${BASE}.onnx, r0 적용본: ${BASE}_r0.onnx
COCO=${COCO:-$HOME/datasets/coco}
RULES=${RULES:-"r1 r2 r3 r4"}

# 다른 측정이 돌고 있으면 끝날 때까지 기다린다
if [ $# -ge 1 ]; then
  echo "[$(date +%H:%M:%S)] 프로세스 $1 이 끝나기를 기다림"
  while kill -0 "$1" 2>/dev/null; do sleep 30; done
fi

prev=r0
for r in $RULES; do
  echo; echo "===== $r  [$(date +%H:%M:%S)] ====="
  python3 scripts/graph_opt.py ${BASE}_${prev}.onnx ${BASE}_${r}.onnx --rules $r || { echo "중단: $r 적용 실패"; exit 1; }

  # 원본 ONNX와 비교. 불일치면 측정하지 않고 멈춘다
  python3 scripts/compare_outputs.py ${BASE}.onnx ${BASE}_${r}.onnx --coco "$COCO" --limit 20 --tol-score 0.001 | tail -n 4
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then echo "중단: $r 출력 불일치"; exit 1; fi

  DEVICE=orin ./scripts/run_profile.sh ${BASE}_${r}.onnx vit_distilled_${r} || { echo "중단: $r 측정 실패"; exit 1; }
  grep "GPU Compute Time: min" results/orin/vit_distilled_${r}/timing_summary.txt | sed 's/.*GPU Compute Time: //'
  prev=$r
done
echo; echo "[$(date +%H:%M:%S)] 모두 끝남"
#!/usr/bin/env bash
# 시험용 규칙을 r4 적용본 위에 각각 따로 적용해 본다.
# 시험마다: 규칙 적용 → 원본 ONNX와 출력 일치 확인 → 엔진 빌드와 프로파일.
# 마지막에 r4와 시험 엔진들을 연달아 두 번씩 다시 재서, 같은 조건의 시간을 한 표로 낸다.
#
# 사용법: nohup ./scripts/run_graph_trials.sh > graph_trials.log 2>&1 &
set -u
cd "$(dirname "$0")/.."

BASE=models/ecdet_s_pcld
COCO=${COCO:-$HOME/datasets/coco}
# "규칙:태그" 목록. r5:N 은 어텐션을 쿼리 N묶음으로 나누는 시험, r6 은 LayerNorm 교체 시험
TRIALS=${TRIALS:-"r5:2=r5c2 r5:4=r5c4 r5:8=r5c8 r6=r6"}
TRT=$(command -v trtexec || echo /usr/src/tensorrt/bin/trtexec)

done_tags=""
for t in $TRIALS; do
  rule=${t%%=*}; tag=${t##*=}
  echo; echo "===== $rule ($tag)  [$(date +%H:%M:%S)] ====="
  python3 scripts/graph_opt.py ${BASE}_r4.onnx ${BASE}_${tag}.onnx --rules $rule || { echo "건너뜀: $rule 적용 실패"; continue; }

  python3 scripts/compare_outputs.py ${BASE}.onnx ${BASE}_${tag}.onnx --coco "$COCO" --limit 20 --tol-score 0.001 | tail -n 3
  if [ "${PIPESTATUS[0]}" -ne 0 ]; then echo "건너뜀: $rule 출력 불일치"; continue; fi

  # 빌드가 실패해도(지원하지 않는 연산 등) 다음 시험으로 넘어간다
  DEVICE=orin ./scripts/run_profile.sh ${BASE}_${tag}.onnx vit_distilled_${tag} || { echo "건너뜀: $rule 빌드 또는 측정 실패"; continue; }
  [ -f results/orin/vit_distilled_${tag}/model.engine ] && done_tags="$done_tags $tag"
done

echo; echo "===== 같은 조건에서 다시 측정  [$(date +%H:%M:%S)] ====="
for pass in 1 2; do
  for tag in r4 $done_tags; do
    printf "%s %-8s " $pass $tag
    $TRT --loadEngine=results/orin/vit_distilled_${tag}/model.engine --warmUp=5000 --iterations=300 --duration=0 --noDataTransfers 2>/dev/null \
      | grep "GPU Compute Time: min" | sed 's/.*min = \([0-9.]*\) ms.*median = \([0-9.]*\) ms.*/min \1  median \2/'
  done
done
echo; echo "[$(date +%H:%M:%S)] 모두 끝남"
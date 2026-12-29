#!/usr/bin/env python3
"""이미지 한 장이 검출 결과가 되기까지를 단계별로 나눠 시간을 잰다 (Python 기준선).

지금까지 잰 추론 시간은 모델 계산만이다. 이 스크립트는 그 앞뒤를 포함한 전체를 잰다.

  1 디코드    이미지 파일을 읽어 RGB 픽셀로 푼다
  2 리사이즈  모델 입력 크기(640×640)로 바꾼다
  3 정규화    0~1로 나누고 평균·표준편차로 정규화, 채널 순서를 바꾼다
  4 업로드    전처리한 배열을 GPU의 입력 버퍼로 복사한다
  5 추론      TensorRT 엔진 실행
  6 다운로드  출력을 GPU에서 CPU로 가져온다
  7 후처리    점수 기준을 넘는 검출만 골라 (라벨, 점수, 박스)로 정리한다

사용법
  python3 scripts/profile_pipeline.py --engine results/orin/vit_distilled_r4/model.engine \
      --coco ~/datasets/coco --limit 300
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_map import IMAGENET_MEAN, IMAGENET_STD, TrtRunner  # 같은 폴더의 실행기를 재사용

STAGES = ["디코드", "리사이즈", "정규화", "업로드", "추론", "다운로드", "후처리"]
MEAN = np.array(IMAGENET_MEAN, dtype=np.float32)
STD = np.array(IMAGENET_STD, dtype=np.float32)


def now():
    return time.perf_counter()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--coco", required=True)
    ap.add_argument("--limit", type=int, default=300, help="잴 이미지 수")
    ap.add_argument("--warmup", type=int, default=20, help="통계에서 뺄 앞쪽 이미지 수")
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--score-thr", type=float, default=0.3, help="후처리에서 남길 점수 하한")
    ap.add_argument("--out", default="", help="단계별 시간을 저장할 JSON 경로")
    a = ap.parse_args()

    coco = os.path.expanduser(a.coco)
    with open(os.path.join(coco, "annotations", "instances_val2017.json")) as f:
        images = sorted(json.load(f)["images"], key=lambda x: x["id"])[: a.limit + a.warmup]

    runner = TrtRunner(a.engine, {"images": (1, 3, a.size, a.size), "orig_target_sizes": (1, 2)})
    buf = dict(zip(runner.names, runner.buffers))   # 이름 -> GPU 버퍼

    rows = []
    for info in images:
        path = os.path.join(coco, "val2017", info["file_name"])
        t = [now()]

        img = Image.open(path).convert("RGB")            # 1 디코드
        w, h = img.size
        t.append(now())

        small = img.resize((a.size, a.size), Image.BILINEAR)   # 2 리사이즈
        t.append(now())

        arr = np.asarray(small, dtype=np.float32) / 255.0      # 3 정규화
        arr = (arr - MEAN) / STD
        arr = np.ascontiguousarray(arr.transpose(2, 0, 1)[None])
        t.append(now())

        buf["images"].copy_(torch.from_numpy(arr))             # 4 업로드
        buf["orig_target_sizes"].copy_(torch.tensor([[w, h]], dtype=buf["orig_target_sizes"].dtype))
        torch.cuda.synchronize()
        t.append(now())

        if not runner.context.execute_v2(runner.ptrs):         # 5 추론
            raise RuntimeError("execute_v2 실패")
        torch.cuda.synchronize()
        t.append(now())

        labels = buf["labels"][0].cpu().numpy()                # 6 다운로드
        boxes = buf["boxes"][0].float().cpu().numpy()
        scores = buf["scores"][0].float().cpu().numpy()
        t.append(now())

        keep = scores >= a.score_thr                           # 7 후처리
        dets = [(int(l), float(s), [float(v) for v in b]) for l, s, b in zip(labels[keep], scores[keep], boxes[keep])]
        t.append(now())

        rows.append([(t[i + 1] - t[i]) * 1e3 for i in range(len(STAGES))])

    data = np.array(rows[a.warmup:])
    total = data.sum(axis=1)
    print("엔진: {}".format(a.engine))
    print("이미지 {}장 (앞 {}장은 통계에서 제외), 단위 ms\n".format(len(data), a.warmup))
    print("{:<8} {:>8} {:>8} {:>8} {:>7}".format("단계", "중앙값", "평균", "99%", "비중"))
    med_total = float(np.median(total))
    for i, name in enumerate(STAGES):
        col = data[:, i]
        print("{:<8} {:>9.2f} {:>9.2f} {:>9.2f} {:>7.0f}%".format(
            name, np.median(col), col.mean(), np.percentile(col, 99), np.median(col) / med_total * 100))
    print("{:<8} {:>9.2f} {:>9.2f} {:>9.2f}".format("전체", med_total, total.mean(), np.percentile(total, 99)))
    print("\n비중은 각 단계의 중앙값을 전체의 중앙값으로 나눈 값이라 합이 정확히 100%가 아닐 수 있다.")

    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump({"engine": a.engine, "stages": STAGES, "ms": data.tolist()}, f)
        print("저장: {}".format(a.out))


if __name__ == "__main__":
    main()
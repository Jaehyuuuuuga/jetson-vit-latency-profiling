#!/usr/bin/env python3
"""지정한 이미지에서 각 모델의 출력에 숫자가 아닌 값(NaN, inf)이 있는지 센다.

FP16 엔진의 일부 이미지에서 점수가 NaN으로 나오는 문제의 출처를 찾기 위한 것이다.
원본 ONNX(FP32)에서도 나오는지, 그래프 수정 전 엔진에서도 나오는지를 한 표로 본다.

사용법
  python3 scripts/check_nan.py --coco ~/datasets/coco --ids 2261 5529 22969 \
      models/ecdet_s_pcld.onnx results/orin/vit_distilled/model.engine results/orin/vit_distilled_r4/model.engine
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_outputs import load_model, preprocess  # 같은 폴더의 실행기와 전처리를 재사용


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help=".onnx 또는 .engine")
    ap.add_argument("--coco", required=True)
    ap.add_argument("--ids", type=int, nargs="+", required=True, help="확인할 image_id")
    ap.add_argument("--size", type=int, default=640)
    a = ap.parse_args()
    coco = os.path.expanduser(a.coco)

    inputs = []
    for i in a.ids:
        x, w, h = preprocess(os.path.join(coco, "val2017", "{:012d}.jpg".format(i)), a.size, "imagenet")
        inputs.append((i, x, np.array([[w, h]])))

    for path in a.models:
        model = load_model(path, a.size, "cpu")
        print("\n{}  [{}]".format(path, model.desc))
        print("{:>10} {:>10} {:>10} {:>12} {:>10}".format("image_id", "점수 NaN", "점수 inf", "박스 비정상", "최고 점수"))
        for i, x, sizes in inputs:
            out = model(x, sizes)
            s, b = out["scores"][0].astype(np.float64), out["boxes"][0].astype(np.float64)
            finite = s[np.isfinite(s)]
            print("{:>10} {:>10} {:>10} {:>12} {:>10}".format(
                i, int(np.isnan(s).sum()), int(np.isinf(s).sum()), int((~np.isfinite(b)).sum()),
                "{:.3f}".format(finite.max()) if finite.size else "-"))


if __name__ == "__main__":
    main()
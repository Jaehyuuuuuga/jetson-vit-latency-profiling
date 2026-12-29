#!/usr/bin/env python3
"""가설 확인: 소프트맥스에 들어가는 값이 88.7을 넘는 이미지에서만 엔진이 NaN을 내는가.

이미지마다 두 가지를 구해 나란히 놓는다.
  - 엔진(FP16)의 최종 점수에 NaN이 몇 개인지
  - ONNX(FP32)로 계산한, 품질 점수 쪽 소프트맥스 입력의 최댓값과 88.7을 넘는 쿼리 수
88.7은 FP32에서 exp(x)가 무한대가 되기 시작하는 값이다 (exp(88.72) = FP32 최댓값).

사용법
  python3 scripts/check_softmax_limit.py <NaN이 나오는 엔진> models/ecdet_s_pcld_r4_probe.onnx \
      --coco ~/datasets/coco --n 300 --ids 2261 5529 23230 22969 44652
"""
import argparse
import glob
import os
import sys

import numpy as np
import onnxruntime as ort

LOGITS = "/model/decoder/decoder/Add_33_output_0"  # [1, 300, 132]: 쿼리마다 변 4개 x 33칸
LIMIT = 88.72


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("engine")
    ap.add_argument("probe_onnx")
    ap.add_argument("--coco", required=True)
    ap.add_argument("--n", type=int, default=300, help="val2017 앞에서부터 볼 이미지 수")
    ap.add_argument("--ids", type=int, nargs="*", default=[], help="추가로 볼 image_id")
    ap.add_argument("--size", type=int, default=640)
    a = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from compare_outputs import load_model, preprocess
    engine = load_model(a.engine, a.size, "cpu")
    sess = ort.InferenceSession(a.probe_onnx, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    print("ONNX 실행 장치:", sess.get_providers()[0])

    coco = os.path.expanduser(a.coco)
    files = sorted(glob.glob(os.path.join(coco, "val2017", "*.jpg")))[:a.n]
    ids = [int(os.path.basename(f)[:-4]) for f in files]
    ids += [i for i in a.ids if i not in ids]

    rows = []
    for k, i in enumerate(ids):
        x, w, h = preprocess(os.path.join(coco, "val2017", "{:012d}.jpg".format(i)), a.size, "imagenet")
        size = np.array([[w, h]], dtype=np.int64)
        nan = int(np.isnan(np.asarray(engine(x, size)["scores"], dtype=np.float64)).sum())
        logits = sess.run([LOGITS], {"images": np.asarray(x, dtype=np.float32), "orig_target_sizes": size})[0]
        per_query = logits[0].max(axis=1)
        rows.append((i, nan, float(per_query.max()), int((per_query > LIMIT).sum())))
        if (k + 1) % 50 == 0:
            print("  {}/{}".format(k + 1, len(ids)), flush=True)

    print("\nNaN이 있거나 최댓값이 80을 넘는 이미지")
    print("{:>9} {:>9} {:>12} {:>16}".format("image_id", "엔진 NaN", "입력 최댓값", "88.7 넘는 쿼리"))
    for i, nan, mx, cnt in sorted(rows, key=lambda r: -r[2]):
        if nan or mx > 80:
            print("{:>9} {:>9} {:>12.2f} {:>16}".format(i, nan, mx, cnt))

    over = [r for r in rows if r[3] > 0]
    bad = [r for r in rows if r[1] > 0]
    both = [r for r in rows if r[1] > 0 and r[3] > 0]
    print("\n전체 {}장".format(len(rows)))
    print("  88.7을 넘는 이미지 {}장, 엔진에서 NaN이 나온 이미지 {}장, 둘 다인 이미지 {}장".format(len(over), len(bad), len(both)))
    print("  NaN 개수가 (넘는 쿼리 수 x 80)과 같은 이미지 {}장 / NaN 이미지 {}장".format(
        sum(1 for r in bad if r[1] == r[3] * 80), len(bad)))
    ok = [r[2] for r in rows if r[1] == 0]
    if ok:
        print("  NaN이 없는 이미지의 입력 최댓값 중 가장 큰 값: {:.2f}".format(max(ok)))
    if bad:
        print("  NaN이 있는 이미지의 입력 최댓값 중 가장 작은 값: {:.2f}".format(min(r[2] for r in bad)))


if __name__ == "__main__":
    main()
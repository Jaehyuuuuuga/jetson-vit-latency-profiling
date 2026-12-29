#!/usr/bin/env python3
"""FP16 엔진 안에서 NaN이 처음 생기는 곳을 찾는다.

엔진은 중간 값을 보여 주지 않으므로, 의심되는 중간 텐서 몇 개를 모델의 출력으로 추가한
ONNX를 만들고(make), 그것으로 FP16 엔진을 빌드한 뒤, 문제 이미지를 넣어 각 텐서에
NaN이나 무한대가 있는지 본다(run). 계산 순서대로 나열하므로 처음 깨지는 곳이 원인에 가깝다.

사용법
  python3 scripts/probe_nan.py make models/ecdet_s_pcld_r4.onnx models/ecdet_s_pcld_r4_probe.onnx
  trtexec --onnx=models/ecdet_s_pcld_r4_probe.onnx --fp16 --saveEngine=results/orin/probe.engine
  python3 scripts/probe_nan.py run results/orin/probe.engine --coco ~/datasets/coco --ids 2261 5529 139
"""
import argparse
import os
import sys

import numpy as np

D = "/model/decoder/decoder/"
# 계산이 진행되는 순서대로. (텐서 이름, 설명)
PROBES = [
    (D + "Clip_1_output_0", "쿼리의 초기 박스 좌표 (0~1)"),
    (D + "Div_output_0", "x / (1-x)"),
    (D + "Log_output_0", "log(x / (1-x))"),
    (D + "Add_3_output_0", "위 값 + 박스 보정"),
    (D + "Sigmoid_1_output_0", "보정된 기준 좌표 (0~1)"),
    (D + "layers.0/norm2/Add_1_output_0", "디코더 1층 출력"),
    (D + "layers.3/norm2/Add_1_output_0", "디코더 4층 출력"),
    (D + "Add_33_output_0", "박스 변 위치의 분포 (소프트맥스 전)"),
    (D + "integral_3/Reshape_2_output_0", "분포에서 구한 변 위치 (박스 쪽)"),
    (D + "lqe_layers.3/Softmax_output_0", "분포의 소프트맥스 (품질 점수 쪽)"),
    (D + "lqe_layers.3/reg_conf/layers.1/Add_output_0", "품질 점수 (쿼리당 1개)"),
    (D + "dec_score_head.3/Add_output_0", "클래스 점수 (품질 더하기 전)"),
    (D + "lqe_layers.3/Add_output_0", "클래스 점수 + 품질 점수"),
]


def make(src, dst):
    import onnx
    model = onnx.shape_inference.infer_shapes(onnx.load(src))
    info = {v.name: v for v in model.graph.value_info}
    have = {o.name for o in model.graph.output}
    for name, _ in PROBES:
        if name not in info:
            raise SystemExit("텐서를 찾지 못함: {}".format(name))
        if name not in have:
            model.graph.output.append(info[name])
    onnx.save(model, dst)
    print("출력 {}개를 추가해 저장: {}".format(len(PROBES), dst))


def run(engine, coco, ids, size):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from compare_outputs import load_model, preprocess  # 같은 폴더의 실행기와 전처리를 재사용
    model = load_model(engine, size, "cpu")
    coco = os.path.expanduser(coco)
    for i in ids:
        x, w, h = preprocess(os.path.join(coco, "val2017", "{:012d}.jpg".format(i)), size, "imagenet")
        out = model(x, np.array([[w, h]]))
        print("\n================ image_id {} ================".format(i))
        print("{:<34} {:>6} {:>6} {:>12}  {}".format("텐서", "NaN", "inf", "유한값 최대", "깨진 쿼리 번호"))
        for name, what in PROBES + [("scores", "최종 점수 (상위 300개)")]:
            if name not in out:
                print("{:<34} 엔진 출력에 없음".format(what))
                continue
            v = np.asarray(out[name]).astype(np.float64)
            bad = ~np.isfinite(v)
            fin = np.abs(v[~bad])
            queries = ""
            if bad.any() and v.ndim >= 2 and v.shape[1] == 300:
                idx = np.where(bad.reshape(v.shape[0], 300, -1).any(axis=2)[0])[0]
                queries = str(idx[:8].tolist()) + ("..." if len(idx) > 8 else "")
            print("{:<34} {:>6} {:>6} {:>12}  {}".format(
                what, int(np.isnan(v).sum()), int(np.isinf(v).sum()),
                "{:.4g}".format(fin.max()) if fin.size else "-", queries))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make"); m.add_argument("src"); m.add_argument("dst")
    r = sub.add_parser("run"); r.add_argument("engine"); r.add_argument("--coco", required=True)
    r.add_argument("--ids", type=int, nargs="+", required=True); r.add_argument("--size", type=int, default=640)
    a = ap.parse_args()
    if a.cmd == "make":
        make(a.src, a.dst)
    else:
        run(a.engine, a.coco, a.ids, a.size)


if __name__ == "__main__":
    main()
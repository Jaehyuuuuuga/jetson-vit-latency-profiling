#!/usr/bin/env python3
"""FP32 모델에 이미지를 넣고 모든 중간 값의 크기를 훑어, FP16으로 바꾸면 문제가 될 곳을 찾는다.

FP16은 약 ±65,504까지만 담고, 약 6e-8보다 작은 값은 0이 된다. 그래서
  - 값이 65,504를 넘는 텐서 (무한대가 됨)
  - 0이 되어 버릴 만큼 작은 값으로 나누는 Div, 그런 값을 받는 Log
  - 결과가 65,504를 넘을 만큼 큰 값을 받는 Exp
가 후보다. 문제 이미지와 정상 이미지를 같이 넣어 문제 이미지에서만 두드러지는 곳을 본다.

사용법
  python3 scripts/scan_fp16_range.py models/ecdet_s_pcld_r4.onnx --coco ~/datasets/coco --ids 2261 5529 139
"""
import argparse
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort

FP16_MAX = 65504.0
FP16_TINY = 6e-8      # 이보다 작은 양수는 FP16에서 0이 된다
EXP_LIMIT = 11.09     # exp(11.09)가 약 65,504


def load_inputs(a):
    if a.random:
        rng = np.random.default_rng(0)
        return [(-1, rng.normal(0, 1, (1, 3, a.size, a.size)).astype(np.float32), np.array([[640, 480]]))]
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from compare_outputs import preprocess  # 같은 폴더의 전처리를 재사용
    coco = os.path.expanduser(a.coco)
    out = []
    for i in a.ids:
        x, w, h = preprocess(os.path.join(coco, "val2017", "{:012d}.jpg".format(i)), a.size, "imagenet")
        out.append((i, x, np.array([[w, h]])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx")
    ap.add_argument("--coco", default="")
    ap.add_argument("--ids", type=int, nargs="+", default=[])
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--random", action="store_true", help="이미지 대신 무작위 입력 (스크립트 동작 확인용)")
    a = ap.parse_args()

    model = onnx.shape_inference.infer_shapes(onnx.load(a.onnx))
    g = model.graph
    produced_by = {o: n for n in g.node for o in n.output}
    # 실수형 중간 텐서를 모두 출력으로 꺼낸다
    names = [v.name for v in g.value_info
             if v.type.tensor_type.elem_type == onnx.TensorProto.FLOAT and v.name in produced_by]
    existing = {o.name for o in g.output}
    for n in names:
        if n not in existing:
            g.output.append(onnx.helper.make_tensor_value_info(n, onnx.TensorProto.FLOAT, None))
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL   # 노드를 합치지 않게 해서 모든 중간 값을 본다
    sess = ort.InferenceSession(model.SerializeToString(), so, providers=["CPUExecutionProvider"])
    out_names = [o.name for o in sess.get_outputs()]
    in_types = {i.name: i.type for i in sess.get_inputs()}
    print("노드 {}개, 확인할 중간 텐서 {}개".format(len(g.node), len(names)))

    short = lambda s: s if len(s) <= 62 else "..." + s[-59:]
    for image_id, x, sizes in load_inputs(a):
        feeds = {"images": x, "orig_target_sizes": sizes.astype(np.int64 if "int64" in in_types["orig_target_sizes"] else np.int32)}
        vals = dict(zip(out_names, sess.run(out_names, feeds)))
        print("\n================ image_id {} ================".format(image_id))

        stats = []
        for n in names:
            v = vals[n]
            if v.size:
                stats.append((float(np.abs(v).max()), n))
        stats.sort(reverse=True)
        over = [s for s in stats if s[0] > FP16_MAX]
        print("값의 크기가 큰 텐서 상위 {}개 (65,504 초과: {}개)".format(a.top, len(over)))
        for mx, n in stats[: max(a.top, len(over))]:
            node = produced_by[n]
            print("  {:>12.1f} {} {:<10} {}".format(mx, "초과" if mx > FP16_MAX else "    ", node.op_type, short(node.name)))

        rows = []
        for node in g.node:
            if node.op_type == "Div" and node.input[1] in vals:
                d = np.abs(vals[node.input[1]])
                if d.size and d.min() < FP16_TINY:
                    rows.append((float(d.min()), "Div의 분모", node.name))
            elif node.op_type == "Log" and node.input[0] in vals:
                d = vals[node.input[0]]
                if d.size and d.min() < FP16_TINY:
                    rows.append((float(d.min()), "Log의 입력", node.name))
            elif node.op_type == "Exp" and node.input[0] in vals:
                d = vals[node.input[0]]
                if d.size and d.max() > EXP_LIMIT:
                    rows.append((float(d.max()), "Exp의 입력", node.name))
        print("0에 가까운 분모, Log 입력, 큰 Exp 입력: {}개".format(len(rows)))
        for v, what, name in sorted(rows, key=lambda r: r[2])[:40]:
            print("  {:>12.3e} {:<10} {}".format(v, what, short(name)))


if __name__ == "__main__":
    main()
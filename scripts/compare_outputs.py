#!/usr/bin/env python3
"""두 모델에 같은 이미지를 넣고 출력이 같은지 확인한다.

그래프를 고치거나 엔진을 다시 만든 뒤, mAP 전체 평가(약 5,000장) 전에 먼저 돌리는 빠른 검사다.
각 모델은 .onnx(ONNX Runtime으로 실행) 또는 .engine(TensorRT로 실행)이면 된다.

  기준(REF)   : 믿을 수 있는 쪽. 보통 원본 ONNX
  대상(TEST)  : 확인하려는 쪽. 수정한 ONNX 또는 빌드한 엔진

사용법:
  # 원본 ONNX와 FP16 엔진 비교
  python3 scripts/compare_outputs.py models/ecdet_s_pcld.onnx \
      results/orin/vit_distilled/model.engine --coco ~/datasets/coco --limit 20

  # 원본 ONNX와 수정한 ONNX 비교 (둘 다 FP32라 차이가 거의 0이어야 한다)
  python3 scripts/compare_outputs.py models/ecdet_s_pcld.onnx models/ecdet_s_pcld_fixed.onnx \
      --coco ~/datasets/coco --limit 20 --tol-score 0.001

비교는 두 가지로 한다.
  1) 순서 그대로: 출력 300개를 자리별로 뺀다. 점수가 비슷한 검출끼리 순서가 바뀌면 크게 나오므로 참고용이다.
  2) 짝 맞춤: 기준 쪽에서 점수가 --score-thr 이상인 검출마다, 대상 쪽에서 같은 클래스이고
     겹치는(IoU 0.5 이상) 박스 중 점수와 위치가 가장 가까운 것을 일대일로 찾아
     IoU와 점수 차이를 본다. 판정은 이 값으로 한다.
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

IMAGENET_MEAN = np.array((0.485, 0.456, 0.406), dtype=np.float32)
IMAGENET_STD = np.array((0.229, 0.224, 0.225), dtype=np.float32)
ORT_DTYPES = {"tensor(float)": np.float32, "tensor(int64)": np.int64, "tensor(int32)": np.int32}


class OrtModel:
    def __init__(self, path, provider):
        import onnxruntime as ort
        providers = {"cpu": ["CPUExecutionProvider"],
                     "cuda": ["CUDAExecutionProvider", "CPUExecutionProvider"]}[provider]
        self.sess = ort.InferenceSession(path, providers=providers)
        self.in_dtypes = {i.name: ORT_DTYPES[i.type] for i in self.sess.get_inputs()}
        self.out_names = [o.name for o in self.sess.get_outputs()]
        self.desc = f"ONNX Runtime ({self.sess.get_providers()[0]})"

    def __call__(self, images, sizes):
        feeds = {"images": images.astype(self.in_dtypes["images"]),
                 "orig_target_sizes": sizes.astype(self.in_dtypes["orig_target_sizes"])}
        return dict(zip(self.out_names, self.sess.run(self.out_names, feeds)))


class TrtModel:
    def __init__(self, path, size):
        import torch
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from eval_map import TrtRunner  # 같은 폴더의 eval_map.py에 있는 실행기를 재사용
        self.torch = torch
        self.runner = TrtRunner(path, {"images": (1, 3, size, size), "orig_target_sizes": (1, 2)})
        self.desc = "TensorRT"

    def __call__(self, images, sizes):
        t = self.torch
        out = self.runner({"images": t.from_numpy(images).cuda(),
                           "orig_target_sizes": t.from_numpy(sizes.astype(np.int32)).cuda()})
        return {k: v.float().cpu().numpy() if v.is_floating_point() else v.cpu().numpy()
                for k, v in out.items()}


def load_model(path, size, provider):
    if path.endswith(".onnx"):
        return OrtModel(path, provider)
    return TrtModel(path, size)


def preprocess(path, size, normalize):
    """eval_map.py와 같은 전처리."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    arr = np.asarray(img.resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0
    if normalize == "imagenet":
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return arr.transpose(2, 0, 1)[None].astype(np.float32), w, h


def iou_one_to_many(box, boxes):
    x1 = np.maximum(box[0], boxes[:, 0]); y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2]); y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda b: (b[..., 2] - b[..., 0]) * (b[..., 3] - b[..., 1])
    return inter / (area(box) + area(boxes) - inter + 1e-9)


def compare(ref, test, score_thr):
    rl, rb, rs = ref["labels"][0], ref["boxes"][0], ref["scores"][0]
    tl, tb, ts = test["labels"][0], test["boxes"][0], test["scores"][0]
    raw = {"score": float(np.abs(rs - ts).max()), "box": float(np.abs(rb - tb).max()),
           "label": int((rl != tl).sum())}

    # DETR 계열은 한 물체에 점수가 낮은 중복 박스를 여러 개 낸다. 겹침만 보고 짝을 고르면
    # 같은 자리의 저점수 중복 박스가 잡혀 점수 차이가 크게 나온다. 그래서 겹침과 점수를 함께 보고
    # (비용 = 점수 차이 + (1 - IoU)), 한 번 쓴 대상 박스는 다시 쓰지 않는다.
    n, missing, min_iou, max_ds = 0, 0, 1.0, 0.0
    used = np.zeros(len(ts), dtype=bool)
    for i in np.argsort(-rs):
        if rs[i] < score_thr:
            break
        n += 1
        cand = np.where((tl == rl[i]) & ~used)[0]
        if len(cand):
            ious = iou_one_to_many(rb[i], tb[cand])
            keep = ious >= 0.5  # 겹치지 않는 박스는 후보에서 뺀다
            cand, ious = cand[keep], ious[keep]
        if len(cand) == 0:
            missing += 1
            continue
        dscore = np.abs(ts[cand] - rs[i])
        j = int((dscore + (1.0 - ious)).argmin())
        used[cand[j]] = True
        min_iou = min(min_iou, float(ious[j]))
        max_ds = max(max_ds, float(dscore[j]))
    return raw, {"n": n, "missing": missing, "min_iou": min_iou, "max_dscore": max_ds}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref", help="기준 모델 (.onnx 또는 .engine)")
    ap.add_argument("test", help="대상 모델 (.onnx 또는 .engine)")
    ap.add_argument("--coco", required=True, help="val2017/ 과 annotations/ 가 있는 폴더")
    ap.add_argument("--limit", type=int, default=20, help="비교할 이미지 수")
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--normalize", choices=["none", "imagenet"], default="imagenet")
    ap.add_argument("--ort-provider", choices=["cpu", "cuda"], default="cpu",
                    help="ONNX 실행 장치. cpu가 느리지만 기준값으로 가장 믿을 만하다")
    ap.add_argument("--score-thr", type=float, default=0.3, help="짝 맞춤에 쓰는 기준 쪽 점수 하한")
    ap.add_argument("--tol-score", type=float, default=0.05, help="허용 점수 차이")
    ap.add_argument("--tol-iou", type=float, default=0.90, help="허용 최소 IoU")
    a = ap.parse_args()

    coco = os.path.expanduser(a.coco)
    with open(os.path.join(coco, "annotations", "instances_val2017.json")) as f:
        images = sorted(json.load(f)["images"], key=lambda x: x["id"])[: a.limit]

    ref = load_model(a.ref, a.size, a.ort_provider)
    test = load_model(a.test, a.size, a.ort_provider)
    print(f"기준: {a.ref}  [{ref.desc}]")
    print(f"대상: {a.test}  [{test.desc}]")
    print(f"이미지 {len(images)}장, 해상도 {a.size}, 짝 맞춤 점수 하한 {a.score_thr}\n")
    print(f"{'image_id':>10} | {'검출':>4} {'사라짐':>5} {'최소IoU':>7} {'점수차':>7} | "
          f"{'자리별 점수차':>10} {'박스차(px)':>10} {'라벨 다름':>8}")

    tot = {"n": 0, "missing": 0, "min_iou": 1.0, "max_dscore": 0.0}
    raw_tot = {"score": 0.0, "box": 0.0, "label": 0}
    for info in images:
        x, w, h = preprocess(os.path.join(coco, "val2017", info["file_name"]), a.size, a.normalize)
        sizes = np.array([[w, h]])
        raw, m = compare(ref(x, sizes), test(x, sizes), a.score_thr)
        print(f"{info['id']:>10} | {m['n']:>4} {m['missing']:>6} {m['min_iou']:>8.4f} {m['max_dscore']:>8.4f} | "
              f"{raw['score']:>12.4f} {raw['box']:>12.2f} {raw['label']:>10}")
        tot["n"] += m["n"]; tot["missing"] += m["missing"]
        tot["min_iou"] = min(tot["min_iou"], m["min_iou"]); tot["max_dscore"] = max(tot["max_dscore"], m["max_dscore"])
        raw_tot["score"] = max(raw_tot["score"], raw["score"]); raw_tot["box"] = max(raw_tot["box"], raw["box"])
        raw_tot["label"] += raw["label"]

    print(f"\n짝 맞춤: 기준 검출 {tot['n']}개 중 사라진 것 {tot['missing']}개, "
          f"최소 IoU {tot['min_iou']:.4f}, 최대 점수 차이 {tot['max_dscore']:.4f}")
    print(f"자리별(참고): 최대 점수 차이 {raw_tot['score']:.4f}, 최대 박스 차이 {raw_tot['box']:.2f} px, "
          f"라벨이 다른 자리 {raw_tot['label']}개")
    ok = tot["n"] > 0 and tot["missing"] == 0 and tot["min_iou"] >= a.tol_iou and tot["max_dscore"] <= a.tol_score
    if tot["n"] == 0:
        print("판정: 기준 쪽 검출이 없다. 전처리나 --score-thr를 확인한다.")
    else:
        print(f"판정: {'일치' if ok else '불일치'} (기준: 사라진 검출 0개, IoU >= {a.tol_iou}, 점수 차이 <= {a.tol_score})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
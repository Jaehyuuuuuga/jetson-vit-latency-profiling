#!/usr/bin/env python3
"""TensorRT 엔진으로 COCO val2017을 추론하고 mAP를 계산한다.

Jetson에서 실행한다. pycuda 없이 PyTorch CUDA 텐서를 입출력 버퍼로 쓴다.
모델은 입력 2개(images, orig_target_sizes), 출력 3개(labels, boxes, scores)이고
후처리가 그래프 안에 들어 있어 boxes는 원본 이미지 좌표(xyxy)로 나온다고 가정한다.

사용법:
  python3 scripts/eval_map.py \
      --engine results/orin/vit_distilled/model.engine \
      --coco ~/datasets/coco \
      --out results/orin/vit_distilled/detections.json

  # 먼저 50장으로 동작 확인
  python3 scripts/eval_map.py --engine ... --coco ... --out /tmp/det.json --limit 50
"""
import argparse
import json
import os
import time

import numpy as np
import tensorrt as trt
import torch
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# trt.nptype()은 TensorRT 8.5에서 np.bool을 참조해 NumPy 1.24 이상에서 오류가 난다.
# 그래서 TensorRT 자료형을 torch 자료형으로 직접 대응시킨다.
TRT_TO_TORCH = {
    trt.DataType.FLOAT: torch.float32,
    trt.DataType.HALF: torch.float16,
    trt.DataType.INT32: torch.int32,
    trt.DataType.INT8: torch.int8,
    trt.DataType.BOOL: torch.bool,
}

class TrtRunner:
    """TensorRT 8.x 바인딩 API로 엔진을 실행한다. 버퍼는 CUDA 위의 torch 텐서다."""

    def __init__(self, engine_path, input_shapes):
        logger = trt.Logger(trt.Logger.WARNING)
        trt.init_libnvinfer_plugins(logger, "")
        with open(engine_path, "rb") as f:
            self.engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"엔진을 불러오지 못했다: {engine_path}")
        self.context = self.engine.create_execution_context()

        n = self.engine.num_bindings
        self.names = [self.engine.get_binding_name(i) for i in range(n)]
        self.is_input = [self.engine.binding_is_input(i) for i in range(n)]

        # 동적 차원이 있는 입력은 실제 크기를 지정한다
        for i in range(n):
            if self.is_input[i]:
                self.context.set_binding_shape(i, input_shapes[self.names[i]])

        self.buffers = []
        for i in range(n):
            shape = tuple(self.context.get_binding_shape(i))
            t_dtype = TRT_TO_TORCH[self.engine.get_binding_dtype(i)]
            self.buffers.append(torch.empty(shape, dtype=t_dtype, device="cuda"))
        self.ptrs = [int(b.data_ptr()) for b in self.buffers]

    def describe(self):
        for name, is_in, buf in zip(self.names, self.is_input, self.buffers):
            kind = "입력" if is_in else "출력"
            print(f"  {kind} {name}: {tuple(buf.shape)} {buf.dtype}")

    def __call__(self, feeds):
        for i, name in enumerate(self.names):
            if self.is_input[i]:
                self.buffers[i].copy_(feeds[name].to(self.buffers[i].dtype))
        if not self.context.execute_v2(self.ptrs):
            raise RuntimeError("execute_v2 실패")
        return {
            name: self.buffers[i].clone()
            for i, name in enumerate(self.names)
            if not self.is_input[i]
        }


def preprocess(path, size, normalize):
    """학습 때의 검증 전처리와 같아야 한다: 비율 무시 리사이즈, 0~1 스케일."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    arr = np.asarray(img.resize((size, size), Image.BILINEAR), dtype=np.float32) / 255.0
    if normalize == "imagenet":
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(arr.transpose(2, 0, 1).astype(np.float32))[None]
    return tensor.cuda(), w, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--coco", required=True, help="val2017/ 과 annotations/ 가 있는 폴더")
    ap.add_argument("--out", required=True, help="검출 결과 JSON 경로")
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--normalize", choices=["none", "imagenet"], default="imagenet",
                    help="학습 설정과 같게 맞춘다. 틀리면 mAP가 크게 떨어진다")
    ap.add_argument("--size-order", choices=["wh", "hw"], default="wh",
                    help="orig_target_sizes에 넣는 순서")
    ap.add_argument("--label-map", choices=["index", "category"], default="index",
                    help="index: 모델 출력이 0~79 인덱스. category: 이미 COCO category id")
    ap.add_argument("--limit", type=int, default=0, help="앞에서 N장만 (동작 확인용)")
    a = ap.parse_args()

    coco_root = os.path.expanduser(a.coco)
    ann_path = os.path.join(coco_root, "annotations", "instances_val2017.json")
    img_dir = os.path.join(coco_root, "val2017")
    with open(ann_path) as f:
        ann = json.load(f)
    images = sorted(ann["images"], key=lambda x: x["id"])
    if a.limit:
        images = images[: a.limit]
    cat_ids = sorted(c["id"] for c in ann["categories"])  # 인덱스 0~79 -> COCO category id

    runner = TrtRunner(a.engine, {
        "images": (1, 3, a.size, a.size),
        "orig_target_sizes": (1, 2),
    })
    print("엔진 바인딩:")
    runner.describe()

    results, infer_ms = [], []
    t_start = time.time()
    for k, info in enumerate(images):
        x, w, h = preprocess(os.path.join(img_dir, info["file_name"]), a.size, a.normalize)
        wh = [w, h] if a.size_order == "wh" else [h, w]
        sizes = torch.tensor([wh], device="cuda")

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = runner({"images": x, "orig_target_sizes": sizes})
        torch.cuda.synchronize()
        infer_ms.append((time.perf_counter() - t0) * 1e3)

        labels = out["labels"][0].cpu().numpy()
        boxes = out["boxes"][0].float().cpu().numpy()
        scores = out["scores"][0].float().cpu().numpy()
        for lab, (x1, y1, x2, y2), sc in zip(labels, boxes, scores):
            lab = int(lab)
            if a.label_map == "index":
                if not 0 <= lab < len(cat_ids):
                    continue
                cat = cat_ids[lab]
            else:
                cat = lab
            results.append({
                "image_id": info["id"],
                "category_id": cat,
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "score": float(sc),
            })
        if (k + 1) % 500 == 0:
            print(f"  {k + 1}/{len(images)}장, 경과 {time.time() - t_start:.0f}초")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(results, f)
    print(f"검출 {len(results)}개 저장: {a.out}")
    # 참고용. 버퍼 복사가 포함된 값이라 trtexec의 GPU Compute Time과 다르다
    print(f"추론 호출 시간 중앙값: {np.median(infer_ms):.2f} ms (참고용)")

    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError:
        print("pycocotools가 없어 mAP 계산은 건너뛴다. JSON을 다른 PC로 옮겨 계산하거나 "
              "pip3 install pycocotools 후 다시 실행한다.")
        return
    if not results:
        print("검출 결과가 없다. 입력 전처리와 라벨 매핑을 확인한다.")
        return
    gt = COCO(ann_path)
    ev = COCOeval(gt, gt.loadRes(a.out), "bbox")
    ev.params.imgIds = [i["id"] for i in images]
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    print(f"mAP(0.50:0.95) = {ev.stats[0] * 100:.2f}, AP50 = {ev.stats[1] * 100:.2f}")


if __name__ == "__main__":
    main()
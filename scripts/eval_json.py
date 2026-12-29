#!/usr/bin/env python3
"""이미 저장된 검출 결과(JSON)로 COCO mAP를 계산한다. C++ 파이프라인의 결과를 평가할 때 쓴다.

점수나 박스가 숫자가 아닌(nan, inf) 검출은 빼고 평가하며, 몇 개가 어느 이미지에서 나왔는지 알려 준다.

사용법: python3 scripts/eval_json.py --coco ~/datasets/coco --dt results/orin/pipeline_cpp_detections.json
"""
import argparse
import json
import math
import os
import re

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ap = argparse.ArgumentParser()
ap.add_argument("--coco", required=True)
ap.add_argument("--dt", required=True, help="검출 결과 JSON")
a = ap.parse_args()

with open(a.dt) as f:
    text = f.read()
# C의 printf는 nan, inf 라고 쓰는데 JSON 표준에는 없는 표기다. 파이썬이 읽을 수 있는 표기로 바꾼다
text = re.sub(r"(?<=[:,\[])-?nan", "NaN", text)
text = re.sub(r"(?<=[:,\[])(-?)inf", r"\1Infinity", text)
dets = json.loads(text)

ok = lambda d: math.isfinite(d["score"]) and all(math.isfinite(v) for v in d["bbox"])
bad = [d for d in dets if not ok(d)]
good = [d for d in dets if ok(d)]
all_ids = sorted({d["image_id"] for d in dets})
print("검출 {}개, 이미지 {}장".format(len(dets), len(all_ids)))
if bad:
    bad_ids = sorted({d["image_id"] for d in bad})
    print("숫자가 아닌 값이 있는 검출 {}개 (이미지 {}장)를 빼고 평가한다".format(len(bad), len(bad_ids)))
    print("해당 image_id: {}".format(bad_ids))

gt = COCO(os.path.join(os.path.expanduser(a.coco), "annotations", "instances_val2017.json"))
ev = COCOeval(gt, gt.loadRes(good), "bbox")
ev.params.imgIds = all_ids      # 검출이 전부 빠진 이미지도 평가 대상에 남긴다 (놓친 것으로 계산됨)
ev.evaluate(); ev.accumulate(); ev.summarize()
print("mAP(0.50:0.95) = {:.2f}, AP50 = {:.2f}".format(ev.stats[0] * 100, ev.stats[1] * 100))
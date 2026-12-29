#!/usr/bin/env python3
"""ONNX 그래프에 최적화 규칙을 차례로 적용한다. 규칙마다 따로 저장해 하나씩 측정할 수 있게 한다.

대상은 ECDet-S 계열 ViT 백본(블록 12개, 헤드 3개, 헤드당 64차원, RoPE 위치 인코딩)이다.
모든 규칙은 계산 결과가 수학적으로 같도록 만들었다. 부동소수점 반올림 차이만 생긴다.

규칙 (r1부터는 앞 규칙이 적용된 파일에 이어서 적용한다)
  r0 [제거] 배치 크기를 1로 고정하고 크기 계산 노드(Shape, Gather 등)를 상수로 접는다.
  r1 [제거] RoPE에서 특수 토큰을 잘라 냈다가 다시 붙이는 Slice/Concat을 없앤다.
            특수 토큰 자리에 cos=1, sin=0을 채운 상수를 써서 모든 토큰에 같은 식을 적용한다.
  r2 [결합] 어텐션 직전에 Q, K에 곱하는 스케일 상수를 RoPE의 cos, sin 상수에 미리 곱해 둔다.
  r3 [교체] 벡터 절반을 맞바꾸고 부호를 뒤집는 연산(Slice, Neg, Concat)을 Linear 하나로 바꾼다.
            Q, K는 qkv Linear의 출력이므로, 맞바꾼 결과도 가중치의 열을 재배열한 Linear로 구할 수 있다.
            이렇게 하면 RoPE를 Q, K로 나누기 전에 한 번에 적용할 수 있다.
  r4 [결합] K에 연달아 걸리는 Transpose 두 개를 하나로 합친다. (r3 뒤에만 적용 가능)

시험용 규칙 (효과가 있을지 재 보기 위한 것. r4 뒤에 각각 따로 적용한다)
  r5:N [분해] 어텐션을 쿼리 토큰 N묶음으로 나눠 계산한 뒤 이어 붙인다. Softmax는 줄(쿼리)마다
              따로 계산되므로 결과는 같다. 한 번에 다루는 행렬이 1/N로 작아진다.
  r6   [교체] 기본 연산 9개로 풀려 있는 LayerNorm을 InstanceNormalization 하나로 바꾼다.
              토큰을 채널로 보면 두 연산의 계산이 같다.

수치 안정성 규칙 (속도가 아니라 NaN을 막기 위한 것. r4 뒤에 적용한다)
  r7   [분해] 디코더 품질 점수(LQE) 쪽 Softmax 앞에서 입력의 최댓값을 뺀다.
              Softmax는 입력 전체에서 같은 값을 빼도 결과가 같다. 입력이 88.7을 넘으면
              exp가 무한대가 되어 NaN이 나오던 것을 막는다.

사용법
  python3 scripts/graph_opt.py models/ecdet_s_pcld.onnx    models/ecdet_s_pcld_r0.onnx --rules r0
  python3 scripts/graph_opt.py models/ecdet_s_pcld_r0.onnx models/ecdet_s_pcld_r1.onnx --rules r1
  python3 scripts/graph_opt.py models/ecdet_s_pcld_r1.onnx models/ecdet_s_pcld_r2.onnx --rules r2
  ...
  python3 scripts/graph_opt.py models/ecdet_s_pcld_r4.onnx models/ecdet_s_pcld_r5c4.onnx --rules r5:4
"""
import argparse
import collections

import numpy as np
import onnx

PREFIX = "/model/backbone/backbone/blocks.{}/attn/"


def op_counts(model):
    return collections.Counter(n.op_type for n in model.graph.node)


def describe(tag, model):
    c = op_counts(model)
    ins = ", ".join(
        "{}{}".format(i.name, [d.dim_value if d.HasField("dim_value") else d.dim_param
                               for d in i.type.tensor_type.shape.dim])
        for i in model.graph.input)
    print("[{}] 노드 {}개, 입력 {}".format(tag, sum(c.values()), ins))
    return c


# ---------------------------------------------------------------- r0
def rule_r0(model, size, arg=None):
    import onnxsim
    shapes = {}
    for i in model.graph.input:
        shapes[i.name] = [d.dim_value if d.HasField("dim_value") else 1 for d in i.type.tensor_type.shape.dim]
    if "images" in shapes:
        shapes["images"] = [1, 3, size, size]
    out, ok = onnxsim.simplify(model, overwrite_input_shapes=shapes)
    if not ok:
        raise RuntimeError("onnxsim 자체 검증 실패: 정리한 그래프의 출력이 원본과 다르다")
    return out


# ---------------------------------------------------------------- 공통 도구
def _gs_rule(fn):
    """onnx 모델을 graphsurgeon 그래프로 바꿔 fn을 적용하고 다시 onnx 모델로 돌려준다."""
    def wrapped(model, size, arg=None):
        import onnx_graphsurgeon as gs
        graph = gs.import_onnx(model)
        _CONST_CACHE.clear()
        nodes = {n.name: n for n in graph.nodes}
        blocks = 0
        while PREFIX.format(blocks) + "MatMul" in nodes:
            fn(gs, graph, nodes, PREFIX.format(blocks), arg)
            blocks += 1
        if blocks == 0:
            raise RuntimeError("백본 어텐션 블록을 찾지 못했다. 노드 이름이 예상과 다르다")
        print("  블록 {}개에 적용".format(blocks))
        # 연결을 바꾼 텐서의 크기 정보가 낡았으므로 지우고 다시 추론한다
        keep = set(t.name for t in graph.inputs + graph.outputs)
        for t in graph.tensors().values():
            if isinstance(t, gs.Variable) and t.name not in keep:
                t.shape = None
        graph.cleanup().toposort()
        return onnx.shape_inference.infer_shapes(gs.export_onnx(graph))
    return wrapped


_CONST_CACHE = {}


def _const(gs, name, values):
    """값이 같은 상수는 블록끼리 하나를 같이 쓴다. cos, sin 표가 블록마다 복사되면 파일이 불필요하게 커진다."""
    values = np.ascontiguousarray(values)
    key = (values.dtype.str, values.shape, hash(values.tobytes()))
    if key not in _CONST_CACHE:
        _CONST_CACHE[key] = gs.Constant(name, values)
    return _CONST_CACHE[key]


def _const_input(node):
    """노드의 입력 중 상수인 것의 (위치, 값)."""
    for k, t in enumerate(node.inputs):
        if type(t).__name__ == "Constant":
            return k, t.values
    raise RuntimeError("{}: 상수 입력이 없다 (앞 규칙이 적용됐는지 확인)".format(node.name))


def _var_input(node):
    for k, t in enumerate(node.inputs):
        if type(t).__name__ != "Constant":
            return k
    raise RuntimeError("{}: 변수 입력이 없다".format(node.name))


def _need(nodes, name):
    if name not in nodes:
        raise RuntimeError("노드 {} 가 없다. 규칙 순서(r0 → r1 → r2 → r3 → r4)를 확인한다".format(name))
    return nodes[name]


# ---------------------------------------------------------------- r1
@_gs_rule
def rule_r1(gs, graph, nodes, p, arg=None):
    # (원본 텐서를 만드는 Transpose, cos Mul, sin Mul, Neg, Concat(절반 맞바꿈), Add, 다시 붙이는 Concat)
    for tr, mul_c, mul_s, neg, cat_rot, cat_back in (
            ("Transpose", "Mul", "Mul_1", "Neg", "Concat_1", "Concat_3"),
            ("Transpose_1", "Mul_2", "Mul_3", "Neg_1", "Concat_2", "Concat_4")):
        x = _need(nodes, p + tr).outputs[0]
        mul_c, mul_s = _need(nodes, p + mul_c), _need(nodes, p + mul_s)
        neg, cat_rot, cat_back = _need(nodes, p + neg), _need(nodes, p + cat_rot), _need(nodes, p + cat_back)

        # cos, sin 상수 앞에 특수 토큰 몫(cos=1, sin=0)을 채운다
        kc, cos = _const_input(mul_c)
        ks, sin = _const_input(mul_s)
        n_prefix = int(cat_back.inputs[0].shape[2])
        pad_shape = list(cos.shape); pad_shape[2] = n_prefix
        cos_full = np.concatenate([np.ones(pad_shape, cos.dtype), cos], axis=2)
        sin_full = np.concatenate([np.zeros(pad_shape, sin.dtype), sin], axis=2)
        mul_c.inputs[kc] = _const(gs, mul_c.name + "_cos_full", cos_full)
        mul_s.inputs[ks] = _const(gs, mul_s.name + "_sin_full", sin_full)
        mul_c.inputs[_var_input(mul_c)] = x

        # 절반으로 자르는 Slice 두 개: 토큰 축은 자르지 않고 마지막 축만 자르게 한다
        half = cos.shape[-1] // 2
        for k, sl_out in ((0, cat_rot.inputs[1]), (1, neg.inputs[0])):
            sl = sl_out.inputs[0]
            assert sl.op == "Slice", sl.op
            big = np.iinfo(np.int64).max
            starts, ends = ([0], [half]) if k == 0 else ([half], [big])
            sl.inputs = [x,
                         _const(gs, sl_out.name + "_starts", np.array(starts, np.int64)),
                         _const(gs, sl_out.name + "_ends", np.array(ends, np.int64)),
                         _const(gs, sl_out.name + "_axes", np.array([3], np.int64)),
                         _const(gs, sl_out.name + "_steps", np.array([1], np.int64))]

        # 다시 붙이는 Concat을 건너뛴다
        rope_out = cat_back.inputs[1]
        for consumer in list(cat_back.outputs[0].outputs):
            consumer.inputs = [rope_out if t is cat_back.outputs[0] else t for t in consumer.inputs]
        cat_back.outputs.clear()


# ---------------------------------------------------------------- r2
@_gs_rule
def rule_r2(gs, graph, nodes, p, arg=None):
    for mul_c, mul_s, scale in (("Mul", "Mul_1", "Mul_4"), ("Mul_2", "Mul_3", "Mul_5")):
        mul_c, mul_s, scale = _need(nodes, p + mul_c), _need(nodes, p + mul_s), _need(nodes, p + scale)
        _, s = _const_input(scale)
        if s.size != 1:
            raise RuntimeError("{}: 스케일이 스칼라가 아니다".format(scale.name))
        for m in (mul_c, mul_s):
            k, v = _const_input(m)
            m.inputs[k] = _const(gs, m.inputs[k].name + "_scaled", (v * s.reshape(())).astype(v.dtype))
        src = scale.inputs[_var_input(scale)]
        for consumer in list(scale.outputs[0].outputs):
            consumer.inputs = [src if t is scale.outputs[0] else t for t in consumer.inputs]
        scale.outputs.clear()


# ---------------------------------------------------------------- r3
@_gs_rule
def rule_r3(gs, graph, nodes, p, arg=None):
    qkv_mm, qkv_add, reshape = _need(nodes, p + "qkv/MatMul"), _need(nodes, p + "qkv/Add"), _need(nodes, p + "Reshape")
    attn_mm, tr_k = _need(nodes, p + "MatMul"), _need(nodes, p + "Transpose_3")
    tr_q_out = _need(nodes, p + "Transpose").outputs[0]
    tr_k_out = _need(nodes, p + "Transpose_1").outputs[0]

    kw, W = _const_input(qkv_mm)            # (D, 3D)
    kb, b = _const_input(qkv_add)           # (3D,)
    h = qkv_mm.inputs[_var_input(qkv_mm)]
    cq, sq = _const_input(_need(nodes, p + "Mul"))[1], _const_input(_need(nodes, p + "Mul_1"))[1]
    ck, sk = _const_input(_need(nodes, p + "Mul_2"))[1], _const_input(_need(nodes, p + "Mul_3"))[1]

    n_tok, d = cq.shape[2], cq.shape[3]
    total = W.shape[1]
    heads = total // (3 * d)
    half = d // 2
    if cq.shape != (1, 1, n_tok, d) or total != 3 * heads * d:
        raise RuntimeError("예상과 다른 크기: cos {} W {}".format(cq.shape, W.shape))

    # 절반 맞바꿈 rot(x) = [-x[half:], x[:half]] 를 열 재배열로 표현: rot(x)[j] = sign[j] * x[src[j]]
    src = np.zeros(total, np.int64); sign = np.zeros(total, W.dtype)
    for part in range(2):                   # 0: Q, 1: K. V(2)는 회전하지 않으므로 0으로 둔다
        for hd in range(heads):
            base = part * heads * d + hd * d
            j = np.arange(d)
            src[base + j] = base + np.where(j < half, j + half, j - half)
            sign[base + j] = np.where(j < half, -1.0, 1.0)
    W_rot = (W[:, src] * sign).astype(W.dtype)
    b_rot = (b[src] * sign).astype(b.dtype)

    # 토큰별 cos, sin을 (1, 토큰, 3*헤드*d) 배치에 맞게 펼친다. V 몫은 cos=1, sin=0
    def spread(q, k, v_fill):
        parts = [np.tile(q[0, 0], (1, heads)), np.tile(k[0, 0], (1, heads)),
                 np.full((n_tok, heads * d), v_fill, q.dtype)]
        return np.concatenate(parts, axis=1)[None]
    COS, SIN = spread(cq, ck, 1.0), spread(sq, sk, 0.0)

    name = p.strip("/").replace("/", "_")
    v = lambda s: gs.Variable(p + "rope/" + s, dtype=np.float32)
    a_cos, a_rot, a_rot_b, a_sin, a_out = v("cos_out"), v("rot_mm"), v("rot_add"), v("sin_out"), v("out")
    graph.nodes += [
        gs.Node("Mul", p + "rope/MulCos", inputs=[qkv_add.outputs[0], _const(gs, name + "_COS", COS)], outputs=[a_cos]),
        gs.Node("MatMul", p + "rope/RotMatMul", inputs=[h, _const(gs, name + "_W_rot", W_rot)], outputs=[a_rot]),
        gs.Node("Add", p + "rope/RotAdd", inputs=[a_rot, _const(gs, name + "_b_rot", b_rot)], outputs=[a_rot_b]),
        gs.Node("Mul", p + "rope/MulSin", inputs=[a_rot_b, _const(gs, name + "_SIN", SIN)], outputs=[a_sin]),
        gs.Node("Add", p + "rope/Add", inputs=[a_cos, a_sin], outputs=[a_out]),
    ]
    reshape.inputs[0] = a_out
    # Q, K는 이제 나눈 직후의 텐서를 그대로 쓴다. 기존 RoPE 노드들은 cleanup에서 지워진다
    attn_mm.inputs[0] = tr_q_out
    tr_k.inputs[0] = tr_k_out


# ---------------------------------------------------------------- r4
@_gs_rule
def rule_r4(gs, graph, nodes, p, arg=None):
    t1, t3 = _need(nodes, p + "Transpose_1"), _need(nodes, p + "Transpose_3")
    if t3.inputs[0] is not t1.outputs[0] or len(t1.outputs[0].outputs) != 1:
        raise RuntimeError("{}: Transpose 두 개가 바로 이어져 있지 않다. r3를 먼저 적용한다".format(p))
    p1, p3 = t1.attrs["perm"], t3.attrs["perm"]
    t3.attrs["perm"] = [p1[k] for k in p3]
    t3.inputs[0] = t1.inputs[0]


# ---------------------------------------------------------------- r5 (시험)
@_gs_rule
def rule_r5(gs, graph, nodes, p, arg=None):
    chunks = int(arg or 4)
    mm, sm, mm1 = _need(nodes, p + "MatMul"), _need(nodes, p + "Softmax"), _need(nodes, p + "MatMul_1")
    q, kt, v = mm.inputs[0], mm.inputs[1], mm1.inputs[1]
    n_tok = int(q.shape[2])
    sizes = [len(c) for c in np.array_split(np.arange(n_tok), chunks)]
    var = lambda s: gs.Variable(p + "chunk/" + s, dtype=np.float32)
    parts = [var("q{}".format(i)) for i in range(chunks)]
    graph.nodes.append(gs.Node("Split", p + "chunk/Split", attrs={"axis": 2},
                               inputs=[q, _const(gs, p + "chunk/sizes", np.array(sizes, np.int64))], outputs=parts))
    outs = []
    for i, qc in enumerate(parts):
        a, b, c = var("score{}".format(i)), var("prob{}".format(i)), var("out{}".format(i))
        graph.nodes += [
            gs.Node("MatMul", p + "chunk/MatMul{}".format(i), inputs=[qc, kt], outputs=[a]),
            gs.Node("Softmax", p + "chunk/Softmax{}".format(i), attrs={"axis": -1}, inputs=[a], outputs=[b]),
            gs.Node("MatMul", p + "chunk/MatMulV{}".format(i), inputs=[b, v], outputs=[c]),
        ]
        outs.append(c)
    merged = var("merged")
    graph.nodes.append(gs.Node("Concat", p + "chunk/Concat", attrs={"axis": 2}, inputs=outs, outputs=[merged]))
    old = mm1.outputs[0]
    for consumer in list(old.outputs):
        consumer.inputs = [merged if t is old else t for t in consumer.inputs]
    mm1.outputs.clear()


# ---------------------------------------------------------------- r6 (시험)
@_gs_rule
def rule_r6(gs, graph, nodes, p, arg=None):
    block = p[:-len("attn/")]
    for norm in ("norm1/", "norm2/"):
        n = block + norm
        mean, add_eps, mul = _need(nodes, n + "ReduceMean"), _need(nodes, n + "Add"), _need(nodes, n + "Mul")
        x = mean.inputs[0]
        n_tok, dim = int(x.shape[1]), int(x.shape[2])
        eps = float(_const_input(add_eps)[1].reshape(()))
        var = lambda s: gs.Variable(n + "inorm/" + s, dtype=np.float32)
        x4, y4, y3 = var("in4d"), var("out4d"), var("out")
        graph.nodes += [
            gs.Node("Reshape", n + "inorm/Reshape", inputs=[x, _const(gs, "inorm_shape4", np.array([1, n_tok, dim, 1], np.int64))], outputs=[x4]),
            gs.Node("InstanceNormalization", n + "inorm/InstanceNorm", attrs={"epsilon": eps},
                    inputs=[x4, _const(gs, "inorm_ones", np.ones(n_tok, np.float32)), _const(gs, "inorm_zeros", np.zeros(n_tok, np.float32))],
                    outputs=[y4]),
            gs.Node("Reshape", n + "inorm/ReshapeBack", inputs=[y4, _const(gs, "inorm_shape3", np.array([1, n_tok, dim], np.int64))], outputs=[y3]),
        ]
        mul.inputs[_var_input(mul)] = y3


# ---------------------------------------------------------------- r7 (수치 안정성)
def rule_r7(model, size, arg=None):
    import onnx_graphsurgeon as gs
    graph = gs.import_onnx(model)
    targets = [n for n in graph.nodes if n.op == "Softmax" and "lqe_layers" in n.name]
    if not targets:
        raise RuntimeError("lqe_layers의 Softmax를 찾지 못했다")
    for sm in targets:
        x = sm.inputs[0]
        axis = sm.attrs.get("axis", -1)
        base = sm.name.rsplit("/", 1)[0] + "/stable/"
        mx = gs.Variable(base + "max", dtype=np.float32)
        shifted = gs.Variable(base + "shifted", dtype=np.float32)
        graph.nodes += [
            gs.Node("ReduceMax", base + "ReduceMax", attrs={"axes": [axis], "keepdims": 1}, inputs=[x], outputs=[mx]),
            gs.Node("Sub", base + "Sub", inputs=[x, mx], outputs=[shifted]),
        ]
        sm.inputs[0] = shifted
        print("  {} 앞에 최댓값 빼기를 넣음 (axis={})".format(sm.name, axis))
    graph.cleanup().toposort()
    return onnx.shape_inference.infer_shapes(gs.export_onnx(graph))


RULES = {"r7": rule_r7, "r0": rule_r0, "r1": rule_r1, "r2": rule_r2, "r3": rule_r3, "r4": rule_r4, "r5": rule_r5, "r6": rule_r6}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--rules", default="r0", help="쉼표로 구분. 예: r1 또는 r1,r2 또는 r5:4")
    ap.add_argument("--size", type=int, default=640)
    a = ap.parse_args()

    model = onnx.load(a.src)
    before = describe("입력", model)
    for r in a.rules.split(","):
        name, _, arg = r.partition(":")
        model = RULES[name](model, a.size, arg or None)
        after = describe(r, model)
    onnx.checker.check_model(model)
    onnx.save(model, a.dst)

    print("\n연산 종류별 노드 수 변화 (바뀐 것만):")
    for op in sorted(set(before) | set(after)):
        if before[op] != after[op]:
            print("  {:18s} {:5d} -> {:5d}".format(op, before[op], after[op]))
    print("\n저장: {}".format(a.dst))


if __name__ == "__main__":
    main()
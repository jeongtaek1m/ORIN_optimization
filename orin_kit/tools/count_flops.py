#!/usr/bin/env python
"""Multiply-accumulate count (MACs, the number usually quoted as "FLOPs") of static-shape ONNX graphs.

Counts Conv, ConvTranspose, MatMul and Gemm (as fvcore / ptflops do); element-wise ops, normalisation,
activations and resizes are not counted. Shapes come from onnx shape inference.
  python count_flops.py a.onnx [b.onnx ...]
"""
import sys
from collections import Counter

import numpy as np
import onnx


def macs(path):
    m = onnx.shape_inference.infer_shapes(onnx.load(path), strict_mode=False)
    shape = {i.name: tuple(i.dims) for i in m.graph.initializer}
    for v in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output):
        shape[v.name] = tuple(d.dim_value for d in v.type.tensor_type.shape.dim)
    out = Counter()
    for n in m.graph.node:
        a = {x.name: x for x in n.attribute}
        if n.op_type == 'Conv':
            w = shape[n.input[1]]                                  # (Cout, Cin / groups, k...)
            out['Conv'] += int(np.prod(shape[n.output[0]])) * int(np.prod(w[1:]))
        elif n.op_type == 'ConvTranspose':
            w = shape[n.input[1]]                                  # (Cin, Cout / groups, k...)
            out['ConvTranspose'] += int(np.prod(shape[n.input[0]])) * int(np.prod(w[1:]))
        elif n.op_type == 'MatMul':
            out['MatMul'] += int(np.prod(shape[n.output[0]])) * shape[n.input[0]][-1]
        elif n.op_type == 'Gemm':
            w = shape[n.input[1]]
            out['Gemm'] += int(np.prod(shape[n.output[0]])) * (w[1] if not ('transB' in a and a['transB'].i) else w[1])
    params = sum(int(np.prod(i.dims)) for i in m.graph.initializer)
    batch = shape[m.graph.input[0].name][0]
    return out, params, batch, {i.name: shape[i.name] for i in m.graph.input}


if __name__ == '__main__':
    for p in sys.argv[1:]:
        c, params, batch, inputs = macs(p)
        tot = sum(c.values())
        print(f'{p.split("/")[-1]}: inputs {inputs}')
        print(f'  total {tot / 1e9:8.1f} GMACs  ({tot / batch / 1e9:6.1f} per input in the batch of {batch})   '
              + '  '.join(f'{k} {v / 1e9:.1f}' for k, v in c.most_common()) + f'   constants {params / 1e6:.1f} M')

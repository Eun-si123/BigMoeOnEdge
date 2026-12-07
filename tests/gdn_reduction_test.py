#!/usr/bin/env python3
# Check the exact eight-lane expression in the OpenCL kernel against its old
# XOR butterfly, using float32 after every operation (no fused/reordered sums).
import ctypes, random, re, pathlib, struct
root=pathlib.Path(__file__).resolve().parents[1]
s=(root/'third_party/llama.cpp/ggml/src/ggml-opencl/kernels/gated_delta_net.cl').read_text()
block=s.split('#if LANES_PER_COLUMN == 8',1)[1].split('#else',1)[0]
lines=re.findall(r'(?:const float )?(p[0-3]|partial) = ([^;]+);',block)
assert [k for k,v in lines]==['p0','p2','p1','p3','partial']
def f(x): return ctypes.c_float(x).value
def add(a,b): return f(a+b)
# Parse the actual kernel expressions, rather than duplicating the new tree.
import ast
exprs=[(k,ast.parse(re.sub(r'(\d+)u\b',r'\1',v),mode='eval').body) for k,v in lines]
def evaluate(n,d):
 if isinstance(n,ast.Name): return d[n.id]
 if isinstance(n,ast.Constant): return n.value
 if isinstance(n,ast.Subscript): return evaluate(n.value,d)[evaluate(n.slice,d)]
 if isinstance(n,ast.BinOp):
  a,b=evaluate(n.left,d),evaluate(n.right,d)
  if isinstance(n.op,ast.Add): return add(a,b)
  if isinstance(n.op,ast.BitXor): return a^b
 raise AssertionError(ast.dump(n))
r=random.Random(730)
for _ in range(2048):
 a=[f(r.uniform(-1,1)*2**r.randrange(-30,31)) for i in range(64)]
 old=a[:]
 for stride in (4,2,1): old=[add(old[i],old[i^stride]) for i in range(64)]
 for lane in range(64):
  d={'temp':a,'lane':lane,'partial':a[lane]}
  for k,e in exprs: d[k]=evaluate(e,d)
  assert struct.pack('f',d['partial'])==struct.pack('f',old[lane]),(lane,d['partial'],old[lane])
print('PASS: 131072 FP32 lane comparisons; exact XOR addition tree preserved')

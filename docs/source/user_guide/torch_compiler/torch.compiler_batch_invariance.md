(torch.compiler_batch_invariance)=

# Batch Invariance in `torch.compile`

The same input row can come out of a model with different bits depending on how
many other rows share its batch. The math for the row does not change, but
kernels choose tile sizes, split counts and reduction orders from tensor
shapes, and floating-point addition is not associative. Batch-invariant mode
asks Inductor to make these choices without looking at the batch size.

Batch-invariant mode is experimental and covers part of Inductor today. See
Coverage below and the tracking issue
<!-- TODO(devanshi-code18): link the tracking issue once it is filed. -->
`https://github.com/pytorch/pytorch/issues/TBD`.

## The contract

For a function `f` compiled in batch-invariant mode whose inputs carry the
batch in dim 0:

- `f(x)[i]` is bitwise equal to `f(x[i:i+1])[0]`, and to `f(x[:n])[i]` for
  every `n > i`.
- This holds whether the batch dim is compiled as static or as dynamic (for
  example after `torch._dynamo.mark_dynamic(x, 0)`).

Batch-invariant mode does not promise:

- equal results to eager PyTorch or to `torch.compile` in default mode;
- equal results across PyTorch versions, Triton versions or GPU models;
- batch invariance of kernels that Inductor calls but does not generate, such
  as cuBLAS matmuls and custom operators. A caller that needs them batch
  invariant registers its own implementations, as vLLM does (see How vLLM
  uses it below).

## Enabling it

Set the environment variable before starting Python:

```bash
TORCHINDUCTOR_BATCH_INVARIANT=1 python serve.py
```

or set the config before the compiled function first runs:

```python
import torch._inductor.config as inductor_config

inductor_config.batch_invariant = True
```

or pass it to a single `torch.compile` call:

```python
compiled = torch.compile(model, options={"batch_invariant": True})
```

Batch-invariant mode fixes the configs of the reduction kernels Inductor
generates, but it does not yet stop benchmarking at compile time, which decides
whether to pad matmuls (on by default on GPUs) and picks GEMM kernels under
max-autotune. Until it does, also set `inductor_config.deterministic = True`.

## What it costs

- Each generated reduction kernel runs with one config picked by heuristics:
  Inductor does not benchmark reduction configs at runtime, tune their
  `RBLOCK` and `num_warps` with coordinate descent, or scale `RBLOCK`
  dynamically.
- Persistent-reduction configs are picked as if there were at least 4096 rows
  to reduce, so these kernels can be slower for small batches than in default
  mode.

Measure throughput for your model at the batch sizes you serve.

## Coverage

Batch invariant today, on the Triton GPU backend: persistent reductions, where
a whole row is reduced in one block. Inductor uses them for row-wise reductions
of up to 1024 elements, for example LayerNorm, RMSNorm and softmax over short
rows.

Not batch invariant yet:

- looped and split reductions over longer rows still choose their config from
  the batch size;
- compile-time benchmarking, unless `deterministic` is also set (see above);
- matmuls with M == 1 or with small K and N, which Inductor can rewrite into a
  multiply and a sum depending on M;
- the number of KV splits in FlexAttention decoding;
- split scans such as long `cumsum`;
- `var`, `var_mean` and `std` of bf16 or fp16 rows of 1024 to 32768
  elements, which can use another algorithm for a batch of 1;
- inputs whose batch dim is the innermost one (column-major), whose rows
  can come out differently at small batch sizes (a row is contiguous in a
  batch of 1 but strided in larger batches);
- a dynamic batch dim at batch size 1, which is compiled as a static size 1
  and can load memory in another vector width;
- combo kernels (`combo_kernels=True`), which group kernels and pick their
  shared config by size or by timing;
- values computed from more than four inputs and broadcast over the batch,
  which are stored to memory at some batch sizes (rounding bf16 and fp16
  values) and recomputed in fp32 at others;
- backward passes that fuse a row reduction with a column reduction (for
  example RMSNorm's backward), which happens only from 4096 rows;
- fused multiply-adds, which the Triton compiler may contract differently for
  different kernel configs;
- kernels from the C++ CPU backend, whose code generation does not read the
  flag.

## How vLLM uses it

vLLM's batch-invariant mode (`VLLM_BATCH_INVARIANT=1`) sets
`torch._inductor.config.batch_invariant = True`. Depending on the GPU, it also
registers batch-invariant kernels for some ATen ops through `torch.library`,
such as matmuls on NVIDIA GPUs of compute capability 8.x, AMD GPUs and Intel
GPUs. Inside compiled code, Inductor calls the registered mm, addmm and bmm
kernels as extern kernels unless it rewrites the matmul or picks another kernel
by benchmarking (see the note on `deterministic` above). Ops that Inductor
decomposes or lowers itself, such as softmax and mean, run as kernels Inductor
generates, so they depend on this mode. See
[vLLM's batch invariance documentation](https://docs.vllm.ai/en/latest/features/batch_invariance/).

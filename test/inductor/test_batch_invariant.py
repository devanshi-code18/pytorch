# Owner(s): ["module: inductor"]
"""Contract test for torch._inductor.config.batch_invariant.

With batch_invariant=True, row i of a compiled function's output must be
bitwise equal whatever batch computed it: alone, among the first n rows, or a
graph compiled for another batch size. Each case compiles for the full batch
and for sub-batches and compares rows bitwise, in three modes:
- static: dynamic=False, one compile per batch size;
- dynamic: dynamic=True, one compile per batch size (with its own size hints);
- mark_dynamic: batch dim marked dynamic on the full batch and that graph
  reused; a batch of 1 still recompiles (size-1 specialization).
Kernels that Inductor calls but does not generate, such as cuBLAS matmuls, are
outside the contract (see _check's extern).

Each GPU case is sized from the Inductor heuristic it crosses and scaled by
the device's SM count where the heuristic uses it. Inputs are fp32, since a
bf16 output can round away a change in reduction order.

Known gaps (_known_gap) are strict:
- the case runs every sub-batch and must then fail with BatchVarianceError
  (rows differ bitwise); it is reported as passed, as with
  common_device_type.expectedFailure, and prints "known gap held";
- any other exception propagates unchanged, so neither a crash nor a failed
  sanity check is taken for the gap;
- a gap that no longer reproduces fails the test, so the PR that fixes a gap
  must delete its marker;
- a gap whose outcome depends on benchmark timing cannot be checked strictly,
  so its cases are skipped until its fix lands.
"""

import contextlib
import functools
from typing import NamedTuple

import torch
import torch._inductor.config as inductor_config
import torch.nn.functional as F
from torch._inductor.codegen.triton_combo_kernel import LARGE_NUMELS
from torch._inductor.runtime.hints import DeviceProperties
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import fresh_cache
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import HardwareClassification, parametrize
from torch.testing._internal.inductor_utils import HAS_CPU, HAS_CUDA_AND_TRITON
from torch.utils._pytree import tree_flatten


MODES = ("static", "dynamic", "mark_dynamic")


class Gap(NamedTuple):
    fix: str  # the PR that closes the gap; it must delete the gap's markers
    what: str
    timing: bool = False


# PR1 fixes #206923; PR3, PR4 and PR5 are the follow-up batch_invariant PRs.
SPLIT = Gap(
    "PR1 (fixes #206923)",
    "a long row is split into two kernels only when there are fewer than "
    "2 * num_SMs rows (Reduction.num_splits)",
)
OUTER = Gap(
    "PR1 (fixes #206923)",
    "an outer reduction is split unless it has 64 * num_SMs or more outputs",
)
LOOPED = Gap(
    "PR1 (fixes #206923)",
    "a looped reduction with 10+ loads and reductions caps R0_BLOCK at 1024 "
    "once size_hints['x'] >= 1024 (sm100+ already caps it at 1024)",
)
BENCHMARK = Gap(
    "PR3",
    "compile-time benchmarking (max-autotune GEMM and flex choices, "
    "benchmark_combo_kernel) picks kernels per shape by timing",
    timing=True,
)
MM = Gap(
    "PR4",
    "under coordinate_descent_tuning, mm with a static M == 1 becomes an "
    "Inductor mul + sum reduction",
)
FLEX_SPLIT = Gap("PR5", "flex decoding sizes SPLIT_KV from batch * kv_heads")
FLEX_STATIC = Gap(
    "open",
    "flex decoding runs only for a static batch: a dynamic batch uses the flex "
    "attention kernel, but its batch of 1 recompiles static and decodes",
)
SCAN = Gap(
    "open",
    "a long scan splits when there are fewer than 2 * num_SMs rows, and the "
    "#206923 fix leaves scans out",
)
DYNAMIC_BATCH_ONE = Gap(
    "open",
    "dynamic=True specializes a batch of 1, whose load drops the row-stride "
    "term, and Triton vectorizes that load differently",
)
CPU_THREADS = Gap(
    "open",
    "the cpp backend also splits the reduction dim across threads when there "
    "are fewer than 2 * threads rows",
)
CPU_WELFORD = Gap(
    "open",
    "the cpp backend computes 768-wide layer_norm statistics with Welford for "
    "a static batch of 1 and without it for 8 rows",
)


class BatchVarianceError(AssertionError):
    """Rows differ bitwise between batch sizes."""


def _known_gap(select):
    """Mark the params for which select(device, **params) returns a Gap.

    Apply it below every @parametrize. See the module docstring for the policy.
    """

    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(self, device, **params):
            gap = select(device, **params)
            if gap is None:
                return fn(self, device, **params)
            if gap.timing:
                self.skipTest(f"{gap.what}; not checked until {gap.fix} lands")
            try:
                fn(self, device, **params)
            except BatchVarianceError as e:
                print(f"known gap held ({gap.fix}): {self.id()}: {e}")
                return
            self.fail(
                f"known gap no longer reproduces, remove its marker (fix: "
                f"{gap.fix}): {gap.what}"
            )

        return wrapper

    return decorator


def _major(device):
    return DeviceProperties.create(torch.device(device)).major


def _modes(fn):
    return parametrize("mode", MODES)(fn)


def _bits(t):
    int_dtype = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
    return t.view(int_dtype[t.element_size()])


_ROW_OPS = {
    "sum": lambda x: x.sum(-1),
    "mean": lambda x: x.mean(-1),
    "softmax": lambda x: x.softmax(-1),
    "log_softmax": lambda x: x.log_softmax(-1),
    "cumsum": lambda x: x.cumsum(-1),
    "layer_norm": lambda x, w, b: F.layer_norm(x, x.shape[-1:], w, b),
    "rms_norm": lambda x, w: F.rms_norm(x, x.shape[-1:], w),
}


class BatchInvariantTestBase(TestCase):
    # Sub-batches compared with the full batch.
    SUB_BATCHES = (1, 3)
    DYNAMIC_SUB_BATCHES = (1, 3)

    def setUp(self):
        super().setUp()
        self._stack = contextlib.ExitStack()
        self._stack.enter_context(inductor_config.patch(batch_invariant=True))
        torch.manual_seed(0)

    def tearDown(self):
        self._stack.close()
        super().tearDown()

    def _rand(self, *shape):
        return torch.randn(*shape, device=self.device_type, dtype=torch.float32)

    def _row_case(self, op, rows, cols):
        x = self._rand(rows, cols)
        params = {"layer_norm": 2, "rms_norm": 1}.get(op, 0)
        return _ROW_OPS[op], [x], tuple(self._rand(cols) for _ in range(params))

    def _check(
        self,
        fn,
        batched,
        params=(),
        *,
        mode,
        sub_batches=None,
        extern=False,
        atol=1e-2,
        rtol=1e-2,
    ):
        """Compare rows of fn(*batched[:b], *params) with the full batch, bitwise.

        batched: inputs whose dim 0 is the batch. params: inputs passed whole.
        extern: fn may run as an extern kernel (cuBLAS), which is outside the
        contract: rows may then differ only if every compiled result, full
        batch included, is bitwise the eager result at its batch size.
        atol/rtol: sanity check of the full batch against eager.
        Raises BatchVarianceError after checking every sub-batch.
        """
        if sub_batches is None:
            sub_batches = (
                self.DYNAMIC_SUB_BATCHES if mode == "dynamic" else self.SUB_BATCHES
            )
        dynamic = {"static": False, "dynamic": True, "mark_dynamic": None}[mode]

        def compile_fn():
            torch._dynamo.reset()
            return torch.compile(fn, dynamic=dynamic, fullgraph=True)

        def run(compiled, b):
            inputs = [t[:b].clone() for t in batched]
            if mode == "mark_dynamic" and b == n:
                for t in inputs:
                    torch._dynamo.mark_dynamic(t, 0)
            with fresh_cache():
                return tree_flatten(compiled(*inputs, *params))[0]

        n = batched[0].size(0)
        compiled = compile_fn()
        outs = {n: run(compiled, n)}
        eager = {n: tree_flatten(fn(*batched, *params))[0]}
        self.assertEqual(outs[n], eager[n], atol=atol, rtol=rtol)

        differ = []
        for b in sub_batches:
            if mode != "mark_dynamic":
                compiled = compile_fn()
            outs[b] = run(compiled, b)
            for i, (out, ref) in enumerate(zip(outs[b], outs[n])):
                count = (_bits(out) != _bits(ref[:b])).sum().item()
                if count:
                    differ.append(
                        f"output {i}: rows 0:{b} differ from the batch of {n} "
                        f"in {count} of {out.numel()} elements"
                    )
        if differ and extern:
            for b in sub_batches:
                eager[b] = tree_flatten(fn(*[t[:b] for t in batched], *params))[0]
            if all(
                torch.equal(_bits(out), _bits(ref))
                for b in outs
                for out, ref in zip(outs[b], eager[b])
            ):
                return
        if differ:
            raise BatchVarianceError(f"mode={mode}: " + "; ".join(differ))


class CudaBatchInvariantTest(BatchInvariantTestBase):
    hw_classification = HardwareClassification.CUDA

    # dynamic=True batch 1 is test_dynamic_batch_one: elsewhere it would add
    # DYNAMIC_BATCH_ONE to the gap a case targets.
    DYNAMIC_SUB_BATCHES = (3,)

    def setUp(self):
        super().setUp()
        if not HAS_CUDA_AND_TRITON or torch.version.hip:
            self.skipTest("sizes and gaps are derived for Triton on NVIDIA GPUs")

    def _num_sm(self):
        props = DeviceProperties.create(torch.device(self.device_type))
        return props.multi_processor_count

    # Contract cases that hold today, at 8 rows: persistent reductions (rows of
    # up to 1024) and unsplit looped reductions.
    @parametrize(
        "case",
        ["sum_768", "softmax_1024", "layer_norm_768", "rms_norm_4096", "sum_8192"],
    )
    @_modes
    def test_reduction(self, device, mode, case):
        op, cols = case.rsplit("_", 1)
        fn, batched, params = self._row_case(op, 8, int(cols))
        self._check(fn, batched, params, mode=mode)

    # Reduction.num_splits / reduction_split_factor: a row longer than the
    # no-split threshold (8192 before sm100, at most 40960 from sm100) is split
    # only when there are fewer than 2 * num_SMs rows. 2 * num_SMs rows of
    # 2**16 run unsplit; 1 and 3 rows split 8 ways. In mark_dynamic mode only
    # batch 1 splits: row 0 differs on H100 (sm90, R0_BLOCK=2048), whereas on
    # B200 (sm100, R0_BLOCK=1024) row 0 matches the unsplit sum (in static mode
    # too, only 2 of 3 rows differ); other GPUs are unverified.
    @_modes
    @_known_gap(
        lambda device, mode: None
        if mode == "mark_dynamic" and _major(device) >= 10
        else SPLIT
    )
    def test_split_reduction(self, device, mode):
        x = self._rand(2 * self._num_sm(), 2**16)
        self._check(lambda x: x.sum(-1), [x], mode=mode)

    # Reduction.num_splits returns ReductionHint.DEFAULT at 64 * num_SMs rows
    # (which lowers the persistent cutoff from 1024 to 64), but for contiguous
    # inner reductions SIMDKernelFeatures.reduction_hint upgrades DEFAULT back
    # to INNER when all reduction deps are contiguous (and
    # tiling_scores_suggest_inner_reduction would also return True as fallback),
    # so 768-wide rows keep the same config at every batch size on main
    # (verified on H100 and B200).
    @parametrize("op", ["sum", "softmax", "layer_norm", "rms_norm"])
    @_modes
    def test_reduction_hint(self, device, mode, op):
        fn, batched, params = self._row_case(op, 64 * self._num_sm(), 768)
        self._check(fn, batched, params, mode=mode)

    # Reduction.num_splits: an outer reduction gets ReductionHint.DEFAULT and no
    # split at 64 * num_SMs outputs or more; below that it is split by
    # reduction_split_factor (8 ways for 1024 rows at 64 or 192 outputs).
    @_modes
    @_known_gap(lambda device, **_: OUTER)
    def test_outer_reduction(self, device, mode):
        x = self._rand(2 * self._num_sm(), 1024, 64)
        self._check(lambda x: x.sum(1), [x], mode=mode)

    # ReductionHeuristic.get_configs: with 10+ loads and reductions and
    # size_hints["x"] >= 1024, R0_BLOCK is capped at 1024. Before sm100 the cap
    # is otherwise 2048, so 2048-wide rows take one R0_BLOCK at 1 and 3 rows
    # and two at 1024 rows. From sm100 the cap is 1024 at every size.
    @_modes
    @_known_gap(lambda device, **_: LOOPED if _major(device) < 10 else None)
    def test_looped_reduction_many_loads(self, device, mode):
        xs = [self._rand(1024, 2048) for _ in range(10)]
        self._check(lambda *xs: sum(xs).sum(-1), xs, mode=mode)

    # dynamic=True, batch 1 against a symbolic batch of 8. 2**18 matches today
    # only because both batch sizes split the row 32 ways; the #206923 fix
    # stops the split, and that fix adds the 2**18 marker.
    @parametrize("cols", [8192, 2**18])
    @_known_gap(lambda device, cols: DYNAMIC_BATCH_ONE if cols == 8192 else None)
    def test_dynamic_batch_one(self, device, cols):
        x = self._rand(8, cols)
        self._check(lambda x: x.sum(-1), [x], mode="dynamic", sub_batches=(1,))

    # Scan.num_splits uses Reduction.num_splits: 2**16-wide rows run as one
    # scan at 2 * num_SMs rows and as a split scan at 1 and 3 rows.
    @_modes
    @_known_gap(lambda device, **_: SCAN)
    def test_split_scan(self, device, mode):
        x = self._rand(2 * self._num_sm(), 2**16)
        self._check(lambda x: x.cumsum(-1), [x], mode=mode)

    # mm in decomposition.py: under coordinate_descent_tuning (max-autotune
    # mode) a static M == 1 becomes a mul + sum reduction; larger M stays an
    # extern kernel. deterministic=True (needed until PR3) keeps max-autotune
    # on the extern kernel and pad_mm off. Not covered: _use_small_mm_pointwise
    # (M >= 64, K < 5, N < 5), whose 4-term sum can match cuBLAS bitwise.
    @parametrize("max_autotune", [False, True])
    @_modes
    @_known_gap(
        lambda device, mode, max_autotune: MM
        if max_autotune and mode != "dynamic"
        else None
    )
    def test_mm(self, device, mode, max_autotune):
        x, w = self._rand(8, 1024), self._rand(1024, 1024)
        patches = {
            "max_autotune": max_autotune,
            "coordinate_descent_tuning": max_autotune,
            "deterministic": True,
        }
        with inductor_config.patch(patches):
            self._check(torch.mm, [x], (w,), mode=mode, extern=True)

    # No batch-size rewrite applies to bmm over its batch dim.
    @parametrize("max_autotune", [False, True])
    @_modes
    def test_bmm(self, device, mode, max_autotune):
        a, b = self._rand(8, 64, 128), self._rand(8, 128, 64)
        patches = {"max_autotune": max_autotune, "deterministic": True}
        with inductor_config.patch(patches):
            self._check(torch.bmm, [a, b], mode=mode, extern=True)

    # The flex attention kernel's config depends on head_dim and dtype only.
    @parametrize("max_autotune", [False, True])
    @_modes
    def test_flex_attention(self, device, mode, max_autotune):
        from torch.nn.attention.flex_attention import flex_attention

        q, k, v = (self._rand(8, 4, 256, 64) for _ in range(3))
        patches = {"max_autotune": max_autotune, "deterministic": max_autotune}
        with inductor_config.patch(patches):
            self._check(flex_attention, [q, k, v], mode=mode)

    # flex_decoding.get_split_k: SPLIT_KV = num_SMs // (batch * kv_heads) * 2,
    # so 8, 3 and 1 rows of 4 heads get different KV partitions. The block mask
    # has 128-wide blocks over num_SMs * 128 keys, so every split has work.
    # Static mode is PR5's gap. With a dynamic batch, _use_flex_decoding falls
    # back to the flex attention kernel, which a batch of 3 reuses, but a batch
    # of 1 recompiles static and decodes. FP fusion is off: FMA contraction in
    # the cross-split reduction is a separate gap.
    @parametrize("max_autotune", [False, True])
    @_modes
    @_known_gap(
        lambda device, mode, max_autotune: {
            "static": FLEX_SPLIT,
            "mark_dynamic": FLEX_STATIC,
        }.get(mode)
    )
    def test_flex_decode(self, device, mode, max_autotune):
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention

        kv_len = 128 * self._num_sm()
        block_mask = create_block_mask(
            lambda b, h, q_idx, kv_idx: kv_idx >= 0,
            None,
            None,
            1,
            kv_len,
            device=self.device_type,
        )
        q = self._rand(8, 4, 1, 64)
        k, v = self._rand(8, 4, kv_len, 64), self._rand(8, 4, kv_len, 64)
        patches = {
            "max_autotune": max_autotune,
            "deterministic": max_autotune,
            "triton.enable_fp_fusion": False,
        }
        with inductor_config.patch(patches):
            self._check(
                lambda q, k, v: flex_attention(q, k, v, block_mask=block_mask),
                [q, k, v],
                mode=mode,
            )

    # _default_custom_combo_kernel_horizontal_partition gives a reduction its
    # own kernel once numel * rnumel > LARGE_NUMELS: at the full batch each sum
    # runs as its own kernel, at 1 and 3 rows they share one combo kernel. Both
    # are unsplit looped reductions with R0_BLOCK at the cap and XBLOCK=1, so
    # the combined config matches each standalone one. The full batch stays
    # under 64 * num_SMs rows to avoid ReductionHint.DEFAULT in num_splits.
    @_modes
    @inductor_config.patch(combo_kernels=True)
    def test_combo_kernels(self, device, mode):
        rows = LARGE_NUMELS // 8192 + 1
        if rows >= 64 * self._num_sm():
            self.skipTest(
                f"{rows} rows would also cross the 64 * num_SMs num_splits cutoff"
            )
        x, y = self._rand(rows, 8192), self._rand(rows, 4096)
        self._check(lambda x, y: (x.sum(-1), y.sum(-1)), [x, y], mode=mode)

    # Max-autotune without deterministic=True, and benchmark_combo_kernel.
    @parametrize("op", ["mm", "flex_attention", "combo_kernels"])
    @_modes
    @_known_gap(lambda device, **_: BENCHMARK)
    def test_benchmarking(self, device, mode, op):
        if op == "mm":
            x, w = self._rand(8, 1024), self._rand(1024, 1024)
            with inductor_config.patch(max_autotune=True):
                self._check(torch.mm, [x], (w,), mode=mode, extern=True)
        elif op == "flex_attention":
            from torch.nn.attention.flex_attention import flex_attention

            q, k, v = (self._rand(8, 4, 256, 64) for _ in range(3))
            with inductor_config.patch(max_autotune=True):
                self._check(flex_attention, [q, k, v], mode=mode)
        else:
            x, y = self._rand(8, 4096), self._rand(8, 512)
            patches = {"combo_kernels": True, "benchmark_combo_kernel": True}
            with inductor_config.patch(patches):
                self._check(lambda x, y: (x.sum(-1), y.sum(-1)), [x, y], mode=mode)


class CpuBatchInvariantTest(BatchInvariantTestBase):
    hw_classification = HardwareClassification.CPU

    def setUp(self):
        super().setUp()
        # The cpp backend splits a reduction across threads when a batch has
        # few rows (CPU_THREADS, test_parallel_reduction). One thread keeps the
        # other cases on the rest of the backend on any machine.
        self._stack.enter_context(inductor_config.patch({"cpp.threads": 1}))

    @parametrize(
        "case",
        [
            "sum_8192",
            "mean_8192",
            "softmax_32768",
            "log_softmax_131072",
            "layer_norm_768",
            "layer_norm_8192",
            "rms_norm_4096",
            "cumsum_16384",
        ],
    )
    @_modes
    @_known_gap(
        lambda device, mode, case: CPU_WELFORD
        if case == "layer_norm_768" and mode != "dynamic"
        else None
    )
    def test_reduction(self, device, mode, case):
        op, cols = case.rsplit("_", 1)
        fn, batched, params = self._row_case(op, 8, int(cols))
        self._check(fn, batched, params, mode=mode)

    @_modes
    def test_outer_reduction(self, device, mode):
        x = self._rand(8, 1024, 64)
        self._check(lambda x: x.sum(1), [x], mode=mode)

    @_known_gap(lambda device: CPU_THREADS)
    @inductor_config.patch({"cpp.threads": 4})
    def test_parallel_reduction(self, device):
        x = self._rand(8, 8192)
        self._check(lambda x: x.sum(-1), [x], mode="static")


instantiate_device_type_tests(CudaBatchInvariantTest, globals(), only_for="cuda")
instantiate_device_type_tests(CpuBatchInvariantTest, globals(), only_for="cpu")

if __name__ == "__main__":
    if HAS_CPU or HAS_CUDA_AND_TRITON:
        run_tests()

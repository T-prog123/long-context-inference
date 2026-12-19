"""K5 uses tuned FlashInfer. The Triton alternative runs only in sweeps."""
import torch
import triton
import triton.language as tl


PICK = "fa2-prefill-split-24576"


@triton.jit
def _prefill(Q, K, V, Ids, O, nq, length, BM: tl.constexpr, BN: tl.constexpr):
    # Process whole prefix tiles without masks. The remaining prefix and
    # query rows share a causal loop that also handles partial final tiles.
    prefix = length - nq
    boundary = prefix // BN * BN
    pid = tl.program_id(0)
    head = pid % 16
    row = pid // 16 * BM
    qi = row + tl.arange(0, BM)
    d = tl.arange(0, 256)
    off = (qi[:, None] * 16 + head) * 256 + d[None, :]
    q = tl.load(Q + off, mask=qi[:, None] < nq, other=0.)
    maximum = tl.full((BM,), -float("inf"), tl.float32)
    denom = tl.full((BM,), 0., tl.float32)
    acc = tl.full((BM, 256), 0., tl.float32)
    for masked in tl.static_range(2):
        start = boundary if masked else 0
        stop = prefix + row + BM if masked else boundary
        for pos in range(start, stop, BN):
            idx = pos + tl.arange(0, BN)
            if masked:
                pages = tl.load(Ids + idx, mask=idx < length, other=0)
            else:
                pages = tl.load(Ids + idx)
            kv = (pages[:, None] * 4 + head // 4) * 256 + d[None, :]
            keys = tl.load(K + kv)
            score = tl.dot(q, tl.trans(keys)) * (1.4426950408889634 / 16.)
            if masked:
                score = tl.where(idx[None, :] <= prefix + qi[:, None], score, -float("inf"))
            new_max = tl.maximum(maximum, tl.max(score, 1))
            p = tl.exp2(score - new_max[:, None])
            alpha = tl.exp2(maximum - new_max)
            denom = denom * alpha + tl.sum(p, 1)
            values = tl.load(V + kv)
            acc = tl.dot(p.to(tl.bfloat16), values, acc * alpha[:, None])
            maximum = new_max
    tl.store(O + off, acc / denom[:, None], mask=qi[:, None] < nq)


def candidates(q, k, v, ids):
    import flashinfer

    if q.shape[1:] != (16, 256) or not 1 <= len(q) <= min(4096, len(ids)):
        raise ValueError("Expected 1–4096 queries with 16 heads of width 256 and enough KV pages")
    for size in (49152, 32768, 24576, 20480):
        space = torch.empty(384 * 1024**2, device=q.device, dtype=torch.uint8)
        wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(space, "NHD", backend="fa2")
        wrapper.begin_forward(ids.new_tensor([0, len(q)]), ids.new_tensor([0, len(ids)]),
                              ids, ids.new_ones(1), 16, 4, 256, 1, q_data_type=q.dtype,
                              kv_data_type=q.dtype, fixed_split_size=size)

        def prefill(wrapper=wrapper):
            return wrapper.forward(q, (k, v), sm_scale=1/16, logits_soft_cap=0.,
                                   causal=True, window_left=-1)
        yield f"fa2-prefill-split-{size}", prefill
    out = torch.empty_like(q)
    for bm, bn, warps, stages in [(64, 32, 4, 1), (64, 64, 4, 1),
                                   (64, 32, 4, 2), (128, 32, 8, 1)]:
        def invoke(bm=bm, bn=bn, warps=warps, stages=stages):
            _prefill[(triton.cdiv(len(q), bm) * 16,)](
                q, k, v, ids, out, len(q), len(ids), bm, bn,
                num_warps=warps, num_stages=stages)
            return out
        yield f"prefill-{bm}x{bn}-w{warps}-s{stages}", invoke

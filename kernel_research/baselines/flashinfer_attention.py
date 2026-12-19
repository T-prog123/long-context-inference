"""K5 / K6. One full-attention layer, with K and V already in the page pool."""

import torch

CAPACITY = 102400
Q_HEADS, KV_HEADS, DIM = 16, 4, 256


def reference_attention(q, k, v, indices, chunk=32):
    """Independent FP32 GQA with bottom-right causal alignment, bounded query tiles."""
    nq, heads, dim = q.shape
    length = indices.numel()
    kv_heads = k.shape[1]
    if nq > length or heads % kv_heads:
        raise ValueError("Invalid grouped attention dimensions")
    # Keep one copy of each KV head. The four query heads in its group
    # share the same K/V instead of replicating the entire cache.
    keys = k.index_select(0, indices).float().transpose(0, 1)
    values = v.index_select(0, indices).float().transpose(0, 1)
    positions = torch.arange(length, device=q.device)
    output = torch.empty_like(q, dtype=torch.float32)
    group = heads // kv_heads
    for start in range(0, nq, chunk):
        end = min(start + chunk, nq)
        rows = end - start
        query = q[start:end].float().reshape(rows, kv_heads, group, dim)
        query = query.transpose(0, 1).reshape(kv_heads, rows * group, dim)
        scores = torch.bmm(query, keys.transpose(1, 2)).mul_(dim ** -0.5)
        if nq > 1:
            absolute = length - nq + torch.arange(start, end, device=q.device)
            future = positions[None, :] > absolute[:, None]
            scores.view(kv_heads, rows, group, length).masked_fill_(
                future[None, :, None, :], -torch.inf
            )
        product = torch.bmm(torch.softmax(scores, dim=-1), values)
        output[start:end] = product.reshape(kv_heads, rows, group, dim).transpose(
            0, 1
        ).reshape(rows, heads, dim)
    return output


def page_ids(k, v, length, layout):
    """Place the same logical KV sequence in sequential or permuted slots."""
    ids = torch.arange(1, length + 1, device=k.device, dtype=torch.int32)
    if layout == "shuffled":
        ids = ids[torch.randperm(length, device=k.device)]
        slots = ids.long()
        for pool in (k, v):
            pool.index_copy_(0, slots, pool[1:length + 1].clone())
    elif layout != "non-shuffled":
        raise ValueError(f"Unknown KV page layout: {layout}")
    return ids


def prepare(case, *, with_inputs=False):
    import flashinfer

    nq, length = case["q_len"], case["kv_len"]
    dtype = torch.bfloat16
    q = torch.randn(nq, Q_HEADS, DIM, device="cuda", dtype=dtype)
    k = torch.randn(CAPACITY + 1, KV_HEADS, DIM, device="cuda", dtype=dtype)
    v = torch.randn_like(k)
    space = torch.empty(384 * 1024**2, device="cuda", dtype=torch.uint8)
    ptr = torch.tensor([0, length], device="cuda", dtype=torch.int32)
    # SGLang reserves slot zero. Each page contains one token.
    ids = page_ids(k, v, length, case.get("page_layout", "non-shuffled"))
    last = torch.ones(1, device="cuda", dtype=torch.int32)
    plan = (ptr, ids, last, Q_HEADS, KV_HEADS, DIM, 1)
    if case["kernel"] == "K5":
        wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(space, "NHD", backend="fa2")
        qo = torch.tensor([0, nq], device="cuda", dtype=torch.int32)
        wrapper.begin_forward(qo, *plan, q_data_type=dtype, kv_data_type=dtype)
        options = dict(causal=True, window_left=-1)
    else:
        wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            space, "NHD", backend="fa2", use_tensor_cores=True, use_cuda_graph=True,
            paged_kv_indptr_buffer=torch.empty_like(ptr),
            paged_kv_indices_buffer=torch.empty(CAPACITY, device="cuda", dtype=torch.int32),
            paged_kv_last_page_len_buffer=torch.empty_like(last),
        )
        wrapper.begin_forward(*plan, data_type=dtype, q_data_type=dtype, disable_split_kv=False)
        options = {}

    def invoke():
        # The model already applied RoPE. FlashInfer expands page-size-one
        # 3D K and V tensors to [capacity+1, 1, 4, 256] without copying.
        return wrapper.forward(q, (k, v), sm_scale=DIM ** -0.5, logits_soft_cap=0.0, **options)

    def reference():
        return reference_attention(q, k, v, ids)

    if with_inputs:
        return invoke, reference, (q, k, v, ids)
    return invoke, reference

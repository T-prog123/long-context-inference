"""K6 tunes the FlashInfer FA2 decode split size."""
import torch

def pick(q, k, v, ids):
    # Aim for 40 work partitions, including the original 100001-page case.
    return f"fa2-split-{max(64, (len(ids) + 39) // 40)}"


def candidates(q, k, v, ids):
    import flashinfer

    if q.shape != (1, 16, 256) or not len(ids):
        raise ValueError("Decode requires one query with 16 heads of width 256 and nonempty KV")
    ptr = ids.new_tensor([0, len(ids)])
    last = ids.new_ones(1)
    # The persistent graph plan on a 5090 has room for 85 partitions.
    sizes = [max(64, (len(ids) + n - 1) // n) for n in (40, 42, 64, 80, 32, 24)]
    for split in dict.fromkeys(sizes + [64, 128, 192, 256, 512, 1200, 2382, 2400, 2432,
                                       2440, 2496, 2501, 2560, 2565, 2632, 2703, 2778, 2942, 3126]):
        if split * 85 < len(ids):
            continue
        space = torch.empty(384 * 1024**2, device=q.device, dtype=torch.uint8)
        wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            space, "NHD", backend="fa2", use_tensor_cores=True, use_cuda_graph=True,
            paged_kv_indptr_buffer=torch.empty_like(ptr),
            paged_kv_indices_buffer=ids.new_empty(max(102400, len(ids))),
            paged_kv_last_page_len_buffer=torch.empty_like(last))
        wrapper.begin_forward(ptr, ids, last, 16, 4, 256, 1, data_type=q.dtype,
                              q_data_type=q.dtype, fixed_split_size=split)

        def decode(wrapper=wrapper):
            return wrapper.forward(q, (k, v), sm_scale=1/16, logits_soft_cap=0.)
        yield f"fa2-split-{split}", decode

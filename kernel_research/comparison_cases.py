"""Enumerate the complete single-request AutoRound workload for compare.py."""


def all_cases(manifest):
    cases = list(manifest["cases"])
    # The reference counted the auxiliary projections but only stored
    # individual shapes for the main projections. Both use the same M.
    for main, aux in (("K1", "K2"), ("K3", "K4")):
        for m in sorted({c["m"] for c in cases if c["kernel"] == main}):
            cases.append(dict(id=f"{aux}-{m}x4096x64", kernel=aux, m=m,
                              k=4096, n=64, launches=[aux]))

    # Each K6 reference pools the first 25 decode steps for one prompt.
    # Only the original cases carry a trace median. All steps have the
    # same verified launch signatures, including the split-KV merge.
    for c in manifest["cases"]:
        if c["kernel"] == "K6":
            for step in range(1, c["observations"] // 8):
                length = c["kv_len"] + step
                cases.append(dict(id=f"K6-{length}", kernel="K6", q_len=1,
                                  kv_len=length, launches=c["launches"]))
    return sorted(cases, key=lambda c: (c["kernel"], c.get("kv_len", 0), c["id"]))


def layout_cases(cases):
    for case in cases:
        if case["kernel"] in ("K5", "K6"):
            for layout in ("non-shuffled", "shuffled"):
                yield dict(case, page_layout=layout)
        else:
            yield case


def result_key(case):
    return case["id"] + ("-shuffled" if case.get("page_layout") == "shuffled" else "")

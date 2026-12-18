#!/usr/bin/env python3
"""Metric 1 -- Generation success rate (Tier A, all 5 methods).

Definition: a sample (method, map_id) "succeeds" iff a parseable primary
artifact exists on disk for it (see lib.generation_ok): the file exists,
is non-empty, and (for Ours specifically) its own map_result.json does not
report ok=false. This is a STRICTER check than "a map.xodr file exists" for
Ours -- some Ours outputs leave a stale map.xodr on disk from an earlier
attempt even when the final compile failed; we treat
those as failures too, matching what the generator itself reports.

For ScenarioControl / LCTGen / ML-SceGen / OmniTester, success is exactly
"the documented primary output file exists and is non-empty" -- these
methods do not expose an equivalent internal ok/fail flag we can check
beyond the presence of an ERROR.txt sentinel (checked, and used to
distinguish "failed" from "no output" in the reason string, though both
count as failure).

Output: partials/m1_success.json with per-method-per-family and overall
pass/fail counts + explicit lists of failing ids (so the numbers can be
spot-checked against disk).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib


def run():
    out = {sc: {} for sc in lib.SCOPES}; out["overall"] = {}
    fail_lists = {}
    for method in lib.METHODS:
        rows = []
        for map_id, source in lib.ALL_SAMPLES:
            ok, reason = lib.generation_ok(method, map_id, source)
            fam = lib.family_of(map_id, source)
            rows.append({"id": map_id, "source": source, "family": fam, "ok": ok, "reason": reason})
        fail_lists[method] = [r["id"] for r in rows if not r["ok"]]

        for scope, src_filter in [(sc, sc) for sc in lib.SCOPES]:
            sub = [r for r in rows if r["source"] == src_filter]
            fam_table = {}
            for r in sub:
                fam_table.setdefault(r["family"], {"n": 0, "ok": 0, "fail_ids": []})
                fam_table[r["family"]]["n"] += 1
                if r["ok"]:
                    fam_table[r["family"]]["ok"] += 1
                else:
                    fam_table[r["family"]]["fail_ids"].append(r["id"])
            n_ok = sum(1 for r in sub if r["ok"])
            out[scope][method] = {
                "n": len(sub), "ok": n_ok, "rate": n_ok / len(sub) if sub else None,
                "by_family": fam_table,
            }
        n_ok_all = sum(1 for r in rows if r["ok"])
        out["overall"][method] = {
            "n": len(rows), "ok": n_ok_all, "rate": n_ok_all / len(rows),
            "fail_ids": fail_lists[method],
        }
    return out


if __name__ == "__main__":
    result = run()
    lib.save_json(result, os.path.join(lib.PARTIALS, "m1_success.json"))
    for method in lib.METHODS:
        o = result["overall"][method]
        print(f"{method:16s} {o['ok']:3d}/{o['n']:3d} ({o['rate']*100:5.1f}%)  fails={o['fail_ids']}")

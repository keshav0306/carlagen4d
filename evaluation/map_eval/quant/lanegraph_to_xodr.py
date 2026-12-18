#!/usr/bin/env python3
"""Convert a common-schema lane graph into OpenDRIVE, so that ScenarioControl and LCTGen --
which emit no .xodr -- can be put through the same CARLA loadability check as the Tier-B methods.

IMPORTANT CAVEAT, and it bounds what this measures: the conversion is ours, not theirs. A high
loadable_rate here says "their lane geometry was coherent enough that a mechanical polyline->road
conversion produces a file CARLA accepts". It does NOT say their method emits simulator-ready
maps, because the thing CARLA loads was synthesised here. The Tier-B numbers (Ours, ML-SceGen,
OmniTester) test a file the method itself produced, so the two are not interchangeable and must
be reported as separate columns, never merged into one ranking.

Each polyline becomes one <road> whose planView is a chain of straight <line> segments between
consecutive points, carrying a single 3.5 m driving lane. Successor links are emitted only where
they are unambiguous (out-degree 1 into in-degree 1); anything else is left unlinked rather than
inventing a junction, since fabricating connectivity would flatter the source graph.
"""
import argparse, json, math, os, sys

HEADER = """<?xml version="1.0" standalone="yes"?>
<OpenDRIVE>
  <header revMajor="1" revMinor="4" name="{name}" version="1" date="2026-09-21"
          north="{north:.4f}" south="{south:.4f}" east="{east:.4f}" west="{west:.4f}"/>
"""
ROAD = """  <road name="r{rid}" length="{length:.6f}" id="{rid}" junction="-1">
    <link>{link}</link>
    <planView>
{geoms}    </planView>
    <elevationProfile><elevation s="0" a="0" b="0" c="0" d="0"/></elevationProfile>
    <lanes>
      <laneSection s="0">
        <center><lane id="0" type="none" level="false"><roadMark sOffset="0" type="broken" width="0.13"/></lane></center>
        <right>
          <lane id="-1" type="driving" level="false">
            <link/>
            <width sOffset="0" a="3.5" b="0" c="0" d="0"/>
            <roadMark sOffset="0" type="solid" width="0.13"/>
          </lane>
        </right>
      </laneSection>
    </lanes>
  </road>
"""


def convert(graph, name="m"):
    nodes = [n for n in graph.get("nodes", []) if len(n.get("pts", [])) >= 2]
    if not nodes:
        return None, "no polylines with >=2 points"
    nid2rid = {n["nid"]: i + 1 for i, n in enumerate(nodes)}
    outdeg, indeg = {}, {}
    for a, b in graph.get("edges", []):
        outdeg.setdefault(a, []).append(b)
        indeg.setdefault(b, []).append(a)

    xs, ys, roads = [], [], []
    for n in nodes:
        pts = n["pts"]
        segs, s = [], 0.0
        for i in range(len(pts) - 1):
            (x0, y0), (x1, y1) = pts[i], pts[i + 1]
            L = math.hypot(x1 - x0, y1 - y0)
            if L < 1e-6:
                continue
            hdg = math.atan2(y1 - y0, x1 - x0)
            segs.append(f'      <geometry s="{s:.6f}" x="{x0:.6f}" y="{y0:.6f}" '
                        f'hdg="{hdg:.6f}" length="{L:.6f}"><line/></geometry>\n')
            s += L
            xs += [x0, x1]; ys += [y0, y1]
        if not segs or s < 0.5:          # sub-half-metre stubs are noise, not roads
            continue
        link = ""
        succs = outdeg.get(n["nid"], [])
        if len(succs) == 1 and len(indeg.get(succs[0], [])) == 1 and succs[0] in nid2rid:
            link = (f'<successor elementType="road" elementId="{nid2rid[succs[0]]}" '
                    f'contactPoint="start"/>')
        roads.append(ROAD.format(rid=nid2rid[n["nid"]], length=s, geoms="".join(segs), link=link))
    if not roads:
        return None, "no road survived conversion"
    hdr = HEADER.format(name=name, north=max(ys), south=min(ys), east=max(xs), west=min(xs))
    return hdr + "".join(roads) + "</OpenDRIVE>\n", "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["ScenarioControl", "LCTGen"])
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import prompt_set as PS
    ap.add_argument("--outdir", default=os.path.join(PS.EVAL_ROOT, "converted_xodr"))
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import lib, graph_extract as ge

    res = {}
    for meth in a.methods:
        od = os.path.join(a.outdir, meth.lower())
        os.makedirs(od, exist_ok=True)
        stats = {"converted": 0, "no_graph": 0, "convert_failed": 0,
                 "loadable": 0, "load_failed": 0, "reasons": {}}
        for mid, sc in lib.ALL_SAMPLES:
            row = lib.MANIFEST.get((meth, mid, sc))
            if not row or row.get("status") != "ok":
                continue
            try:
                g = ge.extract(meth, mid, sc)
            except Exception as e:
                stats["no_graph"] += 1; stats["reasons"][str(e)[:60]] = 1; continue
            if not g or not g.get("ok", True) or not g.get("nodes"):
                stats["no_graph"] += 1; continue
            xodr, why = convert(g, name=f"{meth}_{mid}")
            if xodr is None:
                stats["convert_failed"] += 1
                stats["reasons"][why] = stats["reasons"].get(why, 0) + 1
                continue
            p = os.path.join(od, f"{mid}.xodr")
            open(p, "w").write(xodr)
            stats["converted"] += 1
            try:
                m = lib.load_xodr_map(p, "t")
                wp = m.generate_waypoints(2.0)
                if wp:
                    stats["loadable"] += 1
                else:
                    stats["load_failed"] += 1
                    stats["reasons"]["loads but 0 waypoints"] = \
                        stats["reasons"].get("loads but 0 waypoints", 0) + 1
            except Exception as e:
                stats["load_failed"] += 1
                k = "carla: " + str(e)[:60]
                stats["reasons"][k] = stats["reasons"].get(k, 0) + 1
        n = stats["converted"]
        stats["loadable_rate_of_converted"] = round(stats["loadable"] / n, 4) if n else None
        res[meth] = stats
        print(f"{meth}: {json.dumps(stats, indent=1)}")
    out = os.path.join(a.outdir, "conversion_report.json")
    os.makedirs(a.outdir, exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()

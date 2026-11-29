#!/usr/bin/env python3
"""raw/*.jsonl + raw/preflight_side_from_r2c2.json -> results_table.md (and printed)."""
import json
import pathlib

RAW = pathlib.Path(__file__).resolve().parent / "raw"
CELLS = [f"r{r}c{c}" for r in (1, 2, 3) for c in (1, 2, 3)]
pre = {(r["object"], r["to"]): r for r in json.load(open(RAW / "preflight_side_from_r2c2.json"))}


def flights(name):
    out = {}
    for line in open(RAW / name):
        r = json.loads(line)
        out[r["job"]["dest"]] = r
    return out


def row(oid, cell, f):
    p = pre.get((oid, cell))
    if cell == "r2c2":
        return f"| {cell} | (start) | | | | | | |"
    pf = "refused: " + p["reason"].replace("IK found no level pose that sets the object down on the target", "no level set-down pose") if not p["feasible"] else \
        f"{p['margin']['margin_mm']:.2f} mm ({p['margin']['limit']})"
    r = f.get(cell)
    if r is None:
        return f"| {cell} | {pf} | not flown | | | | | |"
    if "criteria" not in r:
        return f"| {cell} | {pf} | not flown (planning refused) | | | | | |"
    failed = [k for k, v in r["criteria"].items() if not v]
    verdict = "**all 6 met**" if not failed else "FAILED: " + ", ".join(failed)
    note = "" if not failed else (r["halt"] or "")[:90]
    sd = r["setdown_margin"]["min_deg"] if r.get("setdown_margin") else ""
    return (f"| {cell} | {pf} | {verdict} | {r['error_mm']:.2f} | {r['drag_mm']} | "
            f"{r['grip_force_after_open_n']:.2f} | {sd} | {note} |")


out = []
for oid, name in (("part221_a", "flights_part221_a_from_r2c2.jsonl"), ("part220_a", "flights_part220_a_from_r2c2.jsonl")):
    f = flights(name)
    out += [f"### {oid}: side-on, r2c2 -> each cell, empty board", "",
            "| dest | preflight margin | flight, 6 criteria | err mm | drag mm | grip N after open | set-down min joint margin deg | note |",
            "|---|---|---|---|---|---|---|---|"]
    out += [row(oid, c, f) for c in CELLS]
    out.append("")
out += ["### Supplementary: the other two bins occupied (part221_b / part220_b upright on them)", "",
        "| flown | 6 criteria | err mm | drag mm | other objects moved max mm |", "|---|---|---|---|---|"]
for line in open(RAW / "flights_neighbours.jsonl"):
    r = json.loads(line)
    j = r["job"]
    occ = ", ".join(f"{k}@{v}" for k, v in j["others"].items())
    ok = all(r["criteria"].values())
    out.append(f"| {j['oid']} r2c2 -> {j['dest']} (occupied: {occ}) | {'**all 6 met**' if ok else 'FAILED'} "
               f"| {r['error_mm']} | {r['drag_mm']} | {r['others_moved_max_mm']} |")
text = "\n".join(out) + "\n"
(pathlib.Path(__file__).resolve().parent / "results_table.md").write_text(text)
print(text)

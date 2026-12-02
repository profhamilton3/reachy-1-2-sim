"""python3 -m tools.recovery_scenarios COMMAND ...   (from the repo root)

  list                      the starts each scenario and seed gives
  run   --scenario A1,A2,A3 --seeds 1-5 --out DIR   run them against the live stack

Examples (the stack is up: `scripts/start_sim.sh`, image rebuilt from this branch):

  python3 -m tools.recovery_scenarios list
  python3 -m tools.recovery_scenarios run --scenario A1 --seeds 1-5 --out runs/s213/A1
  python3 -m tools.recovery_scenarios run --scenario A1 --all-starts --out runs/s213/A1all
  python3 -m tools.recovery_scenarios run --scenario A2,A3 --seeds 1-5 --out runs/s213/A23

Every run writes DIR/<scenario>_seed<N>.json; the set writes DIR/summary.json and
DIR/manifest.json.  `--goal present` plans for a wave (PRESENT) instead of REST.
`--mode learning` (#214a) puts the panel session in learning mode: when no
proposal is left the tool takes the override (both confirms) and rates every
outcome by the runner's `RATING_RULE`; the manifest records the promotions in
force at the start and the end.

A run is RECOVERED only when a flown proposal ARRIVED and the simulator reads REST
or PRESENT at the end; otherwise it is STUCK, even if `posture_of` reads REST after
a flight that stopped short.  Each run records the final posture, the last flight's
stop reason, pair and force, and the look's inside / outside counts and shadow
fraction; the summary counts stuck runs with their causes (design note section 8).
"""

import argparse
import json
import os
import sys

from . import starts as S
from .client import DockerSeeder, PanelClient, SimWs
from .runner import Runner
from .summary import manifest, scrub_paths, summarise

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="tools.recovery_scenarios", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    nz = sub.add_parser("noise", help="#248b D3a: the resting-contact noise from the arm's "
                                      "present state (at REST), goals unchanged")
    nz.add_argument("--out", required=True)
    nz.add_argument("--ws", default="ws://127.0.0.1:8765")
    run = sub.add_parser("run")
    run.add_argument("--scenario", default="A1,A2,A3")
    run.add_argument("--seeds", default="1-5")
    run.add_argument("--all-starts", action="store_true",
                     help="A1/A2: run every start once (seed = index, no jitter)")
    run.add_argument("--goal", choices=("rest", "present"), default="rest")
    run.add_argument("--mode", choices=("normal", "learning"), default="normal")
    run.add_argument("--out", required=True)
    run.add_argument("--panel", default="http://127.0.0.1:8080")
    run.add_argument("--ws", default="ws://127.0.0.1:8765")
    run.add_argument("--container", default="reachy-1-2-sim")
    run.add_argument("--sdk-port", type=int, default=50051,
                     help="joints AND cameras are served on this port (default 50051)")
    run.add_argument("--scene", default=os.path.join(REPO, "scenes", "FWDCenterLabSivaPool.yaml"))
    run.add_argument("--noise-probe", action="store_true",
                     help="#248b D3a: hold rollouts (2.0 s, 0.1 s windows) from each start")
    run.add_argument("--object", default="red_cube")
    run.add_argument("--cell", default="r3c2")
    args = ap.parse_args(argv)

    if args.cmd == "list":
        for scen in ("A1", "A2"):
            n = len(S.a1_order() if scen == "A1" else S.a2_order())
            print(scen, "%d starts" % n)
            for seed in range(1, n + 1):
                print("  seed %d: %s" % (seed, json.dumps(S.start_for(scen, seed))))
        print("A3: delta (mm inside the allowance) = 0.05 + 0.1 * ((seed - 1) % 5)")
        return 0

    if args.cmd == "noise":
        from . import noise
        from reachy_ai.motion import rig_routes as R
        os.makedirs(args.out, exist_ok=True)
        out = noise.probe(SimWs(args.ws), list(R.GROSS_JOINTS))
        path = os.path.join(args.out, "REST_noise.json")
        with open(path, "w") as handle:
            json.dump(scrub_paths(out, REPO), handle, indent=1, sort_keys=True)
        print(path, "ok" if out.get("ok") else out.get("error"))
        return 0 if out.get("ok") else 1

    scenarios = [s.strip() for s in args.scenario.split(",") if s.strip()]
    for s in scenarios:
        if s not in S.SCENARIOS:
            ap.error("unknown scenario %r" % s)
    seeds = S.parse_seeds(args.seeds)
    if args.all_starts:
        seeds = list(range(1, len(S.a1_order()) + 1))
    runner = Runner(PanelClient(args.panel), SimWs(args.ws),
                    DockerSeeder(args.container, port=args.sdk_port),
                    scene_path=args.scene, out_dir=args.out, goal=args.goal,
                    object_id=args.object, cell=args.cell, mode=args.mode,
                    noise_probe=args.noise_probe)
    os.makedirs(args.out, exist_ok=True)
    man = manifest(REPO, args.scene, sys.argv, {
        "scenarios": scenarios, "seeds": seeds, "goal": args.goal,
        "all_starts": args.all_starts, "panel": args.panel, "ws": args.ws,
        "container": args.container, "order_seed": S.ORDER_SEED, "mode": args.mode})
    man["promotions_at_start"] = promotions(runner)
    if args.mode == "learning":
        from .runner import RATING_RULE
        man["rating_rule"] = RATING_RULE

    def write_manifest():
        with open(os.path.join(args.out, "manifest.json"), "w") as handle:
            json.dump(scrub_paths(man, REPO), handle, indent=1, sort_keys=True)
    write_manifest()
    records = []
    for scen in scenarios:
        for seed in seeds:
            print("== %s seed %d" % (scen, seed), flush=True)
            try:
                rec = (runner.run_a3(seed) if scen == "A3" else
                       runner.run_joint_start(scen, seed, all_starts=args.all_starts))
            except Exception as exc:                      # noqa: BLE001 - recorded
                rec = {"scenario": scen, "seed": seed, "error": "%s: %s"
                       % (exc.__class__.__name__, exc), "stuck": None}
            print("   ", runner.write(rec), "stuck=%s final=%s" % (
                rec.get("stuck"), rec.get("final_posture")), flush=True)
            records.append(rec)
    man["promotions_at_end"] = promotions(runner)
    write_manifest()
    with open(os.path.join(args.out, "summary.json"), "w") as handle:
        json.dump(scrub_paths(summarise(records), REPO), handle, indent=1, sort_keys=True)
    print(json.dumps(summarise(records), indent=1, sort_keys=True))
    return 0


def promotions(runner) -> dict:
    """The promotion records in force (id and policy version) and every record's
    status, as the panel lists them (design note §5.5: the run manifest)."""
    try:
        code, body = runner.panel.get("/recovery/learning")
    except Exception as exc:                              # noqa: BLE001 - recorded
        return {"error": str(exc)}
    if code >= 400:
        return {"error": body.get("error"), "http": code}
    return {"in_force": body.get("in_force"), "records": body.get("manifest"),
            "policy_version": body.get("policy_version"), "k": body.get("k")}


if __name__ == "__main__":
    sys.exit(main())

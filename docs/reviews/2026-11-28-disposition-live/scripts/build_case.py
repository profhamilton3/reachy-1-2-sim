"""Build a validated disposition request + decision + plan body for one live case.
usage: build_case.py CASE OUT_DIR INSTANCE REQ_FIXTURE DEC_FIXTURE TWIN_RESPONSE_JSON [REFUSAL]"""
import json, sys, copy, pathlib
REPO = pathlib.Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "native_mujoco"))
import disposition_contract as DC
FX = str(REPO / "tests/fixtures/disposition/valid") + "/"
SPEC = "c9194398c3e7d7521b2dcddc2c2a431f44dcfdfed53ad1dbaf18d276951b3a30"
case, out, inst, rf, df, twin_resp = sys.argv[1:7]
refusal = sys.argv[7] if len(sys.argv) > 7 else None
design = "PART" + inst[4:7]
rid = "live-%s" % case
req = json.load(open(FX + "request/" + rf))
req["source"] = "sim"; req["input_source"] = "sim_truth"
req["case"]["instance_id"] = inst; req["case"]["expected_design_id"] = design
req["case"]["case_id"] = "case-live-" + case
req["request_id"] = rid
req["twin"] = json.load(open(twin_resp))["twin"]
dec = json.load(open(FX + "decision/" + df))
dec["request_id"] = rid
dec["policy"]["spec_sha256"] = SPEC
if refusal:
    dec["refusal"] = refusal
r = DC.loads_request(json.dumps(req)); d = DC.loads_decision(json.dumps(dec))
assert d.request_id == r.request_id
json.dump(req, open("%s/%s.request.json" % (out, case), "w"), indent=1, sort_keys=True)
json.dump(dec, open("%s/%s.decision.json" % (out, case), "w"), indent=1, sort_keys=True)
json.dump({"request": req, "decision": dec}, open("%s/%s.plan_body.json" % (out, case), "w"))
print("validated OK:", case, r.case.instance_id, r.twin is not None, d.disposition, d.destination, d.refusal)

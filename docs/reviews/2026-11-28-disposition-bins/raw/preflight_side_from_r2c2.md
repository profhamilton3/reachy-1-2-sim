# Offline feasibility sweep — placement (2026-11-28; #174, side-on #180)

reachy-1-2-sim at `c6b8ab4`.  Preflight only (`crane_place_live.plan_crane_place`): no motion, no simulator.  IK: the host mirror of the simulator's service.  Scene FWDCenterLabSivaPool, the object upright at the origin cell's centre, nothing else on the board.  Reachable cells: the 9 without the `no-right-arm` tag.

## part220_a

Feasible: **7 of 8** ordered pairs.  r2c2→r1c1, r2c2→r1c2, r2c2→r1c3, r2c2→r2c1, r2c2→r2c3, r2c2→r3c2, r2c2→r3c3

| from → to | feasible | grasp used | margin mm (side-on / crane) | refused at | stage | reason |
|---|---|---|---|---|---|---|
| r2c2 → r1c1 | **yes** | side-on | 0.96 (pad_route) |  |  |  |
| r2c2 → r1c2 | **yes** | side-on | 0.96 (pad_route) |  |  |  |
| r2c2 → r1c3 | **yes** | side-on | 0.00 (joints) |  |  |  |
| r2c2 → r2c1 | **yes** | side-on | 0.96 (pad_route) |  |  |  |
| r2c2 → r2c3 | **yes** | side-on | 0.96 (pad_route) |  |  |  |
| r2c2 → r3c1 | no |  |  | destination | destination | IK found no level pose that sets the object down on the target |
| r2c2 → r3c2 | **yes** | side-on | 0.96 (pad_route) |  |  |  |
| r2c2 → r3c3 | **yes** | side-on | 0.96 (pad_route) |  |  |  |

Refusals by reason:

- 1 × destination / destination: IK found no level pose that sets the object down on the target

## part221_a

Feasible: **7 of 8** ordered pairs.  r2c2→r1c1, r2c2→r1c2, r2c2→r1c3, r2c2→r2c1, r2c2→r2c3, r2c2→r3c2, r2c2→r3c3

| from → to | feasible | grasp used | margin mm (side-on / crane) | refused at | stage | reason |
|---|---|---|---|---|---|---|
| r2c2 → r1c1 | **yes** | side-on | 0.96 (pad_route) |  |  |  |
| r2c2 → r1c2 | **yes** | side-on | 0.96 (pad_route) |  |  |  |
| r2c2 → r1c3 | **yes** | side-on | 0.00 (joints) |  |  |  |
| r2c2 → r2c1 | **yes** | side-on | 0.96 (pad_route) |  |  |  |
| r2c2 → r2c3 | **yes** | side-on | 0.96 (pad_route) |  |  |  |
| r2c2 → r3c1 | no |  |  | destination | destination | IK found no level pose that sets the object down on the target |
| r2c2 → r3c2 | **yes** | side-on | 0.96 (pad_route) |  |  |  |
| r2c2 → r3c3 | **yes** | side-on | 0.96 (pad_route) |  |  |  |

Refusals by reason:

- 1 × destination / destination: IK found no level pose that sets the object down on the target


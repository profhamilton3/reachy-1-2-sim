### part221_a: side-on, r2c2 -> each cell, empty board

| dest | preflight margin | flight, 6 criteria | err mm | drag mm | grip N after open | set-down min joint margin deg | note |
|---|---|---|---|---|---|---|---|
| r1c1 | 0.96 mm (pad_route) | **all 6 met** | 0.91 | 1.12 | 0.00 | 10.295 |  |
| r1c2 | 0.96 mm (pad_route) | **all 6 met** | 1.08 | 1.16 | 0.00 | 15.211 |  |
| r1c3 | 0.00 mm (joints) | **all 6 met** | 1.39 | 0.45 | 0.00 | 5.136 |  |
| r2c1 | 0.96 mm (pad_route) | **all 6 met** | 0.85 | 0.97 | 0.00 | 16.151 |  |
| r2c2 | (start) | | | | | | |
| r2c3 | 0.96 mm (pad_route) | FAILED: placed_on_target, clean_placement, clean_withdrawal, returned_to_present | 154.22 | 0.99 | 0.60 | 25.526 | the grip did not let go: 0.6 N still on part221_a with the hand open to -46 deg (the plan' |
| r3c1 | refused: no level set-down pose | not flown (planning refused) | | | | | |
| r3c2 | 0.96 mm (pad_route) | FAILED: clean_placement, clean_withdrawal, returned_to_present | 0.52 | 0.88 | 0.69 | 22.978 | the grip did not let go: 0.7 N still on part221_a with the hand open to -46 deg (the plan' |
| r3c3 | 0.96 mm (pad_route) | FAILED: clean_placement, clean_withdrawal, returned_to_present | 1.01 | 0.98 | 0.65 | 22.759 | the grip did not let go: 0.6 N still on part221_a with the hand open to -46 deg (the plan' |

### part220_a: side-on, r2c2 -> each cell, empty board

| dest | preflight margin | flight, 6 criteria | err mm | drag mm | grip N after open | set-down min joint margin deg | note |
|---|---|---|---|---|---|---|---|
| r1c1 | 0.96 mm (pad_route) | FAILED: clean_placement, clean_withdrawal, returned_to_present | 0.70 | 0.9 | 0.54 | 10.181 | the grip did not let go: 0.5 N still on part220_a with the hand open to -44 deg (the plan' |
| r1c2 | 0.96 mm (pad_route) | **all 6 met** | 0.04 | 0.9 | 0.00 | 11.463 |  |
| r1c3 | 0.00 mm (joints) | FAILED: placed_on_target, retained_height, slip_within_resolution | 217.57 | 1.39 | 0.00 | 33.535 | object did not follow the lift: hand up 2 cm, object up 0.9 mm |
| r2c1 | 0.96 mm (pad_route) | **all 6 met** | 0.71 | 0.92 | 0.00 | 16.764 |  |
| r2c2 | (start) | | | | | | |
| r2c3 | 0.96 mm (pad_route) | **all 6 met** | 0.40 | 0.77 | 0.00 | 15.917 |  |
| r3c1 | refused: no level set-down pose | not flown (planning refused) | | | | | |
| r3c2 | 0.96 mm (pad_route) | FAILED: clean_placement, clean_withdrawal, returned_to_present | 0.68 | 0.96 | 0.55 | 23.173 | the grip did not let go: 0.6 N still on part220_a with the hand open to -44 deg (the plan' |
| r3c3 | 0.96 mm (pad_route) | FAILED: clean_placement, clean_withdrawal, returned_to_present | 0.85 | 0.77 | 0.52 | 22.844 | the grip did not let go: 0.5 N still on part220_a with the hand open to -44 deg (the plan' |

### Supplementary: the other two bins occupied (part221_b / part220_b upright on them)

| flown | 6 criteria | err mm | drag mm | other objects moved max mm |
|---|---|---|---|---|
| part221_a r2c2 -> r1c1 (occupied: part221_b@r1c2, part220_b@r2c1) | **all 6 met** | 1.37 | 1.13 | 0.0002 |
| part221_a r2c2 -> r1c2 (occupied: part221_b@r1c1, part220_b@r2c1) | **all 6 met** | 1.08 | 1.16 | 0.0002 |
| part221_a r2c2 -> r2c1 (occupied: part221_b@r1c1, part220_b@r1c2) | **all 6 met** | 0.85 | 0.97 | 0.0004 |
| part220_a r2c2 -> r2c1 (occupied: part221_b@r1c1, part220_b@r1c2) | **all 6 met** | 0.71 | 0.92 | 0.0004 |

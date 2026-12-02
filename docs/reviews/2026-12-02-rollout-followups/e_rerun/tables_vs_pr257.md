# #248b E1-E4 live runs against this PR before them (learning mode)

### learning mode

| | PR #257 before E1-E4 | with E1-E4 |
|---|---|---|
| **A1** recovered | 5/5 | 5/5 |
| A1: by a proposal | 3 | 3 |
| A1: by the override | 2 | 2 |
| A1: flights flown | 5 | 5 |
| A1: stopped in flight | 0 | 0 |
| A1: refused before they moved | 0 | 0 |
| A1: override flights | 2 | 2 |
| A1: extra override flights (beyond the first of a run) | 0 | 0 |
| A1: proposals offered with a predicted flight stop | 0 | 0 |
| A1: returns to the card | 0 | 0 |
| A1: refused by `rollout_start_contact` | 25 | 25 |
| A1: refused by `rollout_new_contact` | 0 | 0 |
| A1: refused by `rollout_object_moved` | 0 | 0 |
| A1: refused by `rollout_incomplete` | 0 | 0 |
| A1: refused by `rollout_flight_stop` | 32 | 32 |
| **A2** recovered | 5/5 | 5/5 |
| A2: by a proposal | 3 | 3 |
| A2: by the override | 2 | 2 |
| A2: flights flown | 5 | 5 |
| A2: stopped in flight | 0 | 0 |
| A2: refused before they moved | 0 | 0 |
| A2: override flights | 2 | 2 |
| A2: extra override flights (beyond the first of a run) | 0 | 0 |
| A2: proposals offered with a predicted flight stop | 0 | 0 |
| A2: returns to the card | 0 | 0 |
| A2: refused by `rollout_start_contact` | 14 | 14 |
| A2: refused by `rollout_new_contact` | 0 | 0 |
| A2: refused by `rollout_object_moved` | 0 | 0 |
| A2: refused by `rollout_incomplete` | 0 | 0 |
| A2: refused by `rollout_flight_stop` | 14 | 14 |
| **A3** recovered | 5/5 | 5/5 |
| A3: by a proposal | 0 | 0 |
| A3: by the override | 5 | 5 |
| A3: flights flown | 12 | 5 |
| A3: stopped in flight | 7 | 0 |
| A3: refused before they moved | 0 | 0 |
| A3: override flights | 12 | 5 |
| A3: extra override flights (beyond the first of a run) | 7 | 0 |
| A3: proposals offered with a predicted flight stop | 0 | 0 |
| A3: returns to the card | 0 | 0 |
| A3: refused by `rollout_start_contact` | 0 | 0 |
| A3: refused by `rollout_new_contact` | 0 | 0 |
| A3: refused by `rollout_object_moved` | 0 | 0 |
| A3: refused by `rollout_incomplete` | 0 | 0 |
| A3: refused by `rollout_flight_stop` | 0 | 0 |
| A3: cube moved per override flight (mm) | [11.2, 0.0, 26.9, 11.1, 27.4, 11.1, 0.0, 26.3, 10.5, 27.1, 10.5, 27.3] | [29.1, 31.1, 30.6, 31.0, 31.2] |
| A3: runs with the board disturbed | 5 | 5 |
| A3: override flights whose card showed the board warning | 0 | 0 |
| A3: runs whose card showed the board warning | 0 | 0 |

| run | PR #257 before E1-E4 | with E1-E4 |
|---|---|---|
| A1 s1 | recovered by override; 1 flight(s), 0 stopped, 0 refused before moving; cube [0.0] mm | recovered by override; 1 flight(s), 0 stopped, 0 refused before moving; cube [0.0] mm |
| A1 s2 | recovered by retreat; 1 flight(s), 0 stopped, 0 refused before moving | recovered by retreat; 1 flight(s), 0 stopped, 0 refused before moving |
| A1 s3 | recovered by retreat; 1 flight(s), 0 stopped, 0 refused before moving | recovered by retreat; 1 flight(s), 0 stopped, 0 refused before moving |
| A1 s4 | recovered by reseat; 1 flight(s), 0 stopped, 0 refused before moving | recovered by reseat; 1 flight(s), 0 stopped, 0 refused before moving |
| A1 s5 | recovered by override; 1 flight(s), 0 stopped, 0 refused before moving; cube [0.0] mm | recovered by override; 1 flight(s), 0 stopped, 0 refused before moving; cube [0.0] mm |
| A2 s1 | recovered by retreat; 1 flight(s), 0 stopped, 0 refused before moving | recovered by retreat; 1 flight(s), 0 stopped, 0 refused before moving |
| A2 s2 | recovered by override; 1 flight(s), 0 stopped, 0 refused before moving; cube [0.0] mm | recovered by override; 1 flight(s), 0 stopped, 0 refused before moving; cube [0.0] mm |
| A2 s3 | recovered by retreat; 1 flight(s), 0 stopped, 0 refused before moving | recovered by retreat; 1 flight(s), 0 stopped, 0 refused before moving |
| A2 s4 | recovered by retreat; 1 flight(s), 0 stopped, 0 refused before moving | recovered by retreat; 1 flight(s), 0 stopped, 0 refused before moving |
| A2 s5 | recovered by override; 1 flight(s), 0 stopped, 0 refused before moving; cube [0.0] mm | recovered by override; 1 flight(s), 0 stopped, 0 refused before moving; cube [0.0] mm |
| A3 s1 | recovered by override; 3 flight(s), 2 stopped, 0 refused before moving; cube [11.2, 0.0, 26.9] mm | recovered by override; 1 flight(s), 0 stopped, 0 refused before moving; cube [29.1] mm |
| A3 s2 | recovered by override; 2 flight(s), 1 stopped, 0 refused before moving; cube [11.1, 27.4] mm | recovered by override; 1 flight(s), 0 stopped, 0 refused before moving; cube [31.1] mm |
| A3 s3 | recovered by override; 3 flight(s), 2 stopped, 0 refused before moving; cube [11.1, 0.0, 26.3] mm | recovered by override; 1 flight(s), 0 stopped, 0 refused before moving; cube [30.6] mm |
| A3 s4 | recovered by override; 2 flight(s), 1 stopped, 0 refused before moving; cube [10.5, 27.1] mm | recovered by override; 1 flight(s), 0 stopped, 0 refused before moving; cube [31.0] mm |
| A3 s5 | recovered by override; 2 flight(s), 1 stopped, 0 refused before moving; cube [10.5, 27.3] mm | recovered by override; 1 flight(s), 0 stopped, 0 refused before moving; cube [31.2] mm |

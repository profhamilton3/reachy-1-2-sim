# #248b live runs against #254

### normal mode

| | #254 | this branch |
|---|---|---|
| **A1** recovered | 3/5 | 3/5 |
| A1: by a proposal | 3 | 3 |
| A1: by the override | 0 | 0 |
| A1: flights flown | 4 | 3 |
| A1: stopped in flight | 1 | 0 |
| A1: refused before they moved | 0 | 0 |
| A1: override flights | 0 | 0 |
| A1: extra override flights (beyond the first of a run) | 0 | 0 |
| A1: proposals offered with a predicted flight stop | 8 | 0 |
| A1: returns to the card | 0 | 0 |
| A1: refused by `rollout_start_contact` | 25 | 25 |
| A1: refused by `rollout_new_contact` | 1 | 0 |
| A1: refused by `rollout_object_moved` | 0 | 0 |
| A1: refused by `rollout_incomplete` | 0 | 0 |
| A1: refused by `rollout_flight_stop` | 0 | 32 |
| **A2** recovered | 3/5 | 3/5 |
| A2: by a proposal | 3 | 3 |
| A2: by the override | 0 | 0 |
| A2: flights flown | 3 | 3 |
| A2: stopped in flight | 0 | 0 |
| A2: refused before they moved | 0 | 0 |
| A2: override flights | 0 | 0 |
| A2: extra override flights (beyond the first of a run) | 0 | 0 |
| A2: proposals offered with a predicted flight stop | 0 | 0 |
| A2: returns to the card | 0 | 0 |
| A2: refused by `rollout_start_contact` | 14 | 14 |
| A2: refused by `rollout_new_contact` | 0 | 0 |
| A2: refused by `rollout_object_moved` | 0 | 0 |
| A2: refused by `rollout_incomplete` | 0 | 0 |
| A2: refused by `rollout_flight_stop` | 0 | 14 |
| **A3** recovered | 0/5 | 0/5 |
| A3: by a proposal | 0 | 0 |
| A3: by the override | 0 | 0 |
| A3: flights flown | 0 | 0 |
| A3: stopped in flight | 0 | 0 |
| A3: refused before they moved | 0 | 0 |
| A3: override flights | 0 | 0 |
| A3: extra override flights (beyond the first of a run) | 0 | 0 |
| A3: proposals offered with a predicted flight stop | 0 | 0 |
| A3: returns to the card | 0 | 0 |
| A3: refused by `rollout_start_contact` | 0 | 0 |
| A3: refused by `rollout_new_contact` | 0 | 0 |
| A3: refused by `rollout_object_moved` | 0 | 0 |
| A3: refused by `rollout_incomplete` | 0 | 0 |
| A3: refused by `rollout_flight_stop` | 0 | 0 |
| A3: cube moved per override flight (mm) | [] | [] |
| A3: runs with the board disturbed | 0 | 0 |

| run | #254 | this branch |
|---|---|---|
| A1 s1 | STUCK; 0 flight(s), 0 stopped, 0 refused before moving | STUCK; 0 flight(s), 0 stopped, 0 refused before moving |
| A1 s2 | recovered by retreat; 1 flight(s), 0 stopped, 0 refused before moving | recovered by retreat; 1 flight(s), 0 stopped, 0 refused before moving |
| A1 s3 | recovered by retreat; 1 flight(s), 0 stopped, 0 refused before moving | recovered by retreat; 1 flight(s), 0 stopped, 0 refused before moving |
| A1 s4 | recovered by reseat; 1 flight(s), 0 stopped, 0 refused before moving | recovered by reseat; 1 flight(s), 0 stopped, 0 refused before moving |
| A1 s5 | STUCK; 1 flight(s), 1 stopped, 0 refused before moving | STUCK; 0 flight(s), 0 stopped, 0 refused before moving |
| A2 s1 | recovered by retreat; 1 flight(s), 0 stopped, 0 refused before moving | recovered by retreat; 1 flight(s), 0 stopped, 0 refused before moving |
| A2 s2 | STUCK; 0 flight(s), 0 stopped, 0 refused before moving | STUCK; 0 flight(s), 0 stopped, 0 refused before moving |
| A2 s3 | recovered by retreat; 1 flight(s), 0 stopped, 0 refused before moving | recovered by retreat; 1 flight(s), 0 stopped, 0 refused before moving |
| A2 s4 | recovered by retreat; 1 flight(s), 0 stopped, 0 refused before moving | recovered by retreat; 1 flight(s), 0 stopped, 0 refused before moving |
| A2 s5 | STUCK; 0 flight(s), 0 stopped, 0 refused before moving | STUCK; 0 flight(s), 0 stopped, 0 refused before moving |
| A3 s1 | STUCK; 0 flight(s), 0 stopped, 0 refused before moving | STUCK; 0 flight(s), 0 stopped, 0 refused before moving |
| A3 s2 | STUCK; 0 flight(s), 0 stopped, 0 refused before moving | STUCK; 0 flight(s), 0 stopped, 0 refused before moving |
| A3 s3 | STUCK; 0 flight(s), 0 stopped, 0 refused before moving | STUCK; 0 flight(s), 0 stopped, 0 refused before moving |
| A3 s4 | STUCK; 0 flight(s), 0 stopped, 0 refused before moving | STUCK; 0 flight(s), 0 stopped, 0 refused before moving |
| A3 s5 | STUCK; 0 flight(s), 0 stopped, 0 refused before moving | STUCK; 0 flight(s), 0 stopped, 0 refused before moving |

### learning mode

| | #254 | this branch |
|---|---|---|
| **A1** recovered | 5/5 | 5/5 |
| A1: by a proposal | 3 | 3 |
| A1: by the override | 2 | 2 |
| A1: flights flown | 6 | 5 |
| A1: stopped in flight | 1 | 0 |
| A1: refused before they moved | 0 | 0 |
| A1: override flights | 2 | 2 |
| A1: extra override flights (beyond the first of a run) | 0 | 0 |
| A1: proposals offered with a predicted flight stop | 8 | 0 |
| A1: returns to the card | 0 | 0 |
| A1: refused by `rollout_start_contact` | 25 | 25 |
| A1: refused by `rollout_new_contact` | 1 | 0 |
| A1: refused by `rollout_object_moved` | 0 | 0 |
| A1: refused by `rollout_incomplete` | 0 | 0 |
| A1: refused by `rollout_flight_stop` | 0 | 32 |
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
| A2: refused by `rollout_flight_stop` | 0 | 14 |
| **A3** recovered | 5/5 | 5/5 |
| A3: by a proposal | 0 | 0 |
| A3: by the override | 5 | 5 |
| A3: flights flown | 15 | 12 |
| A3: stopped in flight | 10 | 7 |
| A3: refused before they moved | 0 | 0 |
| A3: override flights | 15 | 12 |
| A3: extra override flights (beyond the first of a run) | 10 | 7 |
| A3: proposals offered with a predicted flight stop | 0 | 0 |
| A3: returns to the card | 0 | 0 |
| A3: refused by `rollout_start_contact` | 0 | 0 |
| A3: refused by `rollout_new_contact` | 0 | 0 |
| A3: refused by `rollout_object_moved` | 0 | 0 |
| A3: refused by `rollout_incomplete` | 0 | 0 |
| A3: refused by `rollout_flight_stop` | 0 | 0 |
| A3: cube moved per override flight (mm) | [11.3, 0.0, 27.0, 10.8, 4.0, 15.7, 10.3, 4.0, 16.7, 11.6, 3.9, 16.3, 8.0, 4.0, 15.9] | [11.2, 0.0, 26.9, 11.1, 27.4, 11.1, 0.0, 26.3, 10.5, 27.1, 10.5, 27.3] |
| A3: runs with the board disturbed | 1 | 5 |

| run | #254 | this branch |
|---|---|---|
| A1 s1 | recovered by override; 1 flight(s), 0 stopped, 0 refused before moving; cube [0.0] mm | recovered by override; 1 flight(s), 0 stopped, 0 refused before moving; cube [0.0] mm |
| A1 s2 | recovered by retreat; 1 flight(s), 0 stopped, 0 refused before moving | recovered by retreat; 1 flight(s), 0 stopped, 0 refused before moving |
| A1 s3 | recovered by retreat; 1 flight(s), 0 stopped, 0 refused before moving | recovered by retreat; 1 flight(s), 0 stopped, 0 refused before moving |
| A1 s4 | recovered by reseat; 1 flight(s), 0 stopped, 0 refused before moving | recovered by reseat; 1 flight(s), 0 stopped, 0 refused before moving |
| A1 s5 | recovered by override; 2 flight(s), 1 stopped, 0 refused before moving; cube [0.0] mm | recovered by override; 1 flight(s), 0 stopped, 0 refused before moving; cube [0.0] mm |
| A2 s1 | recovered by retreat; 1 flight(s), 0 stopped, 0 refused before moving | recovered by retreat; 1 flight(s), 0 stopped, 0 refused before moving |
| A2 s2 | recovered by override; 1 flight(s), 0 stopped, 0 refused before moving; cube [0.0] mm | recovered by override; 1 flight(s), 0 stopped, 0 refused before moving; cube [0.0] mm |
| A2 s3 | recovered by retreat; 1 flight(s), 0 stopped, 0 refused before moving | recovered by retreat; 1 flight(s), 0 stopped, 0 refused before moving |
| A2 s4 | recovered by retreat; 1 flight(s), 0 stopped, 0 refused before moving | recovered by retreat; 1 flight(s), 0 stopped, 0 refused before moving |
| A2 s5 | recovered by override; 1 flight(s), 0 stopped, 0 refused before moving; cube [0.0] mm | recovered by override; 1 flight(s), 0 stopped, 0 refused before moving; cube [0.0] mm |
| A3 s1 | recovered by override; 3 flight(s), 2 stopped, 0 refused before moving; cube [11.3, 0.0, 27.0] mm | recovered by override; 3 flight(s), 2 stopped, 0 refused before moving; cube [11.2, 0.0, 26.9] mm |
| A3 s2 | recovered by override; 3 flight(s), 2 stopped, 0 refused before moving; cube [10.8, 4.0, 15.7] mm | recovered by override; 2 flight(s), 1 stopped, 0 refused before moving; cube [11.1, 27.4] mm |
| A3 s3 | recovered by override; 3 flight(s), 2 stopped, 0 refused before moving; cube [10.3, 4.0, 16.7] mm | recovered by override; 3 flight(s), 2 stopped, 0 refused before moving; cube [11.1, 0.0, 26.3] mm |
| A3 s4 | recovered by override; 3 flight(s), 2 stopped, 0 refused before moving; cube [11.6, 3.9, 16.3] mm | recovered by override; 2 flight(s), 1 stopped, 0 refused before moving; cube [10.5, 27.1] mm |
| A3 s5 | recovered by override; 3 flight(s), 2 stopped, 0 refused before moving; cube [8.0, 4.0, 15.9] mm | recovered by override; 2 flight(s), 1 stopped, 0 refused before moving; cube [10.5, 27.3] mm |

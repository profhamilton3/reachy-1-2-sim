# Live vs offline release at r1c1 (#236), 2026-11-29

**Question.** Live, PART221 r2c2 -> r1c1 was set down and then refused at the release:

> the grip did not let go: 0.5 N still on part221_a with the hand open to -46 deg

The offline flight of the same pair let go at -40 deg and met all six criteria. Where do the two diverge?

**Answer.** The live path follows the same physics and the same commands as offline. **There is no live-path bug.** After set-down, the thumb rests on the part with a small steady force. The thumb is the jaw that does not move when the hand opens. That force sits at the 0.5 N release threshold, so sub-millimetre differences in the set-down decide whether the release passes. It is a property of the sim hand geometry (#210), so per the owner's rule this stops here: nothing was tuned, and the release threshold (`CraneSpec.release_force_n` = 0.5 N) is unchanged.

## Runs compared

| run | where | release | files |
|---|---|---|---|
| offline flight | `tools.place_sweep.fly`, unchanged, recorded at 25 Hz with grip force and pad contacts (`scripts/fly_recorded.py`) | let go at -40 deg, all 6 criteria | `windows/offline.json` |
| live, arm64 image | native MuJoCo + `reachy-1-2-sim` linux/arm64, native recorder on (`../2026-11-29-arm64-image/live/`) | **let go at -40 deg, placed** | `windows/live_arm64_success.json` |
| live, amd64 image | the same, with the pre-#235 image `amd64-cfa5806` under Rosetta (`live_amd64/`) | **refused, 0.6 N at -46 deg** | `windows/live_amd64_fail.json` |

- Both live runs used the disposition consumer (PART221-A accept -> r1c1), the same code (`main` after #234) and the scene `FWDCenterLabSivaPool`.
- The two #234 live failures (`../2026-11-28-arm-planning-timing/live/`) match the amd64 run.
- `scripts/release_window.py` cuts the closing and release windows out of a recording (`states.jsonl` and `commands.jsonl`) or out of an offline flight.

## Step by step

1. **Physics step rate and real-time factor.**
   - Both live runs: 500 steps per wall second, real-time factor 1.000, states at 50 Hz (`physics` in the window files).
   - Offline: steps are taken per simulated `sleep`, so each `sleep` gets exactly its duration in sim time. Live has no time deficit either.
2. **Closing command sequence.**
   - Both live runs: 20 gripper targets in 0.8 s (25 Hz `smooth_move`), from -46.5 deg to the planned close of -19.0 deg. This is the same ramp the offline code issues.
   - The **closing outcome differs between live and offline, but not between the two live runs:**

     | at closing + 2 s | part yaw | gripper | squeeze |
     |---|---|---|---|
     | offline | -1.3 deg | -26.8 deg | 97.6 N |
     | live arm64 | +6.0 deg | -25.7 deg | 72.8 N |
     | live amd64 | +6.9 deg | -25.3 deg | 72.1 N |

     PART221 is a 16-sided ring, so the yaw changes the width across the jaw and the squeeze.
   - This divergence is real, but it does not decide the release. Live runs that both closed this way split into one pass and one fail. Offline, which closed the other way, fails at 3 of 8 PART221 destinations (item 5).
3. **Release command sequence and timing: identical in both live runs** (`side_by_side_release.txt`).
   - The hand opens to the absolute target of -40 deg; the measured angle reaches -40.0 deg about 1.0 s after the squeeze ends.
   - Then the check waits up to 1.0 s for 0.2 s of readings at or under 0.5 N. If none come, it opens 5 deg further, up to -46.5 deg.
4. **Gripper force read-back over time.** Once the hand is at -40 deg, the force settles to a **steady** value:

   | run | steady force from 0.9 s | outcome |
   |---|---|---|
   | live arm64 | 0.50 N | read as let go after 0.2 s; then the hand backs off and the force goes to 0 |
   | live amd64 | 0.63-0.65 N at -40 deg; 0.63 N at -45 deg; 0.61-0.62 N at -46.5 deg | refused |
   | offline | flickers 0.11-0.73 N | one 0.2 s stretch under 0.5 N, so let go after 0.56 s |

   In the window from 0.2 s to 4 s, readings were over 0.5 N in 154 of 190 samples on amd64, 39 of 190 on arm64 and 4 of 95 offline.
5. **Part and pad contacts.**
   - In all three runs the remaining force is the **thumb pad (`r_thumb_col`) on part221_a**. The finger is clear.
   - Offline reproduction (`pad_contacts_live_end_state.txt`, `scripts/pad_contacts.py`): pose the offline world from the live end state of the #234 run (`19_truth_after.json`, hand at -46.5 deg).
     - **Holding the live commanded set-down pose:** the thumb stays on the part at 0.53-0.58 N, the live value. The arm settles to exactly the live measured joints.
     - **Holding the measured pose:** the contact relaxes to 0 N within 0.5 s.

     So the resting force is the arm holding its commanded set-down pose with the fixed thumb against the part.
   - The set-down states of the two live runs differ by tenths of a millimetre and a degree: part z 0.7751 vs 0.7754 m, yaw 43.9 vs 44.3 deg.
   - **The same refusal happens offline:** 6 of the 18 offline bin-sweep flights stop with "did not let go: 0.5-0.7 N" (`offline_sweep_releases.txt`):
     - PART221 to r2c3, r3c2 and r3c3;
     - PART220 to r1c1 (the 0.537 N of #227), r3c2 and r3c3.

     The flights that pass waited 0.2-0.92 s for a dip under the threshold.

## Conclusion

The divergence is not timing, command order or a missing settle. Each run draws a sample from one marginal state: the thumb resting on the part at about 0.5 N, the threshold. This depends on the hand geometry. Opening moves only the finger, and the side-on set-down leaves the thumb loaded against the part. That belongs with #210 (hand geometry) and #227 (grasp follow-ups).

Options for the owner, none taken here:
- change the hand model (#210);
- move the thumb off the part before or as part of the release check (a release-sequence change);
- or redefine what "let go" means for the fixed jaw.

Each of these changes either the hand or a threshold's meaning, so none is a live-path fix.

## Not done

- No tuning, no threshold change, no code change.
- The arm64 live success (`../2026-11-29-arm64-image/`) passed at 0.50 N. Read it as a marginal pass, not as a fix.

Host paths are replaced with `<repo>`, `<home>` and `<scratch>`. The full recordings (~200 MB each) are not committed; the window files hold the analysed slices.

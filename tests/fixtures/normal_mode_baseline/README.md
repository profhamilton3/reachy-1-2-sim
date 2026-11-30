# Normal-mode baseline (acceptance N3)

`baseline_59940e7.json` is the commanded joint stream of every ability the
motion worker flies today, recorded offline against a stub SDK, from `main` at
**`59940e7`** (PR #225), with head follow off.  Design note
`docs/design/recovery-and-learning.md` §8, N3: in `normal` mode, everything that
is not a recovery gives the same refusals and the same commanded joint streams
as this file.

What is in it, per ability: every `goto` (the joint-to-degrees pairs in dict
order, the duration in seconds, the interpolation mode) and every direct
`goal_position` write, in order; for the abilities run through
`motion_worker.run_ability`, the phase names emitted and the result's status,
flown list and postures; the final pose.  The refusals ("my arm is not at a
posture I have a measured route out of", "there is no measured way ...") are in
it with their full text.  The stub's joints converge instantly except in the
two `*_lagging` runs, where they close 60% of the gap per call, so the routes'
re-stream passes run.

`tests/unit/test_normal_mode_regression.py` records the same streams from the
code under test and compares.  A difference is a change to what the arm is
told to do (or to what it refuses) and needs a reason in the PR; it is not
refreshed to make the test pass.

## How it was made

```
git worktree add <scratch>/wt 59940e7
cp tests/unit/normal_mode_recorder.py <scratch>/wt/tests/unit/
cd <scratch>/wt
python3 tests/unit/normal_mode_recorder.py > baseline_59940e7.json
git worktree remove --force <scratch>/wt
```

`normal_mode_recorder.py` runs UNCHANGED against `59940e7` (it imports only
modules that exist there and uses no head-follow code).  The same recorder run
on `f07dc1b` (`main` with #215 merged, head follow off) gives a byte-identical
file.  Python 3.14, numpy 2.3.5, scipy 1.17.1; the streams are constants from
`rig_routes` and the IK of `tests/unit/host_ik_arm.py` for the pointing run, to
6 decimals.

## Regenerating

Only deliberately, from a commit whose change to the motion is intended and
reviewed: run the recorder on that commit and replace the file in the same PR,
naming the commit in this README.

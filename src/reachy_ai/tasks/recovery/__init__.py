"""Recovery: the REST re-seat, the checked retreat, the look and the records
(#213, design note docs/design/recovery-and-learning.md, stage A: the offline,
pure core).  Stage B wires it to the live server, the motion worker and the
panel.

Nothing in this package imports the SDK or opens a socket.  Inputs are passed
in (measured joints, live object poses, a planner or scene, injected callables
for motion); outputs are plain dataclasses and dicts that serialise to JSON.
"""

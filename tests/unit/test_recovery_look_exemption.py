"""#213, owner decision 2026-11-30: the look's ROBOT-SHADOW EXEMPTION (bound a) and the
decision around it (`look.look_exemption` / `look_decision_from_summary`).

A point is exempt when it is unseen at every pose taken, hidden at one or more, and
every hider recorded for it is one of the robot's own bodies.  Hidden by the board,
the table or a part at any pose, or never hidden (out of frame at every pose), it
still refuses.  The exempt count over the sampled swept points must be at most
`LOOK_ROBOT_SHADOW_MAX_FRACTION`.  Python 3.8 compatible.
"""

import os
import sys

import pytest

_HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(_HERE, "../../src"))

from reachy_ai.tasks import recovery_defaults as D  # noqa: E402
from reachy_ai.tasks.recovery import look as L  # noqa: E402

N = 1000
MAXF = D.LOOK_ROBOT_SHADOW_MAX_FRACTION


def graded(n=N, seen=(), hiders=None, poses=1):
    """``poses`` pose records over ``n`` points: ``seen`` the indices seen (at the
    first pose), ``hiders`` {index: class or [class per pose]} for the unseen."""
    hiders = hiders or {}
    out = []
    for k in range(poses):
        recs = []
        for i in range(n):
            h = hiders.get(i)
            if isinstance(h, (list, tuple)):
                h = h[k]
            recs.append({"name": L.point_name(i), "seen": i in seen, "hider": h,
                         "hider_body": ("torso" if h == "robot" else None)})
        out.append(recs)
    return out


def decide(g, n=N, poses=1, unframeable=0, max_fraction=MAXF):
    return L.look_decision_from_summary(n, poses, unframeable, 0, g,
                                        robot_shadow_max_fraction=max_fraction)


def shadow(k, n=N, **kw):
    """The first ``k`` points hidden by the robot, the rest seen."""
    return graded(n, seen=set(range(k, n)), hiders={i: "robot" for i in range(k)}, **kw)


class TestBoundA:
    def test_the_bound_is_two_percent(self):
        assert MAXF == 0.02

    def test_at_the_bound_it_proceeds(self):
        d = decide(shadow(int(MAXF * N)))
        assert d.action == L.PROCEED and len(d.exempt) == 20
        assert d.shadow_fraction == pytest.approx(0.02) and d.refused_by == ""

    def test_just_under_it_proceeds(self):
        d = decide(shadow(19))
        assert d.action == L.PROCEED and d.shadow_fraction == pytest.approx(0.019)

    def test_just_over_it_refuses_by_bound_a(self):
        d = decide(shadow(21))
        assert d.action == L.REFUSE and d.refused_by == "bound_a"
        assert len(d.exempt) == 21 and d.shadow_fraction == pytest.approx(0.021)
        assert "2.10 %" in d.reason and "2.00 %" in d.reason

    def test_the_denominator_is_every_sampled_point(self):
        """Seen points count in the denominator, not only the unseen."""
        d = decide(shadow(21, n=2000), n=2000)
        assert d.action == L.PROCEED and d.shadow_fraction == pytest.approx(21 / 2000.0)

    def test_the_bound_is_read_when_called(self, monkeypatch):
        monkeypatch.setattr(D, "LOOK_ROBOT_SHADOW_MAX_FRACTION", 0.005)
        assert L.look_exemption(N, 1, 0, shadow(10)).action == L.REFUSE
        monkeypatch.setattr(D, "LOOK_ROBOT_SHADOW_MAX_FRACTION", 0.05)
        assert L.look_exemption(N, 1, 0, shadow(40)).action == L.PROCEED

    def test_nothing_unseen_is_not_an_exemption(self):
        d = decide(graded(seen=set(range(N))))
        assert d.action == L.PROCEED and d.exempt == () and d.shadow_fraction == 0.0

    def test_the_decision_dict_carries_the_figures(self):
        out = decide(shadow(21)).to_dict()
        assert out["exempt"] == 21 and out["refused_by"] == "bound_a"
        assert out["shadow_fraction"] == pytest.approx(0.021) and out["shadow_max_fraction"] == MAXF


class TestWhatIsExempt:
    def test_a_point_hidden_by_the_board_still_refuses(self):
        g = graded(seen=set(range(1, N)), hiders={0: "board"})
        d = decide(g)
        assert d.action == L.REFUSE and d.refused_by == "coverage"
        assert d.blocked_by_environment == (0,) and d.exempt == ()

    @pytest.mark.parametrize("cls", ["board", "part"])
    def test_one_environment_pose_makes_the_point_not_exempt(self, cls):
        """Robot at one pose, the board or a part at another: not robot-only."""
        g = graded(seen=set(range(1, N)), hiders={0: ["robot", cls]}, poses=2)
        d = decide(g, poses=2)
        assert d.action == L.REFUSE and d.blocked_by_environment == (0,)

    def test_a_part_hidden_point_refuses(self):
        d = decide(graded(seen=set(range(1, N)), hiders={0: "part"}))
        assert d.action == L.REFUSE and len(d.blocked_by_environment) == 1

    def test_a_point_out_of_frame_at_every_pose_still_refuses(self):
        d = decide(graded(seen=set(range(1, N)), hiders={}))
        assert d.action == L.REFUSE and d.refused_by == "coverage"
        assert d.out_of_frame == (0,) and d.exempt == ()

    def test_a_point_no_pose_can_frame_refuses_before_any_look(self):
        d = decide([], unframeable=3, poses=0)
        assert d.action == L.REFUSE and d.refused_by == "coverage"

    def test_robot_hidden_at_one_pose_and_out_of_frame_at_another_is_exempt(self):
        g = graded(seen=set(range(1, N)), hiders={0: ["robot", None]}, poses=2)
        d = decide(g, poses=2)
        assert d.action == L.PROCEED and d.exempt == (0,)

    def test_a_point_seen_at_any_pose_is_not_exempt(self):
        first = graded(seen=set(range(1, N)), hiders={0: "robot"})[0]
        second = graded(seen=set(range(N)))[0]
        d = decide([first, second], poses=2)
        assert d.action == L.PROCEED and d.exempt == () and d.unseen == ()

    def test_one_non_exempt_point_among_exempt_ones_refuses_the_candidate(self):
        g = graded(seen=set(range(5, N)),
                   hiders={0: "robot", 1: "robot", 2: "robot", 3: "robot", 4: "board"})
        d = decide(g)
        assert d.action == L.REFUSE and len(d.exempt) == 4 and d.blocked_by_environment == (4,)

    def test_without_the_bound_the_rule_is_the_strict_one(self):
        d = L.look_decision_from_summary(N, 1, 0, 0, shadow(5))
        assert d.action == L.REFUSE and d.exempt == () and d.refused_by == "coverage"

    def test_a_server_that_names_no_hider_cannot_exempt_anything(self):
        """Old capability: records carry no hider, so every unseen point reads as
        out of frame and the candidate refuses as before."""
        g = [[{"name": L.point_name(i), "seen": i >= 5} for i in range(N)]]
        d = decide(g)
        assert d.action == L.REFUSE and d.out_of_frame == tuple(range(5))

    def test_poses_left_means_next_pose_not_an_exemption(self):
        d = decide(shadow(5), poses=3)
        assert d.action == L.NEXT_POSE and d.next_pose == 1


class TestHiderOf:
    @pytest.mark.parametrize("left,right,out", [
        (None, None, None), ("robot", None, "robot"), (None, "robot", "robot"),
        ("robot", "robot", "robot"), ("robot", "board", "board"),
        ("part", "robot", "part"), ("board", "part", "part")])
    def test_a_non_robot_hider_in_either_eye_wins(self, left, right, out):
        assert L.hider_of(left, right) == out

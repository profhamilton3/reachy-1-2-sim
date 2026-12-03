"""What Reachy can be asked to do, and how a typed request maps onto it (#61).

Before this module, ability knowledge was spread across three literals and a
function: `_VERBS` in the parser, `task_type="pick_place"` hard-coded in
`_propose()`, and `SimulatorExecutor.available()` refusing anything else.
Nothing anywhere stated what the robot can do — the answer was implied by
whichever branch happened to run, which is why "wave" answered "I did not
understand that" rather than "I cannot do that yet".

This is the single place that answers "can you do X".  The browser must not
carry a second copy of the alias list: a page that offers an ability the server
has never heard of is worse than one that offers nothing.

MATCHING IS FULL-INTENT
-----------------------
Patterns are `fullmatch`ed against the normalised command, not searched for
inside it.  That is the difference between reading "wave" as a request and
reading it out of "don't wave" or "I waved earlier".  A substring test here
would repeat #58 one layer up, where the consequence is a moving arm rather
than a wrong object.

Negation is then checked explicitly on top, because a pattern permissive enough
to be useful is permissive enough to be fooled, and the failure is silent.

COMPOUNDS ARE REFUSED, NOT SPLIT
--------------------------------
"wave and then stow" is two requests.  Executing the first half of something
the operator confirmed as a pair is worse than refusing both: the arm ends up
somewhere they did not ask for and did not agree to.

RESET MEANS STOW
----------------
The operator has said so.  Bare "reset" is the stow route, and never the
simulator's `reset` — that would discard their objects and the simulation
clock.  "Reset the simulation" is a different request and is explained as one,
not caught by the stow alias because it contains the word.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

#: Slot names.  Shared with the planner so a clarification and the answer that
#: fills it agree on what was asked (#59).
SLOT_CELL = "which_cell"
SLOT_OBJECT = "which_object"
SLOT_ARM = "which_arm"
SLOT_POSTURE = "which_posture"

#: The arm the validated corridor was measured for.  Everything in
#: `notebooks/tlh_motion-routine.ipynb` is right-arm geometry through a rig
#: that is not symmetric, so the left arm is a question, not a mirror.
DEFAULT_ARM = "right"

#: `REST` is the hand resting on the board's right margin.  It used to be one
#: of two "rest"s eleven waypoints apart, the other being `HOME` in the rail
#: pocket.  In the October layout there is no pocket to be in, and HOME IS
#: REST (#192, owner decision 2026-10-17): "stow", "store" and "put your arm
#: away" all end there.  `POSTURE_HOME` is kept as a name and is the same
#: posture.
POSTURE_REST = "rest"
POSTURE_HOME = POSTURE_REST


@dataclass(frozen=True)
class Ability:
    """One thing Reachy can be asked to do.

    `route` names the motion this ability flies, and is deliberately not the
    name of a function that already exists: two motions can both be fairly
    called "go home", and binding an ability to one by its name is how they
    get confused.
    """

    name: str
    summary: str
    patterns: Tuple[str, ...]
    #: Slots this ability accepts.  A slot listed here may still be unfilled,
    #: which is a question to ask rather than a value to invent.
    slots: Tuple[str, ...] = ()
    #: Whether planning it needs to read the board at all.  A greeting does
    #: not, which is what lets it work with the simulator disconnected (#62).
    needs_scene: bool = True
    needs_motion: bool = True
    arm_specific: bool = True
    route: str = ""
    route_version: int = 1
    #: Parameter names this ability knows how to apply, and therefore the only
    #: ones a retrieved recipe may vary (#90).  EMPTY EVERYWHERE TODAY: the
    #: routes are fixed sequences of measured waypoints, so "the search found
    #: a better segment duration" means nothing until something can act on it.
    #: A recipe varying anything not listed here is refused rather than
    #: applied by hope.
    tunable: Tuple[str, ...] = ()
    start_postures: Tuple[str, ...] = ()
    end_posture: str = ""
    requires_confirmation: bool = True

    @property
    def moves_arm(self) -> bool:
        """Whether a job of this ability moves the arm or the gripper, and so
        gets a head follower (#269).  Derived, so a new arm or gripper ability
        is followed with no list to update: it is a planned move
        (`needs_motion`) of an arm (`arm_specific`).  A head-only look_at, a
        greeting and a refusal are not."""
        return bool(self.needs_motion and self.arm_specific)

    def compiled(self) -> List[re.Pattern]:
        return [re.compile(p) for p in self.patterns]


# Politeness and filler the operator types without meaning anything by it.
_POLITE = r"(?:please\s+|can you\s+|could you\s+|reachy[,\s]+)*"
_TRAIL = r"(?:\s+please)?"
_ARM = r"(?:(?P<arm>left|right)\s+)?"
_YOUR = r"(?:your\s+|the\s+)?"

REGISTRY: Dict[str, Ability] = {}


def _register(ability: Ability) -> Ability:
    REGISTRY[ability.name] = ability
    return ability


_register(Ability(
    name="greet",
    summary="say hello",
    patterns=(
        rf"{_POLITE}(?:hello|hi|hey|good morning|good afternoon|good evening)"
        rf"(?:\s+reachy)?{_TRAIL}",
    ),
    needs_scene=False,
    needs_motion=False,
    arm_specific=False,
    requires_confirmation=False,
))

_register(Ability(
    name="rest_forearm",
    summary="rest the arm on the table, on the board's right margin",
    patterns=(
        # The posture is named explicitly, so there is nothing to ask about.
        rf"{_POLITE}(?:place|put|lay|rest|set)\s+{_YOUR}{_ARM}(?:forearm|arm|hand)"
        rf"\s+(?:down\s+)?(?:on|onto)\s+(?:the\s+)?(?:table|tabletop|board|desk)"
        rf"{_TRAIL}",
        rf"{_POLITE}rest\s+{_YOUR}{_ARM}(?:forearm)\s*{_TRAIL}",
    ),
    slots=(SLOT_ARM,),
    # October layout (#192): REST is reached from PRESENT, and is where the
    # arm is stored, so this and `stow_arm` are the same motion asked two ways.
    route="LOWER_TO_REST",
    route_version=3,      # 2: SWING_1 moved (#74); 3: the October REST (#192)
    start_postures=("present",),
    end_posture=POSTURE_REST,
))

_register(Ability(
    name="stow_arm",
    summary="put the arm away: rest it on the board's right margin",
    patterns=(
        rf"{_POLITE}(?:store|stow|put away)\s+{_YOUR}{_ARM}arm{_TRAIL}",
        rf"{_POLITE}put\s+{_YOUR}{_ARM}arm\s+(?:away|back){_TRAIL}",
        rf"{_POLITE}(?:stow|store)\s*{_TRAIL}",
        rf"{_POLITE}(?:go|return|move)\s+(?:back\s+)?(?:to\s+)?"
        rf"(?:the\s+)?(?:default|home|start(?:ing)?)\s*"
        rf"(?:position|pose|posture)?{_TRAIL}",
        rf"{_POLITE}reset\s+{_YOUR}{_ARM}arm{_TRAIL}",
        rf"{_POLITE}reset{_TRAIL}",
    ),
    slots=(SLOT_ARM,),
    route="LOWER_TO_REST",
    route_version=3,      # 2: SWING_1 moved (#74); 3: HOME is REST (#192)
    end_posture=POSTURE_HOME,
))

_register(Ability(
    name="wave",
    summary="wave, and finish with the arm raised",
    patterns=(
        rf"{_POLITE}wave(?:\s+{_YOUR}{_ARM}(?:hand|arm))?"
        rf"(?:\s+(?:at|to)\s+me)?{_TRAIL}",
        rf"{_POLITE}say\s+(?:hello|hi)\s+with\s+{_YOUR}{_ARM}(?:hand|arm){_TRAIL}",
    ),
    slots=(SLOT_ARM,),
    route="WAVE",
    route_version=2,      # 2: re-flown at the October mount (#192)
    start_postures=("present",),
    end_posture="present",
))

_register(Ability(
    name="point_cell",
    summary="hover the gripper over a grid cell",
    patterns=(
        rf"{_POLITE}point\s+(?:to|at)\s+(?:the\s+)?(?P<cell>r[1-9]c[1-9])"
        rf"(?:\s+cell)?{_TRAIL}",
        rf"{_POLITE}point\s+(?:to|at)\s+(?:a|the|some)?\s*"
        rf"(?:grid\s+)?(?:cell|square)(?:\s+(?P<cell2>r[1-9]c[1-9]))?{_TRAIL}",
    ),
    slots=(SLOT_CELL, SLOT_ARM),
    route="POINT",
    route_version=2,      # 2: re-flown at the October mount (#192)
    start_postures=("present",),
    # It hovers, holds, and comes back to the raised pose — which is said
    # out loud, the way the wave's endpoint is.  The hover is not a posture
    # anything has a measured route out of, so an arm left there would refuse
    # every request afterwards.
    end_posture="present",
))

_register(Ability(
    name="point_object",
    summary="hover the gripper above an object (never for \"look at\": that is look_at)",
    patterns=(
        rf"{_POLITE}point\s+(?:to|at)\s+(?:the\s+)?(?P<object>.+?){_TRAIL}",
    ),
    slots=(SLOT_OBJECT, SLOT_ARM),
    route="POINT",
    route_version=2,      # 2: re-flown at the October mount (#192)
    start_postures=("present",),
    # It hovers, holds, and comes back to the raised pose — which is said
    # out loud, the way the wave's endpoint is.  The hover is not a posture
    # anything has a measured route out of, so an arm left there would refuse
    # every request afterwards.
    end_posture="present",
))

_register(Ability(
    name="lift_object",
    summary=("pick up an object, hold it about 5 cm up, and put it back, "
             "side-on or with the crane, whichever plans with the larger margin "
             "(evaluated in simulation for the red cube, the pool boxes and the "
             "pool cylinders on every cell but r3c1; anything else is planned and "
             "checked first, and refused if a check fails)"),
    patterns=(
        rf"{_POLITE}(?:pick\s+up|lift(?:\s+up)?)\s+(?:the\s+)?(?P<object>.+?)"
        rf"\s+and\s+(?:put|set|place)\s+it\s+(?:back(?:\s+down)?|down(?:\s+again)?)"
        rf"{_TRAIL}",
        rf"{_POLITE}lift\s+(?:up\s+)?(?:the\s+)?(?P<object>.+?){_TRAIL}",
    ),
    slots=(SLOT_OBJECT, SLOT_ARM),
    # The elevated, jaws-down grasp of #55 (tasks/crane_pick_live) or the
    # side-on grasp of #180 (tasks/side_grasp_live), whichever passes every
    # check with the larger margin: planned and checked before the arm moves,
    # aligned from the MEASURED hand, and put back where it was picked from.
    # It starts and ends at the raised pose, like the point abilities.
    route="CRANE_LIFT",
    start_postures=("present",),
    end_posture="present",
))

_register(Ability(
    name="place_on_cell",
    summary=("pick an object up and set it down on another grid cell, "
             "side-on or with the crane, whichever plans with the larger margin "
             "(evaluated in simulation for the red cube, the pool boxes and the "
             "pool cylinders between the cells other than r3c1; anything else is "
             "planned and checked first, and refused if a check fails)"),
    patterns=(
        # "pick and place X at Y" and "move X to Y" (#174, owner decision):
        # the placement, with the cell it goes to.
        rf"{_POLITE}pick\s+and\s+place\s+(?:the\s+)?(?P<object>.+?)\s+"
        rf"(?:at|on|onto|in|into|to)\s+(?:the\s+)?(?:cell\s+)?(?P<cell>r[1-9]c[1-9])"
        rf"(?:\s+cell)?{_TRAIL}",
        rf"{_POLITE}move\s+(?:the\s+)?(?P<object>.+?)\s+(?:to|onto|on|into)\s+"
        rf"(?:the\s+)?(?:cell\s+)?(?P<cell>r[1-9]c[1-9])(?:\s+cell)?{_TRAIL}",
    ),
    slots=(SLOT_OBJECT, SLOT_CELL, SLOT_ARM),
    # The crane pick of #55 at the placement's attitude (tasks/crane_place_live)
    # or the side-on pick of #180 (tasks/side_grasp_live), whichever has the
    # larger margin; a checked carry with the object in the hand, a measured
    # set-down on the cell and #173's withdrawal.  Starts and ends at the
    # raised pose.
    route="CRANE_PLACE",
    start_postures=("present",),
    end_posture="present",
))

#: HEAD-ONLY LOOK (#268, owner decision 2026-12-03).  The head turns to a grid
#: cell, an object or destination, or the whole board; the arm and the gripper
#: do not move (`arm_specific=False`, so no head follower: it is a job of its
#: own).  It is a planned move with the usual plan card and Confirm
#: (`needs_motion`, `requires_confirmation`).  "look at" is this ability and no
#: other: it is never a hover over the thing (`point_cell`, `point_object`).
#: The target is one phrase in the object slot ("r3c1", "NSF-BLK90-H", "board");
#: the planner decides which of the three it is.
SLOT_LOOK_BOARD_WORDS = ("board", "the board", "grid", "the grid")
_register(Ability(
    name="look_at",
    summary=("turn the head to look at a grid cell, an object or the board "
             "(the head only; the arm and gripper do not move)"),
    patterns=(
        rf"{_POLITE}(?:look|gaze|face|turn\s+(?:your\s+)?head)\s+"
        rf"(?:at|to|toward|towards)\s+(?:the\s+)?(?:cell\s+)?(?P<object>.+?){_TRAIL}",
    ),
    slots=(SLOT_OBJECT,),
    arm_specific=False,
    route="HEAD_LOOK",
))

#: Order matters: `point_cell` must be tried before `point_object`, whose
#: pattern deliberately accepts anything after "point to".  Registry order is
#: insertion order, which is the order above.
_ORDER: Tuple[str, ...] = tuple(REGISTRY)


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------

#: The one typo worth normalising by name.  The operator makes it; the brief
#: names it.  A general spell-corrector here would quietly turn near-misses
#: into confident matches, which is the opposite of what this module is for.
_TYPOS = {"foream": "forearm", "forarm": "forearm", "gripepr": "gripper"}

#: Joint angles and joint names, in any of the forms an operator or a model
#: might write them.
#:
#: IT LIVES HERE BECAUSE TWO CALLERS MUST REFUSE THE SAME THING.  The planner
#: refuses them from the operator; the language adapter refuses them from the
#: model's output, on the same path and by the same rule (#92).  Two regexes
#: would be two definitions of what counts as a joint angle, and the one that
#: drifted would be the one a model's output went through.
#:
#: No leading `\b` before the joint names: they begin with `l_`/`r_` and an
#: underscore is a word character, so a boundary there would never match the
#: very names this is meant to catch.  Same for the plural in "degrees".
#: `rad`/`deg` keep their own boundary so "radius" and "degrade" do not trip it.
JOINT_RE = re.compile(
    r"\b(joints?|radians?|rad\b|degrees?|deg\b|"
    r"[lr]_(shoulder|elbow|forearm|wrist|arm|gripper)|"
    r"neck_(roll|pitch|yaw))",
    re.I,
)

#: A command opening with one of these is not a request to do the thing it
#: names.  `fullmatch` already rejects most of them; this catches a pattern
#: permissive enough to be fooled, where the failure would be a moving arm.
#:
#: TESTED AFTER THE POLITENESS IS STRIPPED.  Anchored at `^` against the raw
#: command it fires on "don't wave" and not on "please don't wave" — and the
#: second is the one an operator actually types.  That gap let a negated
#: request fall through `match` as merely unrecognised, which is how it
#: reached the language adapter (#92), which quite reasonably read it as a
#: request to wave.
_NEGATION_RE = re.compile(
    r"^(?:do\s+not|don't|dont|never|no|not|stop|cancel|abort|"
    r"you\s+(?:should|must)\s+not|avoid)\b"
)

#: The politeness and filler that may precede a negation.  Matched as a
#: prefix, so "reachy, could you not wave" is stripped to "not wave".
#: NOT BUILT FROM `_POLITE`.  That one is a `*` group, so it matches the empty
#: string — and an alternation with an empty branch inside a `+` matches empty
#: at position 0 and stops, stripping nothing at all.  The branches are spelled
#: out here so every one of them consumes something.
_COURTESY_RE = re.compile(
    r"^(?:please\s+|can\s+you\s+|could\s+you\s+|would\s+you\s+|"
    r"will\s+you\s+|reachy[,\s]+|"
    r"i\s+(?:would\s+like\s+you\s+to\s+|want\s+you\s+to\s+))+"
)


def _without_courtesy(norm: str) -> str:
    return _COURTESY_RE.sub("", norm, count=1).strip()

#: Conjunctions that join two requests.  Ordered longest-first so "and then"
#: is not split as "and" leaving a dangling "then".
_JOINERS = (r"\s+and\s+then\s+", r"\s+and\s+also\s+", r"\s*;\s*",
            r"\s+and\s+afterwards\s+", r"\s+and\s+after\s+that\s+",
            r"\s+afterwards\s+", r"\s+followed\s+by\s+",
            r"\s+then\s+", r"\s+after\s+that\s+", r"\s+and\s+")
_JOINER_RE = re.compile("|".join(_JOINERS))

#: "Reset the simulation" is a different operation from the operator's "reset".
#: Matched explicitly so the stow alias cannot catch it by containing the word.
_SIM_RESET_RE = re.compile(
    rf"{_POLITE}(?:reset|restart|reload|clear)\s+(?:the\s+)?"
    rf"(?:sim|simulation|simulator|world|scene|board|environment|everything)"
    rf"{_TRAIL}"
)

#: "Rest your arm" with no destination.  Colloquially either posture.
_AMBIGUOUS_REST_RE = re.compile(
    rf"{_POLITE}(?:"
    rf"(?:rest|relax|lower|settle)(?:\s+{_YOUR}{_ARM}(?:arm|forearm|hand))?"
    rf"|(?:go|return|move)\s+(?:back\s+)?to\s+(?:the\s+)?rest"
    rf"(?:\s+(?:position|pose|posture))?"
    rf")\s*{_TRAIL}"
)

#: Verbs the pick-and-place parser owns.  Used only to decide whether a
#: fragment of a compound is a command at all.
_PICK_PLACE_VERBS = ("put", "move", "place", "drop", "sort")


@dataclass
class AbilityMatch:
    """A recognised request, with whatever the phrasing already decided."""

    name: str
    ability: Optional[Ability]
    #: Slot values the text supplied.  A slot the ability accepts but the text
    #: did not fill is simply absent — never a placeholder.
    slots: Dict[str, str] = field(default_factory=dict)
    arm: str = DEFAULT_ARM
    #: True when the operator named an arm rather than leaving it to default.
    arm_was_named: bool = False
    #: Set when the phrasing names two abilities equally well.  `name` is then
    #: empty: choosing one would be inventing an answer the operator did not
    #: give.  Nothing is ambiguous since HOME became REST (#192).
    ambiguous_between: Tuple[str, ...] = ()


class AbilityRefusal(Exception):
    """A request that was understood well enough to be turned down."""

    def __init__(self, message: str, reason: str) -> None:
        super().__init__(message)
        self.message = message
        self.reason = reason      # "negated" | "compound" | "sim_reset"


def normalise(text: str) -> str:
    """Lowercase, collapse whitespace, drop trailing punctuation, fix the typo."""
    norm = re.sub(r"\s+", " ", text.strip().lower()).rstrip(".!?")
    words = [_TYPOS.get(w, w) for w in norm.split(" ")]
    return " ".join(words)


def fragments(text: str) -> List[str]:
    """The pieces a command splits into on a conjunction.

    Exposed because the language adapter needs a CONSERVATIVE compound test of
    its own: `match`'s version requires two fragments that already look like
    commands, which is exactly the judgement the adapter exists because the
    registry cannot always make.  "wave and afterwards store the arm" split
    into a fragment the registry recognises and one it does not, so no compound
    refusal was raised and half of it was proposed.
    """
    return [p.strip() for p in _JOINER_RE.split(normalise(text)) if p and p.strip()]


def _looks_like_a_command(fragment: str) -> bool:
    if not fragment:
        return False
    if _match_one(fragment) is not None:
        return True
    return fragment.split(" ", 1)[0] in _PICK_PLACE_VERBS


def _match_one(norm: str) -> Optional[AbilityMatch]:
    """Try every ability against the whole command.  First win, in order."""
    for name in _ORDER:
        ability = REGISTRY[name]
        for pattern in ability.compiled():
            m = pattern.fullmatch(norm)
            if m is None:
                continue
            groups = {k: v for k, v in (m.groupdict() or {}).items()
                      if v is not None}
            slots: Dict[str, str] = {}
            cell = groups.get("cell") or groups.get("cell2")
            if cell:
                slots[SLOT_CELL] = cell
            if groups.get("object"):
                slots[SLOT_OBJECT] = groups["object"].strip()
            arm = groups.get("arm") or DEFAULT_ARM
            return AbilityMatch(name=name, ability=ability, slots=slots,
                                arm=arm, arm_was_named=bool(groups.get("arm")))
    return None


def match(text: str) -> Optional[AbilityMatch]:
    """Recognise a request, or None if no ability claims it.

    Raises AbilityRefusal for a request that IS understood and must not run:
    a negated one, a compound one, or a simulator reset wearing the stow
    alias's clothes.  Those are different from "not understood", and the
    operator gets a different answer for each.
    """
    norm = normalise(text)
    if not norm:
        return None

    if _NEGATION_RE.match(norm) or _NEGATION_RE.match(_without_courtesy(norm)):
        raise AbilityRefusal(
            "That reads as telling me not to do something. Ask me for what "
            "you do want and I will do that instead.",
            "negated",
        )

    if _SIM_RESET_RE.fullmatch(norm):
        raise AbilityRefusal(
            "Resetting the simulation is a different operation from resetting "
            "my arm, and it would discard the objects on the board and the "
            "simulation clock. I will not do it from here. If you meant my "
            "arm, say \"reset your arm\" and I will stow it.",
            "sim_reset",
        )

    direct = _match_one(norm)
    if direct is not None:
        return direct

    if _AMBIGUOUS_REST_RE.fullmatch(norm):
        # "Rest" used to mean either of two postures eleven waypoints apart,
        # and the panel asked which.  In the October layout HOME IS REST
        # (#192): there is one place to rest, and it is where the arm is
        # stored, so this is `stow_arm` and there is nothing to ask.
        m = re.match(rf"^{_POLITE}\w+\s+{_YOUR}{_ARM}", norm)
        arm = (m.groupdict().get("arm") if m else None) or DEFAULT_ARM
        return AbilityMatch(name="stow_arm", ability=REGISTRY["stow_arm"],
                            arm=arm,
                            arm_was_named=bool(m and m.groupdict().get("arm")))

    parts = [p.strip() for p in _JOINER_RE.split(norm) if p and p.strip()]
    if len(parts) > 1 and sum(_looks_like_a_command(p) for p in parts) > 1:
        raise AbilityRefusal(
            "That is more than one request. Ask me for one thing at a time — "
            "I will not do half of something you asked for as a pair.",
            "compound",
        )
    return None


def describe_all() -> List[Dict[str, object]]:
    """What this server can be asked to do.  The browser reads this, not a
    copy of the alias list kept in JavaScript."""
    return [
        {
            "name": a.name,
            "summary": a.summary,
            "slots": list(a.slots),
            "needs_scene": a.needs_scene,
            "needs_motion": a.needs_motion,
            "route": a.route,
            "end_posture": a.end_posture,
        }
        for a in REGISTRY.values()
    ]

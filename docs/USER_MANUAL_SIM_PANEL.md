# Sim command panel — user manual

For the person at the computer running the simulator (a lab operator), not a developer. It explains each part of the
command panel at <http://localhost:8080>: what it shows, what it does, when it is disabled or refuses, and what it
records. It follows the page from top to bottom.

Every statement was taken from the code at commit `1a6eaca` (`web/camera_server.py`, which holds the page,
`web/panel_recovery_page.py`, `panel_abilities.py`, `panel_planner.py`, `panel_language.py`, `panel_executor.py`,
`panel_head_follow.py`, `tasks.py`, `SivaLabLauncher.sh`, `docker-compose.yml`), not from other documents. Where the code
and an existing document disagree, the code wins and the disagreement is listed in chapter 11.

**About the pictures.** Figures marked *screenshot* are real captures of the panel running in the simulator, with
numbered badges added for this manual. Figures marked *wireframe* are drawn by hand, because that state cannot be
reached without moving the arm (which the capture run does not do) or without spending money on the AI. A wireframe
shows layout and the words the code produces; it is not a capture. The pictures are made by
`scripts/docs/capture_manual_screens.py` (chapter 12).

> **Known issues (current, 2026-12-03)**
>
> - **"Look at the board" ends at the neck's pitch stop.** The head turns as far down as the neck allows and stops
>   there, so the view may not be centred on the board. (Issue #273.)

---

## 1. What the panel is

The panel turns what you type into a **plan**, shows you the plan, and moves the simulated arm **only after you press
Confirm**. It can do a handful of things (chapter 5). It runs against the simulator; it is not the robot's interface.

You always see, in this order: the two camera views and a status line; **THE BOARD** and **SCENE CONTROL**; the
**TALK TO REACHY** box; and, when it applies, the **RECOVER THE ARM** card.

### 1.1 Starting and stopping

```sh
~/reachy-1-2-sim/SivaLabLauncher.sh          # start the simulator and the panel
~/reachy-1-2-sim/SivaLabLauncher.sh -KILL    # stop them
```

| Address | What |
|---|---|
| <http://localhost:8080> | This panel (camera service) |
| <http://localhost:6080> | RViz |
| <http://localhost:8888> | Jupyter |

The launcher starts the physics server on :8765, then the container with `REACHY_PANEL_EXECUTOR=1` (the arm can be
flown) and `REACHY_PANEL_LANGUAGE=1` (the natural-language mode is *requested*; it needs a key, section 6.4).

### 1.2 What "live execution" means

The badge in the **TALK TO REACHY** header says whether pressing Confirm can move the arm:

- `live execution · … · board live`: the executor is on and the simulator link is up. **Confirm moves the simulated
  arm.**
- `planning only · …`: nothing can move. Confirm records the plan and says so. (Started without
  `REACHY_PANEL_EXECUTOR=1`, or the executor cannot run the plan.)

---

## 2. The camera views and the status line

![Figure 1 (screenshot). The top of the page.](manual_images/sim_panel/01_overview.png)

*Figure 1 — screenshot.*

| # | Name as shown | What it shows | Disabled or refused when | What it records |
|---|---|---|---|---|
| 1 | **Reachy 1.2 — Live Stereo View** | The page title | — | — |
| 2 | **LEFT CAMERA** image | The simulated left camera, as a live MJPEG stream (`/stream/left`) | If the stream drops the image stops updating; the status line says why | Nothing |
| 3 | **RIGHT CAMERA** image | Same for the right camera (`/stream/right`) | Same | Nothing |
| 4 | Status line | `backend: <name>` (red `(stale)` if frames stopped arriving), `frames N ms old`, `seq L / R` (frame counters), `sim link: connected` (green) or `down` (red) | `Connecting…` before the first reply | Nothing |

The status line is refreshed every second. `backend` is the *last claimed source* and `frames … old` is the actual
freshness: a dead writer leaves `backend` reading what it last was, so trust the frame age for "are the frames live".

---

## 3. THE BOARD

![Figure 2 (screenshot). THE BOARD and SCENE CONTROL.](manual_images/sim_panel/02_board_scene_control.png)

*Figure 2 — screenshot.*

| # | Name as shown | What it shows | What it does | When it refuses |
|---|---|---|---|---|
| 1 | **THE BOARD** grid | Nine cells, laid out as the camera sees them: row 3 (farthest) at the top, column 1 (the robot's left) on the left. Each cell shows its name (`r2c2`), its distance from the robot in metres, and the object standing on it | **Click a cell** to place the object selected in **SCENE CONTROL** on it | The simulator refuses an occupied cell (the log shows `X <reason>`). A cell drawn dim was measured unreachable for the right arm: clicking it places the object anyway and logs `! <cell> is unreachable - placing anyway` |

Placing an object moves an *object* in the simulation. It does not move the arm.

---

## 4. SCENE CONTROL

| # | Name as shown | What it does | When it is disabled or refuses | What it records |
|---|---|---|---|---|
| 2 | **object** list | The objects that can be placed in this scene (40 in the Siva pool scene, starting with `NSF-BLK70`) | Empty if the scene could not be read (the log shows `scene: <error>`) | — |
| 3 | **recall** | Returns the selected object to the pool (off the board) | `not connected` if the sim link is down | The log line |
| 4 | **yaw** list | The turn, in degrees (0, 15, 30, 45, 90), used when you click a cell | — | — |
| 5 | **clear board** | Recalls every placeable object | `not connected` if the sim link is down | The log |
| 6 | **sim** address box and **connect** | The simulator's WebSocket (default `ws://<this host>:8765`, here `ws://localhost:8765`); **connect** (re)connects | `cannot reach <url> - is the native sim running?` if it is not up | The log |
| 7 | Log box | The last 60 lines: `connected - protocol …`, `OK <object> -> <cell> step N`, `X <error>`, `disconnected` | — | The page only; it is not saved |

The panel answers the simulator's heartbeat automatically; if you see `disconnected`, press **connect**.

---

## 5. TALK TO REACHY

![Figure 3 (screenshot). The command box, after "hello".](manual_images/sim_panel/03_command_box.png)

*Figure 3 — screenshot.*

| # | Name as shown | What it shows / does | Disabled or refused when | What it records |
|---|---|---|---|---|
| 1 | Mode badge | `planning only` or `live execution`, then the source of the wording (`scene data`), then `board live` or `board unseen`. Hover for the scene revision, or the reason the board is unseen | Refreshed every second. When the board is unseen the panel will not say what is on it | — |
| 2 | **head follows arm: on / off / off (forced)** | The head-follow switch (chapter 8) | Disabled off the simulator and while a motion runs | The server keeps the value |
| 3 | Conversation | The transcript: `You:` and `Reachy:` turns. The server owns it; the page redraws from it | — | The server's task, for 30 minutes of idleness (`expired` after that) |
| 4 | The text box | Type a command or the answer to a question. **Enter** sends; **Shift+Enter** is a new line | Limit 2,000 characters (`That message is too long`) | — |
| 5 | **Send** | Sends the text | Disabled while a plan is being made (`planning`) or a request is in flight. `Type a command first.` if empty | The task |
| 6 | Status line under the box | `Working…`, the task's detail (green after a confirmed plan, red after a failure), or `Lost contact with the task server. Retrying…` | — | — |

One task is active at a time. While a plan is being made or the arm is moving you cannot send a second command.

### 5.1 The built-in commands

The panel recognises these without any AI. A phrase must match the **whole** request: "wave" is a request; "don't wave"
and "I waved earlier" are not. Politeness is ignored (`please`, `can you`, `could you`, `Reachy,`). Matching is
case-insensitive and ignores a final full stop, `!` or `?`.

| What you want | Example phrasings | What happens |
|---|---|---|
| Say hello | `hello`, `hi Reachy`, `good morning` | A reply that says what the panel can do. No plan, no confirm, and it works with the simulator disconnected |
| Put the arm away | `stow your arm`, `put your arm away`, `go to the home position`, `reset your arm`, `reset`, `store`; also `rest your arm`, `relax` | Plan: rest the arm on the board's right margin (the arm's REST). Home *is* rest |
| Rest the forearm on the table | `put your forearm on the table`, `rest your forearm`, `lay your hand on the board` | Same motion, asked a second way |
| Wave | `wave`, `wave at me`, `wave your right hand`, `say hello with your hand` | Plan: wave and finish with the arm raised |
| Point at a cell | `point to r2c2`, `point at the r2c2 cell` | Plan: hover the gripper over that cell, hold, come back to the raised pose |
| Point at a cell, not named | `point to a cell`, `point at a square` | A question: **Which cell should I point to?** with a button for each cell |
| Point at an object | `point to the soda can` | Plan: hover the gripper above the object. The object must be on the board |
| Look at something | `look at r3c1`, `look at <object>` (an object or destination in the scene, hyphenated ids included), `look at the board` | Plan card and Confirm, like any plan. The **head only** turns: the arm and gripper do not move, and no head follower runs. Nothing about reach or board occupancy applies; the neck's own limits decide whether the head can face the target. An unknown name gets a question with the known ids as buttons |
| Lift an object | `lift the red cube`, `pick up the soda can and put it back` | Plan: pick it up, hold it about 5 cm up, put it back (side-on or with the crane, whichever plans with the larger margin) |
| Place on a cell | `pick and place the red cube on r2c3`, `move the red cube to r2c3` | Plan: pick it up and set it down on that cell |
| Put or move an object (the older grammar) | `put soda_can on r2c2`, `put the recycle item in the bin`, with `place`, `drop`, `sort` | The object must be on the board. Off the board you get `<object> is not on the board right now, so there is nothing on the table for me to point at. Place it on a cell first.` In this scene there is no bin: `put the recycle item in the bin` asks `This scene has no bin or tray configured … Which cell?` and offers the nine cells as buttons. `move … to r2c3` is read as *place on a cell* |

**Objects must be on the board.** At the start of the Siva pool scene every object (40 of them) is in the pool, off the
board, and every command that names an object is refused until you place it: choose it in **SCENE CONTROL → object**
and click a cell of **THE BOARD**. Pointing is measured for an empty board or one object at a time; with two or more on
the board a point plan is refused with the reason (section 5.3).

Only the **right** arm is used; naming `left` gives `I can only do that with my right arm`. A phrase the table does not
cover gets: `I did not understand that. I understand commands like "put soda_can on r2c2" or "put the recycle item in the
bin".` (or, with the natural-language mode on, the model is asked first, chapter 6).

### 5.2 Requests the panel turns down

These are understood, and refused on purpose, with a different answer for each. The answer appears as a `Reachy:` turn
and, in red, in the status line under the box.

![Figure 3b (screenshot). A refused request.](manual_images/sim_panel/11_refusal_negated.png)

*Figure 3b — screenshot ("don't wave").*


| You type | Answer |
|---|---|
| `don't wave`, `please do not stow` | `That reads as telling me not to do something. Ask me for what you do want and I will do that instead.` |
| `wave and then stow` | `That is more than one request. Ask me for one thing at a time — I will not do half of something you asked for as a pair.` |
| `reset the simulation` | The simulator reset is a different operation from resetting the arm and would discard the board and the clock. `If you meant my arm, say "reset your arm"` |
| `set r_elbow_pitch to 30` (any joint name or angle) | `I do not accept joint angles or joint names. Ask for a task — which object, and where it should go — and the motion layer works out the angles.` |

### 5.3 The plan card, Confirm and Cancel

When your request becomes a plan the page shows a **plan card** under the conversation. **Nothing has moved yet.**

![Figure 4 (screenshot). The plan card for "wave", before any confirmation.](manual_images/sim_panel/04_plan_card.png)

*Figure 4 — screenshot (the plan was cancelled, never confirmed).*

| # | Name as shown | What it shows / does | When it refuses |
|---|---|---|---|
| 1 | `Proposed action: <summary>` | What the plan will do, in the words the ability registry gives (never the model's own words) | — |
| 2 | The reason and `[scene_data]` | Why this plan, in the registry's words: the route, the arm and where the arm ends, for example `WAVE with my right arm, ending present`. The bracket names the source of the *scene facts* and always reads `[scene_data]`; a request that the natural-language mode read adds `(read from your wording)` to the summary instead | — |
| 3 | **Confirm plan** (or **Confirm plan (no motion)** when nothing can move) | Spends the confirmation for exactly this plan. The button carries the plan's id and version | See below |
| 4 | **Cancel** | Drops the plan | — |

**Confirm is refused when:** the plan was already confirmed (`This plan was already confirmed.`); it is for another plan
(`That confirmation is for a different plan.`); the card is out of date (`The plan changed since that button was drawn.
Review the current plan and confirm again.`); or the scene no longer matches the plan (the task fails with the reason,
for example `<cell> now holds <object>, which is not …`). Just before the arm moves the panel re-checks the world.

**What Confirm does.**

- If the executor can fly the plan the task becomes `executing`, the card turns into `Executing in simulation.` with a
  **Stop** button, and the status line follows. **Stop** asks the arm to stop at the next phase boundary and park; the task
  is called cancelled only when the arm agrees.
- If it cannot, the panel says exactly `Plan confirmed; no movement performed.` and then why: `I did not move because
  <reason>.` The reasons include: `I have no motion for pick_place — it is recognised, planned and not yet built`; `I can
  only do that with my right arm …`; `<object> is not on the board, so there is nothing on the table for me to lift`;
  `<cell> is out of the arm's reach`; `<cell> is not free: <object> is on it`; and, for pointing, `I have measured pointing
  over an empty board and over one object at a time, and there are N on it: …`.
- If another task is using the arm: `another task is already using the arm`.

A head-only look makes the same kind of card:

![Figure 4b (screenshot). The plan card for "look at r3c1" (cancelled, never confirmed).](manual_images/sim_panel/04b_look_plan_card.png)

*Figure 4b — screenshot.*

![Figure 5 (wireframe). The three outcomes of Confirm.](manual_images/sim_panel/05_wireframe_confirm_outcomes.png)

*Figure 5 — wireframe: a capture of any of these would mean confirming a plan.*

### 5.4 Clarifying questions and suggestion buttons

When something is missing the panel asks, instead of guessing. The question appears as a `Reachy:` turn and, under it,
one **button per choice** (the *suggestion buttons*): `Which cell should I put it on?`, `Which cell should I point
to?`, `Which object should I move?`, `Which one?`, `Which cell?`.

![Figure 6 (screenshot). A clarifying question with its buttons.](manual_images/sim_panel/06_clarifying_question.png)

*Figure 6 — screenshot ("point to a cell"; nothing confirmed).*

Another example is `put the recycle item in the bin`: the scene has no bin, so the panel says so and asks `Which cell?`
with the nine cells as buttons.

A button is a shortcut for typing that answer: it fills the box and sends. You can also type the answer. The task waits
(`needs_clarification`); a *new command* instead of an answer is treated as a new command, and a greeting is answered
without losing the question. After 30 minutes idle the task expires.

---

## 6. Natural-language mode

### 6.1 What it adds

The built-in parser is exact and offline. The natural-language mode is an **optional extra layer** that lets you phrase a
request some other way ("could you put your arm away now?") and turns it into the **same typed action** the table would
have produced: an ability name and its arguments, nothing else.

It runs **last**, after every built-in path has declined. So a refusal such as "don't wave" is never reinterpreted, the
pick-and-place grammar still wins where it matches, and joint angles are refused from the model's output by the same
rule as from yours.

### 6.2 How it is kept safe

- The model's answer must name an ability in the registry, and only arguments that ability has; values that look like
  joint angles are refused.
- The objects and cells it names are resolved by the scene layer exactly like a typed command's.
- **The model's prose is never shown.** The plan card says what the registry says the ability does, plus
  `(read from your wording)`.
- Confirmation is still required for everything that moves. Nothing about what the arm does changes.
- A reply below the confidence bar, or no reply, becomes `I did not understand that.`

### 6.3 What it needs

| Setting | Meaning |
|---|---|
| `REACHY_PANEL_LANGUAGE=1` | Switch it on. Off by default, and with it off no request leaves the machine. `SivaLabLauncher.sh` sets it to 1 |
| `ANTHROPIC_API_KEY` | In the environment of the host that starts the container (`docker-compose.yml` passes it in). Without it the mode stays off and the registry alone is used |
| `REACHY_PANEL_LANGUAGE_MODEL` | The model (default `claude-sonnet-5`) |
| `REACHY_PANEL_LANGUAGE_MIN_CONFIDENCE` | The bar, 0 to 1 (default 0.75) |
| `REACHY_PANEL_LANGUAGE_TIMEOUT_S` | Seconds to wait for the model (default 6); on a timeout you get `I did not understand that.` |

The key is read at call time and is never logged, stored, returned or shown on the page. **Each unrecognised command
costs one model call**; a recognised built-in command costs none.

![Figure 7 (wireframe). A plan read from your wording.](manual_images/sim_panel/07_wireframe_language_plan.png)

*Figure 7 — wireframe: it needs a model call.*

---

## 7. THE BOARD's live state versus the plan

A plan is checked **twice** against the world: when it is made, and again at the moment you confirm, and then once more
under the arm's lease just before it moves. If an object was moved, lifted off the board or placed on the target in the
meantime, the plan is refused with the reason and the task fails. After a failure, send the command again; the panel
plans from the board as it is.

---

## 8. Head follow

**head follows arm** (in the TALK TO REACHY header) makes the head track the arm while it moves, so the stereo views
keep it in sight. It follows **every job that moves the arm or the gripper**: the wave, pointing, rest and stow, lift
and place, recovery flights and the learning-mode override, and any arm ability added later. A job that moves neither
(look at, a question, a refusal) has no follower. There is one follower per job, and the head is **not restored** to
a previous view when the job ends: it stays where the follower left it.

Two modes: **track** (the head follows the tip continuously) and **hold** (the wave holds the head still when one pose
keeps the tip in view). At each phase of the job (and each wave apex, and once when the job finishes) the follower
takes a stereo capture that confirms whether the tip is in both views; those confirmations are a report in the job
record and never aim anything. At the very end of a rest or stow the tip drops below the neck's reach and the head
clamps at its limit. It is **simulator only**.

| State | Meaning |
|---|---|
| `on` | Head follow will run during the next motion. The default under the MuJoCo simulator |
| `off` | Switched off by you (or by `REACHY_PANEL_HEAD_FOLLOW=0`) |
| `off (forced)` | The backend is not the simulator, so it cannot be switched on |

The checkbox is **disabled** when it is forced off or while a motion runs (hover for `· locked while a motion runs`); a
change applies from the *next* motion. The value is held by the panel's server, so it is the same in every browser tab.
It aims only through the gaze path (never a look-at joint command) and writes the three neck joints and nothing else; a
follower error stops the follower, not the arm. During a motion it also takes a graded stereo capture at each phase
boundary as a report (simulator truth), which never aims anything.

![Figure 8 (screenshot). The head-follow switch.](manual_images/sim_panel/08_head_follow.png)

*Figure 8 — screenshot.*

---

## 9. RECOVER THE ARM: recovery, and learning mode

When a motion stops partway (a *failed* task that needs recovery, for example a withdrawal that was refused), the
**RECOVER THE ARM** card offers a way back. It also shows the **mode switch**, so it is visible on the simulator even
when nothing has failed.

![Figure 9 (screenshot). The recovery card in normal mode.](manual_images/sim_panel/09_recovery_card.png)

*Figure 9 — screenshot. Badges: 1 the mode badge, 2 the mode buttons and the line beside them (`a change applies from the next proposal`), 3 the note line. The rows numbered 3 to 8 in the table below appear only after a failed motion.*

| # | Name as shown | What it does | Disabled or refused when |
|---|---|---|---|
| 1 | Mode badge: `normal mode` / `learning mode` (and `· unavailable` if recovery cannot run) | The current mode | — |
| 2 | **normal mode** and **learning mode** buttons | Switch mode. The mode is kept by the server for the session and a change applies **from the next proposal** | The current mode's button is disabled; both are **locked while a motion runs**; **learning mode** is disabled off the simulator (the reason is shown beside the buttons) |
| 3 | **Plan a recovery for the failed instruction** | Appears after a failed task that needs recovery; asks the server for a ranked set of proposals | — |
| 4 | Each proposal | A rank and name, where it ends (an arrival posture, then any follow-up), `checks: every rule passed` or `failed`, the physics rollout of the first legs, the REST contacts it relies on, and the **look** | — |
| 5 | **Take the look** | Takes the stereo views the proposal needs | A proposal whose look is refused is dimmed |
| 6 | **Confirm and fly this proposal** | Flies that one proposal. **Each proposal needs its own look and its own confirm** | Enabled only for a proposal whose look proceeded and that has not been confirmed |
| 7 | **Plan again from where the arm is** | Plans afresh | — |
| 8 | **Cancel** / **Stop** | Cancels a plan, or stops a flight in progress | — |

In **normal mode** there is no override, no rating prompt and no learned edge; the note under the card says so (`There is
no override in normal mode: the operator override exists only in learning mode, on the simulator.`). The card also
carries a **PROMOTIONS (K = 3 clean learning-mode runs plus the owner's approval; policy 1)** heading in both modes
(figure 9 shows it), and the line `Each proposal needs its own look and its own confirm.`

**In learning mode** (simulator only) the card also shows:

- a badge on proposals that are *stored strategies* or *learned edges* (with who approved them);
- the **override**, when no proposal passes: the best failing candidate, each failing check with its numbers, the
  predicted contacts, and the look's views. It needs **two confirms**: **Select this override (first confirm)**, then,
  once the look is taken, typing the required words (`move despite the consequence`) and pressing **Move despite the
  consequence (second confirm)**. The measured consequences of an override flight are recorded;
- a **rating** prompt after every outcome: **good**, **acceptable** or **bad**, with an optional note;
- the **promotions**: candidates waiting for the owner's approval (**Approve (owner)**, with who approves typed in) and
  every record with its status, approver and date, with **Revoke** (who revokes typed in).

![Figure 10 (wireframe). Learning mode: override and rating.](manual_images/sim_panel/10_wireframe_learning_mode.png)

*Figure 10 — wireframe: it appears only after a failed motion and an override, which this manual does not stage.*

---

## 10. Reading the status of a task

| State | Meaning | What you can do |
|---|---|---|
| `planning` | The parser (and the model, if on) is working | Wait; **Send** is disabled |
| `needs_clarification` | A question is open | Answer by typing or by a button |
| `awaiting_confirmation` | A plan card is shown | **Confirm plan** or **Cancel** |
| `executing` | The arm is moving | **Stop** |
| `confirmed_no_motion` | Confirmed, nothing moved | Read the reason and ask for something else |
| `completed` | The motion finished | — |
| `cancelled` | You cancelled, or Stop took effect | — |
| `failed` | Refused or aborted (red); a recovery may be offered | Send the command again, or plan a recovery |
| `expired` | 30 minutes idle | Send a new command |

---

## 11. Where the code and the documents disagree

The code was followed. These differences were found:

1. **`web/camera_server.py`** carries a comment above the command-box script, "Planning only: the server has no
   executor yet, so Confirm resolves to 'no movement performed'". The executor exists and the launcher turns it on.
   The badge on the page (`planning only` or `live execution`) is the truth, not the comment.
2. **`docs/Reachy-Command-Panel-Design.md`** (the mock-up, line 36, and line 76) and
   **`docs/Claude-Code-Reachy-Panel-Handoff.md`** describe a *planning-only* first stage. Under the launcher the badge
   reads `live execution` and Confirm moves the simulated arm (`README_SivaLabLauncher.md` agrees with the code).
3. **The greeting and the "I did not understand that" help text** (`GREETING` and `_HELP` in `panel_planner.py`) mention
   only moving objects between grid cells (`put soda_can on r2c2`). The registry also offers hello, stow, rest, wave,
   point and lift (section 5.1); the panel does not list them in those replies.

4. **The panel's older examples and #270/#272.** Hyphenated ids (`NSF-BLK70`) are now matched, with or without the
   hyphen, in every command that names an object or destination (#270). "Look at" is its own built-in command, not an
   arm hover (#272). Older notes that list either as a bug, or that say head follow covers only the wave and
   pick-and-place or stops after the wave, are out of date: the code follows every arm or gripper job.

---

## 12. Regenerating the pictures

```sh
python3 -m venv .venv-docs && . .venv-docs/bin/activate
pip install -r docs/requirements-docs.txt && playwright install chromium
~/reachy-1-2-sim/SivaLabLauncher.sh
python scripts/docs/capture_manual_screens.py --panel http://localhost:8080
~/reachy-1-2-sim/SivaLabLauncher.sh -KILL
```

The script writes PNGs to `docs/manual_images/sim_panel/`. It only reads the page and types built-in commands that
make plans or refusals; it never presses **Confirm plan**, and it cancels every plan it opens. Playwright is pinned in
`docs/requirements-docs.txt` and is not a runtime dependency.

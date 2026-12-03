#!/usr/bin/env python3
"""Docs only: capture the numbered screenshots and draw the wireframes for docs/USER_MANUAL_SIM_PANEL.md.

Not a runtime dependency: Playwright is pinned in docs/requirements-docs.txt. This script changes no product code.

What it does
  * opens the running sim command panel (default http://localhost:8080), walks to each page state the manual
    describes, overlays numbered badges on the widgets with injected CSS/JS (no image library), and saves PNGs to
    docs/manual_images/sim_panel/;
  * draws the states that cannot be reached without moving the arm or spending money on the AI (the outcomes of
    Confirm, a plan read by the language model, learning-mode override and rating) as labelled SVG wireframes
    (.svg beside a .png render), each marked "WIREFRAME".

What it never does
  * It starts nothing: start the simulator yourself (SivaLabLauncher.sh).
  * It NEVER presses "Confirm plan", and it never presses Stop, the recovery buttons or the board's cells. Every click
    goes through click_named(), which allows only the buttons named in SAFE_BUTTONS ("Cancel", "Send"). A plan it
    opens is cancelled before the next command.
  * It types only built-in commands (hello, wave, point to a cell, don't wave) that the deterministic parser answers
    itself, so no model call is made even when the natural-language mode is on. It does not type anything that the
    parser does not recognise.

Usage
  python scripts/docs/capture_manual_screens.py [--panel URL] [--out DIR] [--only NAME ...] [--headed]
"""
from __future__ import annotations

import argparse
import html
import sys
import time
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO / "docs" / "manual_images" / "sim_panel"

#: The only buttons this script may press, by accessible name. "Confirm plan" is deliberately absent.
SAFE_BUTTONS = {"Cancel", "Send"}
#: The only commands it may type: each is answered by the built-in parser, with no model call.
SAFE_COMMANDS = ("hello", "wave", "look at r3c1", "point to a cell", "don't wave", "wave and then stow", "reset the simulation")

BADGE_CSS = """
.mbadge{position:absolute;z-index:99999;min-width:22px;height:22px;border-radius:11px;background:#e53935;color:#fff;
 font:700 13px/22px system-ui,sans-serif;text-align:center;padding:0 5px;box-shadow:0 0 0 2px #fff;pointer-events:none}
.mframe{position:absolute;z-index:99998;border:2px dashed #e53935;border-radius:4px;pointer-events:none}
"""

BADGE_JS = """
(items) => {
  const missing = [];
  if (!document.getElementById('mbadge-style')) {
    const s = document.createElement('style'); s.id = 'mbadge-style'; s.textContent = %s; document.head.append(s);
  }
  for (const [selector, label, where] of items) {
    const el = document.querySelector(selector);
    if (!el || !el.getClientRects().length) { missing.push(selector); continue; }
    const r = el.getBoundingClientRect();
    const x = r.left + window.scrollX, y = r.top + window.scrollY;
    const frame = document.createElement('div'); frame.className = 'mframe';
    Object.assign(frame.style, {left: (x - 3) + 'px', top: (y - 3) + 'px', width: (r.width + 6) + 'px', height: (r.height + 6) + 'px'});
    const b = document.createElement('div'); b.className = 'mbadge'; b.textContent = label;
    b.style.left = (where === 'right' ? x + r.width - 8 : x - 14) + 'px'; b.style.top = (y - 14) + 'px';
    document.body.append(frame, b);
  }
  return missing;
}
""" % repr(BADGE_CSS)

UNION_JS = """
(selectors) => {
  let box = null;
  for (const s of selectors) {
    const el = document.querySelector(s);
    if (!el || !el.getClientRects().length) continue;
    const r = el.getBoundingClientRect();
    const b = {l: r.left + scrollX, t: r.top + scrollY, r: r.right + scrollX, b: r.bottom + scrollY};
    box = box ? {l: Math.min(box.l, b.l), t: Math.min(box.t, b.t), r: Math.max(box.r, b.r), b: Math.max(box.b, b.b)} : b;
  }
  return box;
}
"""


def click_named(page: Page, scope: str, name: str) -> None:
    """Press the button called `name` inside `scope`. Only the names in SAFE_BUTTONS are allowed."""
    assert name in SAFE_BUTTONS, f"refusing to press {name!r}: not in SAFE_BUTTONS"
    page.locator(scope).get_by_role("button", name=name, exact=True).click()


def say(page: Page, text: str) -> None:
    assert text in SAFE_COMMANDS, f"refusing to type {text!r}: not a built-in command in SAFE_COMMANDS"
    page.fill("#msg", text)
    page.press("#msg", "Enter")


def badges(page: Page, items: list[tuple]) -> None:
    missing = page.evaluate(BADGE_JS, [list(i) + ["left"] * (3 - len(i)) for i in items])
    if missing:
        print("  (not visible, no badge):", ", ".join(missing))


def clear_badges(page: Page) -> None:
    page.evaluate("() => document.querySelectorAll('.mbadge,.mframe').forEach(e => e.remove())")


def shot(page: Page, out: Path, name: str, selectors: list[str], pad: int = 16) -> None:
    box = page.evaluate(UNION_JS, selectors)
    if box is None:
        print(f"  SKIPPED {name}: nothing visible among {selectors}")
        return
    clip = {"x": max(box["l"] - pad, 0), "y": max(box["t"] - pad - 6, 0),
            "width": box["r"] - box["l"] + 2 * pad, "height": box["b"] - box["t"] + 2 * pad + 6}
    page.screenshot(path=str(out / name), clip=clip, full_page=True)
    print("  wrote", name)


def wait_idle(page: Page) -> None:
    """Wait until no task is being planned and Send is usable."""
    page.wait_for_function("!document.getElementById('send').disabled", timeout=30000)


def ask(page: Page, text: str) -> None:
    """Type a built-in command and wait for the server's answer to it."""
    say(page, text)
    page.wait_for_function(
        "(t) => [...document.querySelectorAll('#convo .turn.user')].some(e => e.textContent.includes(t))"
        " && (document.querySelectorAll('#convo .turn').length >= 2 || !document.getElementById('proposal').hidden)"
        " && !document.getElementById('send').disabled",
        arg=text, timeout=30000)
    time.sleep(0.8)


# ------------------------------------------------------------------------------------------------ the page states

def settle(page: Page) -> None:
    page.wait_for_function("document.getElementById('status').textContent.includes('backend')", timeout=20000)
    page.wait_for_function("document.querySelectorAll('#grid .cell').length === 9", timeout=20000)
    time.sleep(2)
    if not page.is_hidden("#proposal"):       # a plan left open by an earlier run: cancel it, never confirm it
        click_named(page, "#proposal", "Cancel")
        page.wait_for_function("document.getElementById('proposal').hidden", timeout=15000)


def fig_overview(page: Page, out: Path) -> None:
    badges(page, [("h1", 1, "right"), ("img[alt='left camera']", 2), ("img[alt='right camera']", 3), ("#status", 4, "right")])
    shot(page, out, "01_overview.png", ["h1", ".cameras", "#status"])
    clear_badges(page)
    badges(page, [("#grid", 1), ("#obj", 2), ("#recall", 3), ("#yaw", 4), ("#clear", 5), ("#wsurl", 6), ("#log", 7)])
    shot(page, out, "02_board_scene_control.png", ["#panel .card:nth-child(1)", "#panel .card:nth-child(2)"])
    clear_badges(page)


def fig_command_box(page: Page, out: Path) -> None:
    ask(page, "hello")
    badges(page, [("#mode", 1), ("#hfwrap", 2), ("#convo", 3), ("#msg", 4), ("#send", 5), ("#taskstatus", 6)])
    shot(page, out, "03_command_box.png", ["#talk"])
    clear_badges(page)
    badges(page, [("#mode", 1), ("#hfwrap", 2)])
    shot(page, out, "08_head_follow.png", ["#talk .cardhead"], pad=10)
    clear_badges(page)


def fig_refusal(page: Page, out: Path) -> None:
    ask(page, "don't wave")
    badges(page, [("#convo", 1, "right"), ("#taskstatus", 2, "right")])
    shot(page, out, "11_refusal_negated.png", ["#talk"])
    clear_badges(page)


def fig_clarifying_question(page: Page, out: Path) -> None:
    ask(page, "point to a cell")
    if page.locator("#convo .chips button").count() == 0:
        print("  SKIPPED 06_clarifying_question: no suggestion buttons appeared (scene unreadable?)")
        return
    badges(page, [("#convo .turn:last-child", 1, "right"), ("#convo .chips", 2, "right"), ("#msg", 3)])
    shot(page, out, "06_clarifying_question.png", ["#talk"])
    clear_badges(page)


def fig_plan_card(page: Page, out: Path) -> None:
    ask(page, "wave")
    page.wait_for_function("!document.getElementById('proposal').hidden", timeout=30000)
    time.sleep(0.5)
    badges(page, [("#proposal > div:first-child", 1, "right"), ("#proposal .why", 2, "right"),
                  ("#proposal .acts button:first-child", 3), ("#proposal .acts button:last-child", 4)])
    shot(page, out, "04_plan_card.png", ["#talk"])
    clear_badges(page)
    click_named(page, "#proposal", "Cancel")     # never "Confirm plan"
    page.wait_for_function("document.getElementById('proposal').hidden", timeout=15000)


def fig_look_plan(page: Page, out: Path) -> None:
    ask(page, "look at r3c1")
    page.wait_for_function("!document.getElementById('proposal').hidden", timeout=30000)
    time.sleep(0.5)
    badges(page, [("#proposal > div:first-child", 1, "right"), ("#proposal .why", 2, "right"),
                  ("#proposal .acts button:first-child", 3), ("#proposal .acts button:last-child", 4)])
    shot(page, out, "04b_look_plan_card.png", ["#talk"])
    clear_badges(page)
    click_named(page, "#proposal", "Cancel")     # never "Confirm plan"
    page.wait_for_function("document.getElementById('proposal').hidden", timeout=15000)


def fig_recovery(page: Page, out: Path) -> None:
    if page.is_hidden("#recovery"):
        print("  SKIPPED 09_recovery_card: the card is hidden (learning mode unavailable and nothing failed)")
        return
    badges(page, [("#recmode", 1), ("#recmodesw", 2), ("#recnote", 3)])
    shot(page, out, "09_recovery_card.png", ["#recovery"])
    clear_badges(page)


# ------------------------------------------------------------------------------------------------ wireframes

W = 980
FONT = "ui-monospace, Menlo, Consolas, monospace"


def svg_open(title: str, h: int) -> list[str]:
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{h}" viewBox="0 0 {W} {h}" font-family="{FONT}">',
            f'<rect width="{W}" height="{h}" fill="#1a1a2e"/>',
            f'<rect x="0" y="0" width="{W}" height="30" fill="#ffb74d"/>',
            f'<text x="12" y="20" font-size="14" font-weight="700" fill="#1a1a2e">WIREFRAME — not a capture · {html.escape(title)}</text>']


def box(x, y, w, h, label="", fill="#10253f", stroke="#2b3a63", color="#e0e0e0", size=12, dash=False):
    d = ' stroke-dasharray="5 4"' if dash else ""
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="5" fill="{fill}" stroke="{stroke}"{d}/>']
    for i, line in enumerate(label.split("\n") if label else []):
        out.append(f'<text x="{x + 10}" y="{y + 20 + i * (size + 5)}" font-size="{size}" fill="{color}">{html.escape(line)}</text>')
    return out


def bdg(x, y, n):
    return [f'<circle cx="{x}" cy="{y}" r="11" fill="#e53935" stroke="#fff" stroke-width="2"/>',
            f'<text x="{x}" y="{y + 4.5}" font-size="12" font-weight="700" fill="#fff" text-anchor="middle">{n}</text>']


def button(x, y, w, label, fill="#0f3460", color="#e0e0e0"):
    return box(x, y, w, 28, "", fill, "#43638a") + [f'<text x="{x + w / 2}" y="{y + 19}" font-size="12" fill="{color}" text-anchor="middle">{html.escape(label)}</text>']


def wf_confirm_outcomes() -> list[str]:
    s = svg_open("The outcomes of pressing Confirm plan", 420)
    cols = [(20, "A  The arm can fly the plan", ["Executing in simulation."], [("Stop", 80)]),
            (340, "B  It cannot", ["Plan confirmed; no movement performed.", "Reachy: I did not move because <reason>."], []),
            (660, "C  The confirmation is refused", ["The plan changed since that button was drawn.", "Review the current plan and confirm again."], [])]
    for x, title, lines, buttons in cols:
        s += [f'<text x="{x}" y="58" font-size="13" font-weight="700" fill="#80cbc4">{html.escape(title)}</text>']
        s += box(x, 70, 300, 190, "")
        for i, t in enumerate(lines):
            s += [f'<text x="{x + 12}" y="{118 + i * 20}" font-size="11" fill="#e0e0e0">{html.escape(t)}</text>']
        for j, (label, w) in enumerate(buttons):
            s += button(x + 12, 170 + j * 36, w, label)
    s += bdg(30, 84, 1) + bdg(350, 84, 2) + bdg(670, 84, 3)
    s += box(20, 276, 940, 120, "1  the card turns into 'Executing in simulation.' with a Stop button; the task is cancelled only when the arm agrees\n"
                                "2  status line: 'Plan confirmed; no movement performed.' (the exact promise), then the reason as a Reachy turn\n"
                                "3  a red status line; the card is redrawn from the server. Also: 'This plan was already confirmed.',\n"
                                "   'That confirmation is for a different plan.', or the plan is failed because the scene no longer matches", "#1a1a2e", "#43638a", "#9aa6c1", dash=True)
    s.append("</svg>")
    return s


def wf_language_plan() -> list[str]:
    s = svg_open("A plan read from your wording (natural-language mode: needs a model call)", 320)
    s += box(20, 46, 940, 40, "You: could you put your arm away now?", "#0d1b2e")
    s += box(20, 96, 940, 110, "")
    s += [f'<text x="32" y="122" font-size="12" fill="#e0e0e0">Proposed action: put the arm away: rest it on the board\'s right margin (read from your wording)</text>',
          f'<text x="32" y="146" font-size="12" fill="#8a95b2">LOWER_TO_REST with my right arm, ending rest  [scene_data]</text>']
    s += button(32, 162, 140, "Confirm plan") + button(184, 162, 80, "Cancel")
    s += bdg(14, 102, 1) + bdg(14, 128, 2)
    s += box(20, 220, 940, 84, "1  the summary is the registry's sentence for the ability plus '(read from your wording)': the model's own words are never shown\n"
                                "2  the reason is the registry's too. Confirm is still required; nothing about what the arm does changes\n"
                                "A reply below the confidence bar (default 0.75), a timeout (default 6 s) or no key gives 'I did not understand that.'", "#1a1a2e", "#43638a", "#9aa6c1", dash=True)
    s.append("</svg>")
    return s


def wf_learning() -> list[str]:
    s = svg_open("RECOVER THE ARM in learning mode (after a failed motion; simulator only)", 548)
    s += box(20, 46, 940, 30, "RECOVER THE ARM                                                                         [learning mode]", "#16213e")
    s += button(32, 84, 110, "normal mode") + button(150, 84, 120, "learning mode")
    s += box(20, 124, 940, 130, "", "#3a1f1f", "#8a3b3b")
    s += [f'<text x="32" y="146" font-size="12" fill="#e0e0e0">{html.escape("Override: no proposal passes. Best failing candidate: <id> → rest")}</text>',
          f'<text x="32" y="166" font-size="12" fill="#e57373">{html.escape("failing check: <name> (numbers)    predicted contacts: <links>    look: <seen> seen, <unseen> unseen")}</text>']
    s += button(32, 180, 300, "Select this override (first confirm)")
    s += box(344, 180, 270, 28, "type: move despite the consequence", "#0d1b2e", "#43638a", "#8a95b2")
    s += button(626, 180, 320, "Move despite the consequence (second confirm)")
    s += [f'<text x="32" y="238" font-size="11" fill="#8a95b2">the second confirm is enabled only after the first and after the words are typed</text>']
    s += box(20, 266, 940, 70, "", "#1c2b1c", "#3b6b3b")
    s += [f'<text x="32" y="288" font-size="12" fill="#e0e0e0">{html.escape("Rate the outcome of record <id> (learning mode):")}</text>']
    s += button(32, 298, 60, "good") + button(100, 298, 110, "acceptable") + button(218, 298, 60, "bad") + box(290, 298, 260, 28, "optional note", "#0d1b2e", "#43638a", "#8a95b2")
    s += box(20, 348, 940, 90, "", "#1c2b1c", "#3b6b3b")
    s += [f'<text x="32" y="370" font-size="12" fill="#e0e0e0">{html.escape("Promotions: candidate <group> waiting for the owner" + chr(39) + "s approval")}</text>']
    s += box(32, 384, 220, 28, "approver (who)", "#0d1b2e", "#43638a", "#8a95b2") + button(262, 384, 150, "Approve (owner)")
    s += box(20, 450, 940, 56, "In normal mode none of this appears: 'There is no override in normal mode: <reason>.'", "#1a1a2e", "#43638a", "#9aa6c1", dash=True)
    s += bdg(14, 90, 1) + bdg(14, 130, 2) + bdg(14, 272, 3) + bdg(14, 354, 4)
    s += [f'<text x="40" y="532" font-size="11" fill="#9aa6c1">1 mode switch · 2 override, two confirms · 3 rating after every outcome · 4 promotions: approve and revoke</text>']
    s.append("</svg>")
    return s


WIREFRAMES = {"05_wireframe_confirm_outcomes": wf_confirm_outcomes, "07_wireframe_language_plan": wf_language_plan,
              "10_wireframe_learning_mode": wf_learning}


def draw_wireframes(page: Page, out: Path) -> None:
    for name, build in WIREFRAMES.items():
        svg = "\n".join(build())
        (out / f"{name}.svg").write_text(svg, encoding="utf-8")
        page.set_content(f'<html><body style="margin:0;background:#1a1a2e">{svg}</body></html>')
        page.locator("svg").screenshot(path=str(out / f"{name}.png"))
        print("  wrote", f"{name}.svg", "and .png")


# ------------------------------------------------------------------------------------------------ main

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--panel", default="http://localhost:8080")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--only", nargs="*", default=[], help="groups: overview command refusal clarify plan look recovery wireframes")
    parser.add_argument("--headed", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    want = set(args.only)
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=not args.headed)
        page = browser.new_page(viewport={"width": 1100, "height": 1000}, device_scale_factor=1.5)
        try:
            live = [k for k in ("overview", "command", "refusal", "plan", "look", "recovery", "clarify") if not want or k in want]
            if live:
                page.goto(args.panel)
                settle(page)
                steps = {"overview": fig_overview, "command": fig_command_box, "refusal": fig_refusal,
                         "clarify": fig_clarifying_question, "plan": fig_plan_card, "look": fig_look_plan, "recovery": fig_recovery}
                for key in live:
                    print(key)
                    steps[key](page, args.out)
            if not want or "wireframes" in want:
                print("wireframes")
                draw_wireframes(page, args.out)
        finally:
            browser.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

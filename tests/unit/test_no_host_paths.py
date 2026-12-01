"""No host home path in published review artifacts (owner decision 2026-11-30, #213
follow-ups; CLAUDE.md "Do not commit ... user paths").

Fails if any committed file under ``docs/reviews/``, or any committed manifest or log
anywhere in the repository, contains a host home path: ``/Users/<name>`` (macOS),
``/home/<name>`` (Linux) or ``C:\\Users\\<name>`` (Windows).  Review artifacts write
``<repo>`` and ``<home>`` instead (`tools.recovery_scenarios.summary.scrub_paths`).

The committed files are listed by ``git ls-files``; where git is not available (a
copy without ``.git``) every file under ``docs/reviews/`` is checked instead, which
is stricter, never looser.  Python 3.8 compatible.
"""

import os
import re
import subprocess

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

#: Independent of the scrubber on purpose: the guard must not share its bug.
HOME_PATH = re.compile(r"(/Users/[A-Za-z0-9_.-]+|/home/[A-Za-z0-9_.-]+|"
                       r"[A-Za-z]:\\{1,2}Users\\{1,2}[A-Za-z0-9_.-]+)")


def _is_manifest_or_log(path: str) -> bool:
    base = os.path.basename(path).lower()
    return (base.endswith(".log") or (base.startswith("manifest") and base.endswith(".json"))
            or base.endswith("_manifest.json") or base == "run_manifest.json")


def _committed_files():
    try:
        out = subprocess.run(["git", "ls-files", "-z"], cwd=_REPO, capture_output=True,
                             timeout=60, check=True).stdout
        return [p for p in out.decode("utf-8", "replace").split("\0") if p]
    except (OSError, subprocess.SubprocessError):
        found = []
        for root, _dirs, files in os.walk(os.path.join(_REPO, "docs", "reviews")):
            found.extend(os.path.relpath(os.path.join(root, f), _REPO) for f in files)
        return found


def _checked(files):
    return [p for p in files
            if p.replace("\\", "/").startswith("docs/reviews/") or _is_manifest_or_log(p)]


def _hits(rel: str):
    try:
        with open(os.path.join(_REPO, rel), "rb") as handle:
            text = handle.read().decode("utf-8", "replace")
    except OSError:
        return []
    return sorted(set(m.group(0) for m in HOME_PATH.finditer(text)))


def test_no_review_artifact_manifest_or_log_contains_a_host_home_path():
    files = _checked(_committed_files())
    assert files, "found nothing to check: the guard would pass vacuously"
    bad = {}
    for rel in files:
        hits = _hits(rel)
        if hits:
            bad[rel] = hits[:3]
    assert not bad, ("%d file(s) contain a host home path; write <repo> or <home> "
                     "instead (tools.recovery_scenarios.summary.scrub_paths): %s"
                     % (len(bad), sorted(bad.items())[:10]))


def test_the_guard_sees_each_form_of_home_path():
    for text in ("/Users/alice/x", "/home/bob/y", "C:\\Users\\Carol\\z", "C:\\\\Users\\\\Dan"):
        assert HOME_PATH.search(text), text
    for text in ("<repo>/docs", "<home>/x", "/opt/src/x", "/tmp/repo", "Users/alice"):
        assert not HOME_PATH.search(text), text


def test_manifests_and_logs_anywhere_are_in_scope():
    assert _is_manifest_or_log("artifacts/x/run.log")
    assert _is_manifest_or_log("docs/historical/kit/MANIFEST.json")
    assert _is_manifest_or_log("runs/A1/manifest.json")
    assert not _is_manifest_or_log("src/reachy_ai/tasks/recovery/flight.py")
    assert _checked(["docs/reviews/a/b.txt", "src/x.py", "x/manifest.json"]) == [
        "docs/reviews/a/b.txt", "x/manifest.json"]

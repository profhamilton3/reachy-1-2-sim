"""#262: every module the Dockerfile COPYs onto the container's import path is
bind-mounted live in docker-compose.yml, so a git pull never leaves the
container running a stale build-time copy (the #259 planner-timeout cause)."""

import os
import re

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# COPY sources that are deliberately image-only, with the reason.
IMAGE_ONLY = {
    "requirements.container.lock": "build-time pip input, not imported",
    "rviz/": "RViz config read by rviz2 at start, not Python; changes need a restart anyway",
    "supervisord.conf": "installed to /etc/supervisor; needs a rebuild",
    "entrypoint.sh": "container entrypoint; needs a rebuild",
}


def _read(name):
    with open(os.path.join(_REPO, name)) as f:
        return f.read()


def _copies():
    out = {}
    for line in _read("Dockerfile").splitlines():
        m = re.match(r"COPY\s+(\S+)\s+(\S+)\s*$", line)
        if m:
            out[m.group(1)] = m.group(2)
    return out


def _mounts():
    out = {}
    for line in _read("docker-compose.yml").splitlines():
        m = re.match(r"\s*-\s+(\./\S+?):(/\S+?)(:ro)?\s*(#.*)?$", line)
        if m:
            out[m.group(1)[2:]] = (m.group(2), bool(m.group(3)))
    return out


def test_every_copied_source_is_mounted_at_its_import_path_or_listed_image_only():
    mounts = _mounts()
    for src, dest in _copies().items():
        if src in IMAGE_ONLY:
            assert IMAGE_ONLY[src].strip()
            continue
        key = src.rstrip("/")
        assert key in mounts, f"{src} is COPYed to {dest} but not bind-mounted"
        assert mounts[key][0].rstrip("/") == dest.rstrip("/"), (src, mounts[key], dest)


def test_single_file_modules_are_mounted_read_only():
    mounts = _mounts()
    for src in _copies():
        if src.endswith(".py"):
            assert mounts[src][1], f"{src} must be mounted :ro"


def test_image_only_entries_still_exist_in_the_dockerfile():
    assert set(IMAGE_ONLY) <= set(_copies()), "stale IMAGE_ONLY entry"

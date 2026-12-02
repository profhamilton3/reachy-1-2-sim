"""Measured part masses (sim #256): Willis's print weights in the scene.

Owner decisions, 2026-12-02 (#256): items 1-10 of `weights_and_rules.xlsx` are
the NSF set (short = 70 mm, tall = 90 mm); items 11-12 ("original") are the lab
pool pieces (owner's mapping); the #212 PART set keeps its synthetic masses.

The weights below are the issue's table, typed in here independently of the
scene and of `scenes/mass_provenance.json`, so all three are checked against
each other.  The spreadsheet itself is gitignored and never read by a test.
"""

from __future__ import annotations

import json
import pathlib
import sys

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "native_mujoco"))
sys.path.insert(0, str(_ROOT / "scripts"))

from scene_io import load_scene  # noqa: E402

import make_nsf_parts as G  # noqa: E402

_SCENES = _ROOT / "scenes"
POOL = _SCENES / "FWDCenterLabSivaPool.yaml"
PROVENANCE = _SCENES / "mass_provenance.json"
DOC = _ROOT / "docs" / "scene-object-dimensions.md"

XLSX_SHA256 = "e46ac2ceaa57daf3985408e241c0bac90f5a3906e494beb1cecfddb8966977cb"
CSV_SHA256 = "69cb7bbd8e61e20a974164d31f8fdf28c18f4d0fdc721bf64a8fc2d6f00d97fc"

#: object id: (spreadsheet item, its label, grams) -- issue #256's table.
NSF_MEASURED = {
    "NSF-BLK90":   (1, "tall square block solid", 51.97),
    "NSF-BLK90-H": (2, "tall square block hole", 47.08),
    "NSF-BLK70":   (3, "short square block solid", 44.91),
    "NSF-BLK70-H": (4, "short square block hole", 41.09),
    "NSF-CYL90":   (5, "tall cylinder solid", 42.89),
    "NSF-CYL90-H": (6, "tall cylinder hole", 38.63),
    "NSF-CYL70":   (7, "short cylinder solid", 35.54),
    "NSF-CYL70-H": (8, "short cylinder hole", 30.78),
    "NSF-TRI90":   (9, "tall triangle solid", 32.34),
    "NSF-TRI70":   (10, "short triangle solid", 26.29),
}
POOL_MEASURED = {
    **{f"pool_cyl_{k}": (11, "original cylinder solid", 24.74) for k in range(1, 6)},
    **{f"pool_box_{k}": (12, "original square block solid", 22.49) for k in range(1, 6)},
}
MEASURED = {**NSF_MEASURED, **POOL_MEASURED}

#: The #212 PART set's synthetic masses, unchanged (kg).
PART_SYNTHETIC = {"part110": 0.175, "part111": 0.16, "part120": 0.27, "part121": 0.24,
                  "part210": 0.16, "part211": 0.15, "part220": 0.235, "part221": 0.205}


@pytest.fixture(scope="module")
def objs():
    return {o["id"]: o for o in load_scene(POOL)["objects"]}


@pytest.fixture(scope="module")
def prov():
    return json.loads(PROVENANCE.read_text())


@pytest.mark.parametrize("oid", sorted(MEASURED))
def test_mass_is_the_measured_weight(objs, oid):
    assert objs[oid]["physics"]["mass"] * 1000 == pytest.approx(MEASURED[oid][2], abs=0.01)


def test_the_generator_holds_the_same_weights():
    assert set(G.MEASURED_G) == set(NSF_MEASURED)
    for oid, (item, label, grams) in NSF_MEASURED.items():
        assert G.MEASURED_G[oid] == (item, label, grams), oid
        assert G.mass_kg(oid) == pytest.approx(grams / 1000, abs=1e-9)


def test_the_synthetic_cap_no_longer_bounds_the_nsf_parts(objs):
    assert not hasattr(G, "mass_for")
    for oid in NSF_MEASURED:
        assert objs[oid]["physics"]["mass"] < 0.150, oid      # all far below the old 0.150-0.270


@pytest.mark.parametrize("design", sorted(PART_SYNTHETIC))
def test_part_set_masses_are_unchanged(objs, design):
    for suffix in ("_a", "_b"):
        assert objs[design + suffix]["physics"]["mass"] == pytest.approx(
            PART_SYNTHETIC[design], abs=1e-12)


class TestProvenance:
    def test_one_record_per_measured_or_part_set_object(self, objs, prov):
        """The ten NSF parts, the ten pool pieces and the sixteen PART bodies.
        (The four Siva board pieces keep their own, older synthetic masses.)"""
        part_ids = {d + s for d in PART_SYNTHETIC for s in ("_a", "_b")}
        assert set(prov["objects"]) == set(MEASURED) | part_ids
        assert part_ids <= set(objs)

    def test_each_record_equals_the_scene_mass(self, objs, prov):
        for oid, rec in prov["objects"].items():
            assert rec["mass_kg"] == pytest.approx(objs[oid]["physics"]["mass"], abs=1e-12), oid

    @pytest.mark.parametrize("oid", sorted(MEASURED))
    def test_measured_records_name_the_item_and_source(self, prov, oid):
        rec = prov["objects"][oid]
        item, label, grams = MEASURED[oid]
        assert rec["basis"] == "measured"
        assert (rec["item"], rec["item_label"], rec["weight_g"]) == (item, label, grams)
        assert rec["source"] == "willis-2026-11-30"
        assert rec["mapping"] == ("owner-2026-12-02-nsf" if oid.startswith("NSF")
                                  else "owner-2026-12-02-pool")

    def test_part_set_records_say_synthetic(self, prov):
        for oid, rec in prov["objects"].items():
            if oid.startswith("part"):
                assert rec["basis"] == "synthetic" and rec["source"] == "synthetic-212", oid
                assert "item" not in rec and "weight_g" not in rec, oid

    def test_the_source_records_the_file_its_hash_date_and_who(self, prov):
        src = prov["sources"]["willis-2026-11-30"]
        assert src["file"] == "docs/input_3D_printer_files/weights_and_rules.xlsx"
        assert src["sha256"] == XLSX_SHA256
        assert src["csv_export_sha256"] == CSV_SHA256
        assert src["date"] == "2026-11-30"
        assert src["measured_by"] == "Willis" and src["material"] == "printed PLA"
        assert "uniform density" in prov["inertia"]
        assert "synthetic-212" in prov["sources"]
        for m in ("owner-2026-12-02-nsf", "owner-2026-12-02-pool"):
            assert prov["mappings"][m]["decided_by"] == "owner"

    def test_the_spreadsheet_is_not_committed(self):
        import subprocess
        out = subprocess.run(["git", "ls-files", "docs/input_3D_printer_files"], cwd=_ROOT,
                             capture_output=True, text=True).stdout
        assert out.strip() == ""

    def test_the_dimensions_doc_records_the_provenance(self):
        text = DOC.read_text()
        for needle in (XLSX_SHA256, "2026-11-30", "measured by Willis, printed PLA",
                       "pool_cyl", "pool_box", "NSF-TRI70", "uniform density"):
            assert needle in text, needle
        for _, _, grams in MEASURED.values():
            assert f"{grams:.2f}" in text, grams


def test_compiled_body_mass_is_the_measured_weight():
    mujoco = pytest.importorskip("mujoco")
    from objects import build_scene_model
    model = build_scene_model(load_scene(POOL))
    for oid, (_, _, grams) in MEASURED.items():
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, oid)
        assert model.body_mass[bid] * 1000 == pytest.approx(grams, abs=0.01), oid
        assert min(model.body_inertia[bid]) > 0, oid

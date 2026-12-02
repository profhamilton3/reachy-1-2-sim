# Confirmed pool-object dimensions

## Owner confirmation — 2026-10-06

Terrance confirmed: “The only measurement that is off in the object pool is the soda can. The diameter of 6.6 cm is correct, the height is actually 12.2 cm.” This is owner-supplied confirmation; no new independent measurement or photograph was taken by the coding agent.

| Object | Accepted dimensions |
|---|---|
| `red_cube` | 6 × 6 × 6 cm |
| `blue_cylinder` | Diameter 7 cm; height 10 cm |
| `soda_can` | Diameter **6.6 cm**; height **12.2 cm** (previously 11.5 cm) |
| `foam_block` | 7 × 7 × 5 cm |

Other pool-slot dimensions remain unchanged. The earlier photograph-derived claim that the cube/cylinder were approximately 1.5× oversized is superseded by the owner's confirmation. Do not resize them to the old approximate 4 cm estimate.

## Owner ruling — 2026-10-06

The confirmed dimensions above are authoritative. Photographs of the soda can or foam block are not required: they are not a prerequisite for merging this correction or for grasp work, and no further confirmation is requested. The can and foam-block colours in `FWDCenterLabSiva.yaml` remain modelled values and are unchanged by this ruling. The ruling does not claim that detector accuracy or grasp reliability has been demonstrated.

## Pool pieces: Siva's measurements — 2026-10-19 (#201)

Siva measured the lab's real tic-tac-toe pieces with a tape measure on 2026-10-19, with photos; the owner provided the values in #201. This is owner-provided: the coding agent took no measurement of its own.

| Pieces | Measured | Scene (`FWDCenterLabSivaPool.yaml`) |
|---|---|---|
| `pool_box_1`–`pool_box_5` | cube, 2 in on a side | box 0.0508 × 0.0508 × 0.0508 m |
| `pool_cyl_1`–`pool_cyl_5` | cylinder, 1.8 in across × 2.8 in tall | radius 0.02285 m, length 0.0711 m |

- They replace the 40 mm boxes and 40 × 80 mm cylinders that #193 kept as a stand-in "until Siva measures". All ten change together, so every pool box and every pool cylinder is still one size.
- Both pieces fit the open jaw: it leaves 67.8 mm at −65° (`docs/reviews/2026-10-19-side-on-grasp-180/hand_geometry.txt`).
- Floor-resting pool centres are half the height: 0.0254 m for a box, 0.03555 m for a cylinder. The generated E1 boards B4 and B5 (`scripts/make_e1_boards.py`) take the same half-heights on the board.
- **Mass is measured since #256:** `pool_cyl_*` 24.74 g and `pool_box_*` 22.49 g, Willis's "original" items 11 and 12 (owner's mapping; see *Measured masses* below). It was a synthetic 0.05 kg.
- **Not measured, unchanged:** friction and colour.
- **Unchanged by owner ruling (2026-10-17):** `red_cube`, `blue_cylinder`, `soda_can` and `foam_block` keep the dimensions above.

## Willis's printed parts: the PART set (#212)

Owner decisions: Terrance, 2026-11-27 (#212, part of reachy-tabletop-ai#80). Sixteen bodies in `FWDCenterLabSivaPool.yaml`, two of each of eight designs.

### Source

| | |
|---|---|
| Author | Willis |
| File | `docs/input_3D_printer_files/digital_twin_blocks.stp` (with `.stl`, `.3dm` and a photo of the prints) |
| STEP SHA-256 | `17e1ce8a3f62d394104c095d9e8a36aedffefe7bc1ef277ea6e40cb464083104` |
| STEP units | **INCH** (`CONVERSION_BASED_UNIT('INCH', …)`) |
| Published | **No.** The repository is public and permission to commit these files has not been given. The directory is in `.gitignore` (#217). |
| Licence | None recorded. |

The dimensions and volumes below are those recorded in #212, parsed from the STEP/STL on 2026-11-27. When building the scene the coding agent re-checked only the STEP file's SHA-256 and its unit declaration; it did not re-parse the geometry and measured no physical print. **Nothing in the repository reads the STEP or STL**: the scene is built from primitives, so it needs neither file.

### Parts

`PART<S><H><F>`: S 1 = block, 2 = cylinder; H 1 = short, 2 = tall; F 0 = solid, 1 = through hole. Scene ids are `part<SHF>_a` and `part<SHF>_b`.

| Design | Shape | Size (m) | Hole | Volume (cm³) | Mass (kg), synthetic | Family colour | RGBA |
|---|---|---|---|---|---|---|---|
| PART110 | block | 0.04921 × 0.04921 × 0.02540 | — | 61.5 | 0.175 | Mustard Yellow #CFA023 | 0.812, 0.627, 0.137 |
| PART111 | block | same | Ø0.0254 through, vertical | 48.7 | 0.160 | Mustard Yellow | same |
| PART120 | block | 0.04921 × 0.04921 × 0.06985 | — | 169.2 | 0.270 | Burnt Orange #C85A17 | 0.784, 0.353, 0.090 |
| PART121 | block | same | Ø0.0254 through | 133.8 | 0.240 | Burnt Orange | same |
| PART210 | cylinder | r 0.024606, h 0.02540 | — | 48.3 | 0.160 | Dusty-Blue Grey #6B8299 | 0.420, 0.510, 0.600 |
| PART211 | cylinder | same | Ø0.0254 through | 35.4 | 0.150 | Dusty-Blue Grey | same |
| PART220 | cylinder | r 0.024606, h 0.06985 | — | 132.8 | 0.235 | Grass Green #4E9A34 | 0.306, 0.604, 0.204 |
| PART221 | cylinder | same | Ø0.0254 through | 97.4 | 0.205 | Grass Green | same |

- **Mass is synthetic, not measured.** Owner rule: 1.25× to 2.25× the heaviest object the scene already had (`red_cube`, 0.12 kg), which is 0.150–0.270 kg, mapped linearly on volume (35.4 → 169.2 cm³) and rounded to the nearest 5 g. So similar volumes give similar masses (PART121 ≈ PART220, PART111 ≈ PART210) and a hole always reduces mass. These are not PLA densities. **They stay synthetic after #256**: no measured weight matches this set (owner, 2026-12-02).
- **Friction:** as the pool pieces, not measured: block 0.8, cylinder 0.75 (torsional 0.01, rolling 0.001).
- **Colour** follows the family (shape × height) and never the hole. Source: the owner's palette file, kept with the uncommitted printer inputs. The RGBA values above are the scene's *material* colours. Rendered pixels differ with lighting, so do not compare a camera pixel to these numbers: use the *rendered reference colours* below.
- **Variants:** `FWDCenterLabSivaPoolBlack.yaml` paints every part matte black (0.05, 0.05, 0.05). `FWDCenterLabSivaPoolRandom.yaml` draws each part's colour from the four family colours by a recorded seed (the committed file keeps seed 2026). `scripts/make_part_colour_scene.py` writes one scene per run to `scenes/generated/` (git-ignored, and visible to the container through `./scenes`); the seed is in that file, and the server's recorder manifest and `generate_dataset`'s manifest repeat it with the colours (`color_randomization`).
- **Same geometry** (D5). Both variants compile to the Pool scene's model with only `geom_rgba` different, so `rig_routes.SCENE_GEOMETRY_PARENTS` records the Pool scene as their geometry parent and its route validations apply to them (`tests/unit/test_colour_variant_routes.py`). The experience reuse gate (`check_reuse`) does **not** share trials between them: it requires the same scene and compiled-model hashes (owner decision 2026-11-27).

### Rendered reference colours (owner decision D6, 2026-11-27)

The palette above is the *material* colour. What a camera sees is different, so colour grading (reachy-tabletop-ai#84) compares against **these**, not against the hex palette. The palette is unchanged.

CIELAB (D65) from the sRGB of the decoded JPEG. `left_camera`, 640 × 480, `calibration_measured_2026_08_27`, no distortion or effects; head at `gaze.BOARD_VIEW` (neck 0, 64, 0); arm at REST; the compiled scene's lighting; MuJoCo 3.11.0 on macOS arm64 (another renderer may differ). Pixels on the part's **top and outer side faces** (bore interior and edge pixels left out), one part at a time on each of the nine cells at yaw 0, both designs of the family. Reproduce with `docs/reviews/2026-11-27-part-set-212/measure_rendered_colours.py` (two runs gave identical numbers); raw values are in `rendered_colours.json`.

| Scene | Family | Material | **Reference L\*, a\*, b\*** (top + side) | Top only | Side only | Furthest single placement, ΔE76: combined / top / side | Top share of pixels | Top pixels with a clipped channel |
|---|---|---|---|---|---|---|---|---|
| family | PART11x (block, short) | mustard yellow | **94.9, -17.1, 82.3** | 96.0, -18.8, 83.2 | 41.6, 3.8, 42.9 | 46.2 / 48.2 / 22.6 | 85 % | 60 % |
| family | PART12x (block, tall) | burnt orange | **66.4, 32.3, 63.8** | 69.6, 35.0, 68.4 | 30.8, 25.9, 36.1 | 45.5 / 30.6 / 23.0 | 64 % | 57 % |
| family | PART21x (cylinder, short) | dusty-blue grey | **79.1, -3.5, -17.3** | 80.6, -3.8, -19.6 | 32.0, -1.9, -10.0 | 32.1 / 33.9 / 12.6 | 85 % | 20 % |
| family | PART22x (cylinder, tall) | grass green | **74.3, -51.0, 53.7** | 85.4, -58.8, 62.7 | 33.4, -27.6, 28.7 | 50.9 / 46.6 / 19.8 | 64 % | 20 % |
| black | PART11x (block, short) | matte black | **6.3, 0.0, 0.0** | 6.3, 0.0, 0.0 | 2.2, 0.0, 0.0 | 5.9 / 5.9 / 0.8 | 85 % | 0 % |
| black | PART12x (block, tall) | matte black | **5.1, 0.0, 0.0** | 6.3, 0.0, 0.0 | 2.2, 0.0, 0.0 | 6.2 / 5.4 / 0.8 | 64 % | 0 % |
| black | PART21x (cylinder, short) | matte black | **6.3, 0.0, 0.0** | 6.3, 0.0, 0.0 | 2.2, 0.0, 0.0 | 5.9 / 5.9 / 0.5 | 85 % | 0 % |
| black | PART22x (cylinder, tall) | matte black | **4.7, 0.0, 0.0** | 6.3, 0.0, 0.0 | 2.2, 0.0, 0.0 | 6.6 / 5.4 / 0.8 | 64 % | 0 % |

How far to trust them:

- **In the family scene they separate the families:** 68 of 72 single placements are nearest (ΔE76) to their own family's reference, 70 of 72 using a\*b\* alone. Misses: PART11x 4 (L\*a\*b\*) / 2 (a\*b\*).
- **One placement can be far from its family's reference.** Top and side faces render very differently (L\* often twice as high on top), so the combined median is the median of two clusters and moves with how much side face is in view. Comparing top with top or side with side removes that, but lighting still varies across the board.
- **The lighting clips the top faces:** the last column is the share of top pixels with a channel at 255. Hue there is distorted, which is why mustard renders as a pure yellow.
- **In the black scene all four families are the same colour** (differences are only which cells and faces each shape shows). These rows say what black looks like; they cannot tell families apart.
- These are sim values at one head pose and yaw 0. They say nothing about the printed parts under lab light.

### Where the sim differs from the real part

Holed parts use `geometry.kind: compound` (a mesh would collide as its convex hull, which fills the hole).

| Design | Sim geometry | Difference from the CAD part |
|---|---|---|
| PART111, PART121 | 20 boxes. Four walls (two 49.21 × 11.905 mm, two 11.905 × 25.40 mm) make a square 25.4 mm opening; a ring of 16 boxes from r = 12.7 to 18.0 mm, just past that opening's corners (12.7 × √2 = 17.96), rounds it | The bore is a **16-sided round hole of inradius 12.7 mm** (corners at r = 12.95), the same opening as PART211/PART221 (owner decision D2, 2026-11-27: round, like the printed parts). The ring lies mostly inside the walls. |
| PART211, PART221 | 16 boxes, a 16-sided ring with flats at r = 12.7 and 24.606 mm | The bore and the outside are 16-sided. Outer corners stand 0.48 mm proud of r = 24.606; the bounding box is exactly 49.212 mm. Neighbouring segments overlap near the bore. |

In both, the clear bore is nowhere narrower than Ø25.4 mm.

**End faces** (accepted by the owner, D1). In a holed part only every other segment of a cylinder's ring (8 of 16), or a block's two long walls, reaches the top and bottom faces. All other parts, including a block's whole bore ring, stop **0.1 mm short at each end**. The full-height parts span the whole footprint (the same convex hull as a flat face, so the part stands and tips the same way, either way up), and the envelope, bore and side faces are unchanged. The reason is cost: with all faces flat each ring cylinder carried 64 floor contacts and the Pool scene's physics step rose from about 0.1 ms to 1.7 ms of its 2.0 ms budget, because the no-slip pass (ADR-0005) grows with the square of the contacts on one body. With the recess it is about 0.6 ms (`step_cost.py` and `step_cost.txt` in the review folder; a benchmark, not a test). The no-slip setting is unchanged.

**Faint lines on the tops (note for reachy-tabletop-ai#84).** In close renders the tops of the holed parts show faint lines where the heights change: radial seams on the ring cylinders, and lines on the holed blocks where the recessed ring and short walls meet the long walls. They are artefacts of the sim, not features of the printed parts, and a perception method that looks for 0.1 mm steps or fine edges on a top face will find them. The owner accepts them. Separately, **close** renders with shadows on show small patches on the holed blocks' tops around the bore; they go away with shadows off (`closeup_shadows_on_off.png`), so they are a shadow-rendering artefact. From the robot's `left_camera` at `board_view` no recessed surface shows through a full-height top face (0 pixels in 36 placements of the four holed designs, `hidden_surface_check.txt`).

**Step-cost guard** (D3). `tests/unit/test_part_set_scene.py` places each PART upright on a board cell and bounds its active contacts: solid block 4, holed block 8, solid cylinder 5, holed cylinder 32. It counts rather than times, so it does not depend on the machine's load.

Mass is stated once, on the body's inertial. Its inertia tensor is computed from the parts at one uniform density, so where parts overlap the overlap counts twice. For the ring cylinders it is within 5 % of an ideal annulus. For the holed blocks, where the bore ring lies largely inside the walls and draws mass inward, it is **3.7 % to 9.5 % below** a square prism with a round Ø25.4 bore (both held by tests). The total mass is exact.

For software that reads an object as one primitive: the planner's `SceneModel` treats a compound as its solid bounding box, bore and all (conservative for clearance), except that a grasp planner sees the object it is **grasping** through its checked outer envelope (box for the holed blocks, cylinder for the holed cylinders; `native_mujoco/OBJECT_MODEL.md`), and `truth.v1` reports its outer box or cylinder, chosen by `semantic_class`. `truth.v1` has **no hole field**; the design id carries it (third digit of `part<SHF>`).

## Willis's NSF part set (#255)

Owner decisions: Terrance, 2026-12-01 (#255, comment 7336804666; part of reachy-tabletop-ai#84). Ten bodies in `FWDCenterLabSivaPool.yaml`, one of each of ten designs. The set **joins** the PART set: the Pool scene now holds 63 objects, 40 of them manipulable (10 pool pieces, 16 PART, 10 NSF, 4 board pieces). `FWDCenterLabSiva.yaml` and every other scene are unchanged, and their compiled-model hashes are pinned unchanged by `tests/unit/test_nsf_part_set.py`.

### Source

| | |
|---|---|
| Author | Willis |
| File | `docs/input_3D_printer_files/nsf_blocks.stl` |
| STL SHA-256 | `0bce4cbba5d93a30bebb0b1b25fc0d58a8d766d59a06f2447fa87e71af318029` (2,122,984 bytes) |
| STL units | **mm** |
| Dated | 2026-11-30 |
| Published | **No.** The directory is in `.gitignore` (#217); the file was read only from the main checkout and was not copied. |
| Used for | The dimensions and volumes below, as recorded in #255. **Nothing in this repository is derived from the STL's triangles**: the two prism meshes are generated from the dimensions (below) and the other eight parts are primitives. |
| Licence | None recorded. |

### Parts

Ids follow the owner's decision: `NSF-<shape><height in cm>[-H]`, tag `nsf`. Footprint 49 mm; a hole is Ø30 mm, through, vertical. The scene also tags every one `part-set`, `pool`, `manipulable`, `pickable`.

| Id | Shape | Size (m) | Hole | Volume (cm³) | Mass (kg), **measured** (#256) | Family colour (**provisional**) | RGBA |
|---|---|---|---|---|---|---|---|
| NSF-CYL70 | cylinder | r 0.0245, h 0.070 | — | 131.9 | 0.03554 | violet #7D4099 | 0.49, 0.25, 0.60 |
| NSF-CYL70-H | cylinder | same | Ø0.030 | 82.5 | 0.03078 | violet | same |
| NSF-CYL90 | cylinder | r 0.0245, h 0.090 | — | 169.7 | 0.04289 | violet | same |
| NSF-CYL90-H | cylinder | same | Ø0.030 | 106.1 | 0.03863 | violet | same |
| NSF-BLK70 | block | 0.049 × 0.049 × 0.070 | — | 168.1 | 0.04491 | teal #148F94 | 0.08, 0.56, 0.58 |
| NSF-BLK70-H | block | same | Ø0.030 | 118.6 | 0.04109 | teal | same |
| NSF-BLK90 | block | 0.049 × 0.049 × 0.090 | — | 216.1 | 0.05197 | teal | same |
| NSF-BLK90-H | block | same | Ø0.030 | 152.5 | 0.04708 | teal | same |
| NSF-TRI70 | right-isosceles prism | legs 0.049, h 0.070 | — | 84.0 | 0.02629 | magenta #D94080 | 0.85, 0.25, 0.50 |
| NSF-TRI90 | right-isosceles prism | legs 0.049, h 0.090 | — | 108.0 | 0.03234 | magenta | same |

- **Colours are provisional, pending Willis** (owner decision 2026-12-01): one per shape family, chosen to be distinct from the four PART family colours (CIELAB ΔE76 ≥ 25 from each) and from each other (≥ 40); `tests/unit/test_nsf_part_set.py` pins both. Changing them is a one-line edit to `COLOURS` in `scripts/make_nsf_parts.py`.
- **Mass is measured** (#256): Willis's print weights, items 1–10; see *Measured masses* below. The synthetic scheme (0.150–0.270 kg, capped at 0.270 kg) that #255 used no longer applies to these parts.
- **Friction:** block and prism 0.8, cylinder 0.75 (torsional 0.01, rolling 0.001), as the PART set.
- **Holed parts are compound primitives** (#212's mechanism). A cylinder's bore is a 16-sided ring of boxes between r 15 mm and r 24.5 mm; a block's is four walls and an inner ring, so the bore is round, not square. Every other ring segment is 0.1 mm short at each end, which keeps the end-face contact count inside the guard (≤ 32 for a holed cylinder, ≤ 8 for a holed block). The hole is tested by ray: Ø30 clear, full height.
- **The prisms are the only meshes**: `scenes/meshes/nsf_tri70.obj` and `nsf_tri90.obj`, 12 vertices each (about 1 kB), written by `scripts/make_nsf_parts.py` and marked `GENERATED`; a test regenerates them and compares. Origin at the bounding-box centre, metres, z up. Each of the six corners is cut **0.3 mm**: MuJoCo gives a convex mesh with a three-cornered flat end only two contacts against the floor plane, so the plain prism rocked and crept (0.9 mm in 30 s in the pool scene, 11 mm in a bare model); with six corners it gets three contacts and rests (≤ 0.1 mm, like every other part). The cut shrinks the 49 mm legs by 0.21 mm (limit 0.5) and the volume by 0.02 %. On a board (a box) the plain triangle was already stable; `test_no_parked_part_creeps_on_the_floor` keeps the floor case honest.
- **Parking:** the pool area is y = +1.35 m (blocks and prisms, x = 0.15 … 1.15 m, 0.20 m apart) and y = −1.35 m (cylinders, x = 0.15 … 0.75 m): off the table, outside the arm's reach, clear of every existing object. 337 active contacts when parked, against 239 before and the 350 limit (`tests/unit/test_nsf_part_set.py`).
- **Variants:** `FWDCenterLabSivaPoolBlack.yaml` lists the ten ids, matte black. `FWDCenterLabSivaPoolRandom.yaml` now repaints every `part-set` object (26: the 16 PART and the 10 NSF) from its unchanged four-colour palette, by the same recorded seed, so the NSF parts take PART colours there. `scripts/make_part_colour_scene.py` is unchanged in use. These three scenes, and the E1 children, therefore change compiled-model hash by design.
- **Consumers.** `truth.v1` has only box and cylinder, so a prism is reported as its **bounding box** with `semantic_class: prism` (reachy-tabletop-ai#84 should read that field). The planner and awareness model read a prism as its bounding box (clearance is conservative). **The grasp planners refuse a prism** with a stated reason; no grasp has been designed for it. `placement.reshape` refuses to resize a mesh (colour and mass only).

Rendered frames, one stereo pair at `gaze.BOARD_VIEW` and the parked rows: `docs/reviews/2026-12-02-nsf-parts-255/`.

## Measured masses (#256)

Source: `docs/input_3D_printer_files/weights_and_rules.xlsx` (gitignored, not committed; SHA-256 `e46ac2ceaa57daf3985408e241c0bac90f5a3906e494beb1cecfddb8966977cb`; its CSV export `weights and rules(Sheet1).csv`, SHA-256 `69cb7bbd8e61e20a974164d31f8fdf28c18f4d0fdc721bf64a8fc2d6f00d97fc`). Date 2026-11-30, measured by Willis, printed PLA. The coding agent weighed nothing; it read the file. Owner decisions: 2026-12-02, posted on #256.

| Item | Spreadsheet label | Weight (g) | Scene object(s) |
|---|---|---|---|
| 1 | tall square block solid | 51.97 | `NSF-BLK90` |
| 2 | tall square block hole | 47.08 | `NSF-BLK90-H` |
| 3 | short square block solid | 44.91 | `NSF-BLK70` |
| 4 | short square block hole | 41.09 | `NSF-BLK70-H` |
| 5 | tall cylinder solid | 42.89 | `NSF-CYL90` |
| 6 | tall cylinder hole | 38.63 | `NSF-CYL90-H` |
| 7 | short cylinder solid | 35.54 | `NSF-CYL70` |
| 8 | short cylinder hole | 30.78 | `NSF-CYL70-H` |
| 9 | tall triangle solid | 32.34 | `NSF-TRI90` |
| 10 | short triangle solid | 26.29 | `NSF-TRI70` |
| 11 | original cylinder solid | 24.74 | `pool_cyl_1`–`pool_cyl_5` (owner's mapping) |
| 12 | original square block solid | 22.49 | `pool_box_1`–`pool_box_5` (owner's mapping) |

- **Mapping.** Items 1–10 are the NSF set: "short" = 70 mm, "tall" = 90 mm; square block → `NSF-BLK`, cylinder → `NSF-CYL`, triangle → `NSF-TRI`, "hole" → `-H`. Evidence (owner): the ten items match the NSF set's ten designs one to one (only that set has triangles), and the weights fit it (tall/short block 1.16× against a 1.29× volume ratio, implied densities 0.24–0.37 g/cm³; the 25.4/69.85 mm PART set would need a 2.75× volume ratio and 0.73 g/cm³). Items 11–12 → the pool pieces is the **owner's mapping**, recorded as such; one weighed piece stands for all five of its kind.
- **Scene mass = measured weight** (kg = g / 1000, exact to 0.01 g). The PART set (#212) keeps its synthetic masses, labelled synthetic.
- **Inertia** comes from each part's own geometry at one **uniform density**, scaled to the measured mass (MuJoCo for primitives and the prism meshes; `scene_compiler._compound_inertial` for the holed parts). This is an assumption: printed infill makes the real density non-uniform.
- **Provenance per value** is machine-readable in `scenes/mass_provenance.json` (basis measured/synthetic, source file and hash, item, mapping); `tests/unit/test_measured_masses.py` checks it against the scene and against the table above.
- **Checked in-process with the new masses** (no live run, no pick/place/release flight in #256): every NSF part and `pool_box_1`/`pool_cyl_1` rest stably on a board cell for 2 s, and no parked manipulable creeps on the floor in 20 s (`tests/unit/test_nsf_part_set.py`). Pool-piece behaviour in the existing flights is checked when the recovery chain resumes.
- **Compiled-model hashes.** The Pool scene and its children (Black, Random, the E1 boards) change by design; every scene that does not hold these objects keeps its hash (`test_existing_scenes_compile_to_the_same_text_as_before`). The REST contact baseline (`src/reachy_ai/tasks/recovery/rest_contact_baseline.json`, #213) was re-measured on the new Pool scene: forces unchanged (r_forearm 5.122891 N, thumb 0 N), only its scene hash moved; the previous entry is kept in its `history`.

## Scene representation

`FWDCenterLabMCC.yaml` is the authoritative inherited geometry: can radius 0.033 m, cylinder length 0.122 m. `FWDCenterLabSiva.yaml` and `FWDCenterLabSivaPool.yaml` inherit it. The can centre on the 0.740 m board is 0.801 m; its floor-resting pool centre is 0.061 m. Generated B1/B3 board placements must use the new half-height too.

The existing 6 cm pointing clearance consequently gives an 18.2 cm hover above the board for this can, rather than 17.5 cm. No clearance threshold, motion rule, friction, mass or gripper geometry is changed.

## Historical results and remaining work

Historical reviews, sealed evidence, pinned worktrees and generated image datasets describe their original geometry and remain unchanged. Reproduce them at their recorded commit; do not interpret their old clearance or hover results as a validation of the taller can. The source-scene change also affects new renders of the detector scene; an old generated dataset remains the old version and is not silently regenerated here.

Issue #42's dimensional uncertainty is resolved by this confirmation; the source correction still needs to land through the repository's normal review process. Issue #55's grasp reliability is separate and remains open. This change does not validate grasping, force calibration, physical accuracy, or return motion, and does not resume the tabled comparison.

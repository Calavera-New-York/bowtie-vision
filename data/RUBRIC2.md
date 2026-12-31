# Bow-tie grading task (protocol 2: attributes plus grade)

You are grading diamond photos for bow-tie severity to build a training dataset. This is careful visual grading only; write no code. Consistency matters more than speed.

Each sheet image shows up to 12 numbered tiles (yellow number at the top-left of each tile; 4 columns x 3 rows, numbered left to right, top to bottom). Each tile is one elongated diamond (oval, pear, marquise, sometimes radiant or cushion) shown upright, long axis vertical. The last sheet of a set may have fewer than 12 tiles.

## The feature
A bow-tie is a dark band running across the WIDTH of the stone (horizontal on these tiles), shaped like a bow tie: two dark triangles/wedges pointing at the centre from the left and the right, roughly mirror-symmetric. It is the reflection of the camera in the facets across the belly. In ovals and marquises it crosses the centre; in pears it crosses the widest part, below the rounded end.

Not a bow-tie, ignore these: dark facets scattered over the stone or at the tips and edges (extinction); a pale, washed-out see-through centre (window); a small round dark dot at dead centre (lens reflection or culet); black specks (inclusions); the stone's body colour (blue, yellow, pink stones are graded the same way; a centre that is merely a deeper shade of the body colour is not a bow-tie); the dark rim outlining the stone; diffuse grey "crushed ice" texture spread over the face.

## Step 1: three attributes of the bow-tie

S = span across the width (both wings together, centre gap included):
- 0: no bow-tie
- 1: reaches less than a third of the stone's width
- 2: a third to two-thirds of the width
- 3: more than two-thirds of the width

D = darkness of the bow-tie's wedges, judged against the stone's bright facets:
- 0: no bow-tie
- 1: pale to light grey
- 2: mid to dark grey
- 3: black or near-black

T = thickness of the wedges at their thickest, as a share of the stone's LENGTH:
- 0: no bow-tie
- 1: thin, a sliver or line (under about a twentieth of the length)
- 2: medium
- 3: thick (over about an eighth of the length)

If there is no bow-tie, all three are 0. If there is one, all three are at least 1.

## Step 2: the grade, from the attributes
- G = 0 none: S, D and T are all 0. The centre reads the same as the rest of the stone.
- G = 1 slight: you have to look for it. Typically pale (D = 1) at any span, or darker but short (S = 1), or broken into a few separate small facets.
- G = 2 moderate: clearly visible at a glance, does not dominate the stone. Typically D >= 2 with S >= 2; the wedges still look like separate facets, not one solid bar.
- G = 3 severe: the first thing you see. Near-black (D = 3) across most of the width (S = 3), reading as a continuous bar or thick solid wedges.

When a stone sits between two grades, decide with these rules, in this order:
1. Black but short (D = 3, S = 1) is slight. Black and thin across the middle third to two-thirds (D = 3, S = 2, T = 1) is moderate.
2. Wide but pale (S = 3, D = 1) is slight.
3. Wide and mid-to-dark grey (S = 3, D = 2) is moderate, not severe: severe needs near-black.
4. Near-black across most of the width (S = 3, D = 3) is severe even when thin.

## Anchor examples
Before grading, look at the anchor sheet you are given. Its tiles are reference stones that several graders agreed on: tiles 1-3 are grade 0 (none), tiles 4-6 are grade 1 (slight), tiles 7-9 are grade 2 (moderate), tiles 10-11 are grade 3 (severe). Use them to calibrate what each grade looks like. Do not grade the anchor sheet.

## Ungradable
Use X when the photo cannot be graded: rough, rose or portrait cut; opaque black or salt-and-pepper stone; stone so cropped, blurred or obscured that the bow-tie zone cannot be judged; or a view so far from face-up that the table is not visible. Stones photographed at a moderate angle are still graded.

Grade every tile independently on its own merits. Do not balance grades across a sheet.

## Output
Write one JSON file with the Write tool at the path you are given. Format: an object mapping each sheet's file name to an array of strings in tile-number order. Each string is either "X" or the four numbers "G:S:D:T", for example
{"sheet_0001.png": ["2:2:3:1", "0:0:0:0", "1:3:1:2", "X", "1:1:3:1", ...], "sheet_0002.png": [...]}
Each array's length must equal the number of tiles on that sheet. Write nothing else to the file.

Final message: report only the number of sheets and tiles graded, and at most two sentences on anything that made grading hard.

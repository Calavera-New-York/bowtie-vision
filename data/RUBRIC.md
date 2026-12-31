# Bow-tie grading task

You are grading diamond photos for bow-tie severity to build a training dataset. This is careful visual grading only; write no code. Consistency matters more than speed.

Each sheet image shows up to 12 numbered tiles (yellow number at the top-left of each tile; 4 columns x 3 rows, numbered left to right, top to bottom). Each tile is one elongated diamond (oval, pear, marquise) shown upright, long axis vertical. The last sheet of a set may have fewer than 12 tiles.

## The feature
A bow-tie is a dark band running across the WIDTH of the stone through its centre (horizontal on these tiles), shaped like a bow tie: two dark triangles/wedges pointing at the centre from the left and the right. Grade only that feature.

Ignore: dark facets scattered elsewhere; dark tips; dark patches above or below the centre along the long axis; black specks (inclusions); the stone's body colour (blue, yellow, pink stones are graded the same way); the dark rim outlining the stone.

## Grades
- 0 = none. No darker band across the centre; the centre zone is about as bright as the rest of the stone.
- 1 = slight. A faint or small bow-tie: light-to-mid grey wedges, or dark only in a few small facets hugging the centre. You notice it only when looking for it.
- 2 = moderate. A clearly visible bow-tie: distinctly dark wedges on both sides, noticeable at a glance, but not dominating the stone.
- 3 = severe. A dark, near-black band spanning most of the width (over two-thirds); the first thing you see.
- X = cannot be graded. Rough, rose or portrait cut; stone so cropped, blurred or obscured that the centre cannot be judged; or a view so far from face-up that the table is not visible.

## Tie-break rule (use it whenever darkness and width disagree)
Judge by the AREA of clearly dark facets inside the bow-tie zone relative to the stone's width:
- small dark facets close to the centre, under about a third of the width: 1, even if they are black;
- wide but only pale-grey wedges that you have to look for: 1; wide and obvious at a glance: 2;
- dark wedges spanning roughly a third to two-thirds of the width: 2;
- dark across more than two-thirds of the width: 3.

Stones photographed at a moderate angle should still be graded as long as the centre of the stone is visible. Use X only when you really cannot judge.

Grade every tile independently on its own merits. Do not balance grades across a sheet and do not let neighbouring tiles influence each other.

## Output
Write one JSON file with the Write tool at the path you are given. Format: an object mapping each sheet's file name to an array of grade strings in tile-number order, for example
{"sheet_0001.png": ["2","0","1","X","1","0","2","1","1","0","3","1"], "sheet_0002.png": [...]}
Each array's length must equal the number of tiles on that sheet. Write nothing else to the file.

Final message: report only the number of sheets and tiles graded, and at most two sentences on anything that made grading hard.

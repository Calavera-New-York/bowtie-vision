# Bow-tie grading task (protocol 3: frame strips, persistence and ranking)

You are grading diamonds for bow-tie severity to build a training dataset. This is careful visual grading only; write no code. Consistency matters more than speed.

Each sheet image shows up to 7 numbered rows (yellow number at the left of each row). Each row is ONE diamond seen in five frames of its 360 video: the middle frame is the supplier's face-up photo, the two frames to its left and the two to its right show the same stone turned a little further each way (about 14 and 28 degrees). A blank tile means that frame was unusable; grade from the frames that are there. The last sheet of a set may have fewer than 7 rows.

## The feature
A bow-tie is a dark band running across the WIDTH of the stone (horizontal on these tiles), shaped like a bow tie: two dark triangles/wedges pointing at the centre from the left and the right, roughly mirror-symmetric. It is the reflection of the camera in the facets across the belly. In ovals and marquises it crosses the centre; in pears it crosses the widest part, below the rounded end.

Not a bow-tie, ignore these: dark facets scattered over the stone or at the tips and edges (extinction); a pale, washed-out see-through centre (window); a small round dark dot at dead centre; black specks (inclusions); the stone's body colour (blue, yellow, pink stones are graded the same way); the dark rim outlining the stone; diffuse grey "crushed ice" texture spread over the face. As a stone turns, one side naturally darkens: darkness on one side only in the outer frames is not a bow-tie.

## What matters: persistence
In the trade a bow-tie is a defect when it stays as the stone moves. A dark bow-tie that shows in the face-up frame and fades as soon as the stone turns is far less of a problem than a bow-tie that sits there in every frame. Judge the stone as a buyer rocking it in their hand would.

## Step 1: two numbers per stone

P = persistence across the five frames:
- 0: no bow-tie in any frame
- 1: a bow-tie in one or two frames only, gone or nearly gone in the others
- 2: a bow-tie in most frames, clearly weaker in some
- 3: a bow-tie in every frame at close to full strength

G = overall severity, the grade a buyer would give after rocking the stone:
- 0 none: no bow-tie worth the name in any frame.
- 1 slight: you have to look for it; pale or short wherever it appears, or clearly visible in a single frame only.
- 2 moderate: clearly visible at a glance in most frames without dominating the stone; or dark and wide but only in some frames.
- 3 severe: near-black across most of the width and still there in every frame, the first thing you see however the stone is turned.

Rules for stones between grades:
1. A bow-tie that would be severe in the middle frame but is gone in the turned frames is moderate.
2. A bow-tie that is only mid-grey but sits unchanged in all five frames is moderate, not slight.
3. Severe needs both near-black and persistent.

## Step 2: rank the stones on the sheet
After grading, order the stones on the sheet from the LEAST severe bow-tie to the MOST severe, using the same persistence-aware judgement. Every gradable stone must appear exactly once; no ties: when two stones have the same grade, decide which one you would rather not own. Leave ungradable stones out of the ranking.

## Ungradable
Use X when the stone cannot be graded: rough, rose or portrait cut; opaque black or salt-and-pepper stone; the middle frame so cropped, blurred or obscured that the bow-tie zone cannot be judged; or frames that are plainly not the same stone seen face-up. A stone with one or two bad outer frames is still graded.

## Output
Write one JSON file at the path you are given. Format: an object mapping each sheet's file name to an object with two fields:
- "grades": array of strings in row-number order, each "X" or "G:P"
- "rank": array of row numbers, least severe first, most severe last (gradable rows only)
For example
{"strip_0001.png": {"grades": ["2:3", "0:0", "1:1", "X", "1:2", "3:3", "0:0"], "rank": [7, 2, 3, 5, 1, 6]}, "strip_0002.png": {...}}
The "grades" array's length must equal the number of rows on that sheet. The ranking must be consistent with the grades (a stone with a higher G never ranks below one with a lower G). Write nothing else to the file.

Final message: report only the number of sheets and stones graded, and at most two sentences on anything that made grading hard.

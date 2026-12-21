# Placing one 360° round in an earlier one

`insv_rounds` finds where a dual-fisheye round lies in an earlier round of
the same building, from the images alone: no markers and no start position.
Both rounds are `gsplat_photos --insv` runs with the IMU's metric scale
([photos_to_splat.md](photos_to_splat.md#360-cameras)). Use it to place a
re-scan of a few rooms in a round whose place is already known.

```bash
R="cargo run --release -p visloc-gsplat-train --features gpu,euroc --example insv_rounds --"
$R map runs/first first.map
$R map runs/second second.map
$R match first.map second.map placement.json
```

## The map

`map` keeps the run's landmarks with one SIFT descriptor each, the frames'
poses, and which frame sees which landmark. It is all `match` reads, so the
images can be deleted afterwards. `map` itself needs the lens faces in
`RUN/images`. When those are gone, `--frames DIR --video V --lens-dir DIR`
cuts them again from `DIR/lens0` and `DIR/lens1`.

SIFT runs again on the faces, and each observation in the model must be
found at its place. `map` stops when fewer than 80% are: the faces are then
not the ones the model was made from.

## The match

Each query frame is localized on its own. Retrieval picks the base frames
that look like it (`--retrieve`, default 10), its descriptors are matched to
the landmarks those see, and RANSAC solves the pose of all ten lens faces as
one rig. A frame counts as localized with 30 inliers. Every localized frame
then votes for one rigid transform between the rounds.

`placement.json` (`visloc.round-match/v1`) holds:

- `accepted`, and in `reasons` why not: `nothing_recognized`,
  `no_solid_stretch` or `frames_disagree`.
- `base_from_query`: the rotation (`w x y z`) and the translation in metres.
  It is written for a refused match too, so read `accepted` first.
- `base_per_query_scale`: how much the two metric scales differ. It is only
  reported; the transform does not stretch the query. `null` when the
  agreeing frames cover too little ground to tell.
- `rms_m`, the frame counts, and every frame's inliers under `each`.

## When it says no

A match is accepted when

- at least 80% of all frames in some 10 s stretch agree within 0.25 m and
  3°, counting the frames that were not localized, and
- at most 30% of the localized frames disagree.

`--seconds-per-frame` (default 0.5) says how far apart the frames are.

The number of inliers alone does not settle it. Storeys of one building look
alike, and frames from a storey the base lacks can be localized on the one
below, dozens of inliers each, in agreement with one another. They are
scattered among frames that recognize nothing, which is what the stretch
catches.

The price is that a true match with little overlap can be refused. Even an
accepted one is a proposal: check it against what else is known, such as the
storey. Rounds from a different building with similar rooms have not been
tested.

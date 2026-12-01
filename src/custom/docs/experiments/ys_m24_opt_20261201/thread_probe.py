"""Evaluation only: per-view scoring time and score change at different torch thread counts."""
import json, sys, time
import torch
from custom import vlm
from custom.mission_4.room_scoring import score_room_image
model, processor, name, attention, load = vlm._load_local_model()
score = vlm._description_scorer(model, processor, name)
paths = sys.argv[1:]
out = {}
for threads in (4, 6, 8, 4):
    torch.set_num_threads(threads)
    cache = {}
    t = time.monotonic(); score_room_image(paths[0], score, cache); first = time.monotonic() - t  # includes neutral
    rows = []
    for p in paths[1:]:
        t = time.monotonic(); r = score_room_image(p, score, cache); rows.append((time.monotonic() - t, r['scores']))
    out.setdefault(threads, []).append({'first_with_neutral': first, 'views': rows})
    print(threads, round(first, 1), [round(s, 1) for s, _ in rows], flush=True)
base = out[4][0]['views']
for threads in (6, 8):
    d = max(abs(a[1][k] - b[1][k]) for a, b in zip(base, out[threads][0]['views']) for k in a[1])
    print('threads', threads, 'max score difference vs 4', d)

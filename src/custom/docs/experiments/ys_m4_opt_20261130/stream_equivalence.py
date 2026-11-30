"""Evaluation only: streaming RoomWorker vs batch _local_batch on the same saved images."""
import json, sys, time
from pathlib import Path
from PIL import Image
from custom import vlm

out = Path(sys.argv[1]); dirs = [Path(d) for d in sys.argv[2:]]
report = []
for d in dirs:
    paths = [str(d / f'view-{i}.png') for i in range(3)]
    t = time.monotonic(); batch = vlm._local_batch(paths); tb = time.monotonic() - t
    images = [Image.open(p).convert('RGB') for p in paths]
    t = time.monotonic(); w = vlm.RoomWorker()
    try:
        w.warm(images[0].size)
        tickets = [w.submit(im) for im in images]
        stream = w.collect(tickets, timeout=600)
    finally:
        w.close()
    ts = time.monotonic() - t
    diff = max(abs(a['scores'][k] - b['scores'][k]) for a, b in zip(batch, stream) for k in vlm.ROOM_LABELS)
    rec = {'dir': str(d), 'batch_seconds': tb, 'stream_seconds': ts, 'max_score_difference': diff,
           'same_labels': [a['label'] for a in batch] == [b['label'] for b in stream],
           'batch_assignment': vlm.assign_rooms(batch, .25), 'stream_assignment': vlm.assign_rooms(stream, .25),
           'stream_events': w.events, 'stream_inference_seconds': [b['inference_seconds'] for b in stream]}
    report.append(rec)
    print(d, round(tb, 1), round(ts, 1), diff, rec['same_labels'], rec['batch_assignment'][0] == rec['stream_assignment'][0], flush=True)
out.write_text(json.dumps(report, indent=2))

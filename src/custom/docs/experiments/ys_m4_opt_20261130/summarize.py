"""Summarize mission 4 evaluation records: verdicts, phases, VLM timing, recoveries."""
import json, sys
from pathlib import Path

for run in sys.argv[1:]:
    for rec in sorted(Path(run).glob('*/record.json')):
        r = json.loads(rec.read_text())
        o = r.get('official_result', {})
        for m in o.get('missions', []):
            d = m.get('data', {}) or {}
            ph = d.get('phase_seconds') or {}
            obs = d.get('vlm_observations') or []
            inf = [round(v.get('inference_seconds', 0), 1) for ob in obs for v in (ob.get('views') or [ob])]
            judge = m.get('judge') or m.get('detail') or ''
            print(f"{Path(run).name}/{rec.parent.name} M{m.get('mission')} {'PASS' if m.get('success') else 'FAIL'} "
                  f"{m.get('seconds')} rooms={d.get('rooms')} truth={r['case'].get('room_order')} "
                  f"err={d.get('error')} stage={d.get('failed_stage')} recov={len(d.get('pose_recoveries') or [])} "
                  f"retries={len(d.get('vlm_retries') or [])} inf={inf}")
            if ph:
                keys = list(ph); prev = 0.; parts = []
                for k in keys:
                    parts.append(f"{k}+{ph[k]-prev:.1f}"); prev = ph[k]
                print('    ' + ' '.join(parts))

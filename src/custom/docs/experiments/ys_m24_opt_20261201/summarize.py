"""Summarize Mission 1/2/4 evaluation records: verdicts, phases (deltas), stop errors, VLM timing."""
import json, sys
from pathlib import Path

for run in sys.argv[1:]:
    for rec in sorted(Path(run).glob('*/record.json')):
        r = json.loads(rec.read_text())
        for m in r.get('official_result', {}).get('missions', []):
            d = m.get('data') or {}
            ph = d.get('phase_seconds') or {}
            extra = ''
            if m['mission'] == 4:
                obs = d.get('vlm_observations') or []
                inf = [round(v.get('inference_seconds', 0), 1) for ob in obs for v in (ob.get('views') or [ob])]
                extra = f"rooms_ok={d.get('rooms') == r['case'].get('room_order')} order={d.get('survey_order')} recov={len(d.get('pose_recoveries') or [])} inf={inf}"
            if m['mission'] == 2:
                chk = [c.get('summary') for c in (m.get('checks') or [])]
                extra = f"check={chk}"
            print(f"{Path(run).name}/{rec.parent.name} M{m['mission']} {'PASS' if m.get('success') else 'FAIL'} "
                  f"{m.get('seconds')} err={d.get('error')} {extra}")
            if ph:
                prev = 0.; parts = []
                for k, v in ph.items():
                    parts.append(f"{k}+{v-prev:.1f}"); prev = v
                print('    ' + ' '.join(parts))
        rtf = [l.split('RTF=')[1].strip() for l in (rec.parent / 'simulator.log').read_text(errors='ignore').splitlines() if 'RTF=' in l]
        print(f"    RTF {rtf[-1] if rtf else '?'}")

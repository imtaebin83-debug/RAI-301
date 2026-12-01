"""Compact per-run evidence for ys_m4_two_room_20261201 (verdicts, early decision, phases, hashes)."""
import glob, json, sys
from pathlib import Path
D, out = Path(sys.argv[1]), Path(sys.argv[2])
rows = []
for run in ('tworoom_m4', 'tworoom_m4_repeat'):
    for f in sorted(glob.glob(str(D / run / '*' / 'record.json'))):
        r = json.load(open(f))
        log = Path(f).with_name('simulator.log').read_text(errors='ignore')
        rtf = [l.split('RTF=')[1].strip() for l in log.splitlines() if 'RTF=' in l]
        e = {'run': run, 'case': r['case'], 'code': 'd1262aa', 'recorded_commit': r.get('commit'),
             'rtf': rtf[-1] if rtf else None, 'total': r['official_result']['total'], 'missions': []}
        for m in r['official_result']['missions']:
            d = m.get('data') or {}
            e['missions'].append({
                'mission': m['mission'], 'success': m['success'], 'seconds': m['seconds'],
                'checks': [c.get('summary') for c in m.get('checks') or []], 'rooms': d.get('rooms'),
                'early_decision': d.get('early_decision'), 'room_assignment': d.get('room_assignment'),
                'phase_seconds': d.get('phase_seconds'), 'survey_order': d.get('survey_order'),
                'pose_recoveries': len(d.get('pose_recoveries') or []),
                'vlm_inference_seconds': [round(v.get('inference_seconds', 0), 2)
                                          for o in d.get('vlm_observations') or [] for v in (o.get('views') or [o])]})
        e['custom_code_sha256'] = {k: v for k, v in r.get('code_sha256', {}).items()
                                   if k.startswith(('custom/mission_4/', 'custom/vlm.py'))}
        rows.append(e)
out.write_text(json.dumps(rows, indent=1))
m4 = [m for e in rows for m in e['missions'] if m['mission'] == 4]
print(len(rows), 'records;', sum(m['success'] for m in m4), '/', len(m4), 'M4 PASS;',
      sum(bool(m['early_decision']) for m in m4), 'early decisions;',
      'respawns', sum(e['total'].get('respawns', 0) for e in rows))

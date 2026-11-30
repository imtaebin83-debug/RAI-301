"""Compact per-run evidence for ys_m4_opt_20261130 (verdicts, phases, VLM timings, hashes)."""
import json, sys
from pathlib import Path
D = Path(sys.argv[1]); out = Path(sys.argv[2])
runs = {'baseline_attempt1': 'baseline code 9f6d61a; rooms-0 valid, rooms-2 interrupted and discarded',
        'baseline': 'baseline code 9f6d61a (integration 58e43dd + phase timing)',
        'stream': 'candidate f25e2c1 (streaming VLM + 12 s camera wait)',
        'final6': 'candidate 74c22e7 (+ early camera subscription)',
        'chain': 'candidate 74c22e7 with Mission 2 from opt/m2-ys-20261130 (8e4c89c) overlaid'}
summary = []
for run, note in runs.items():
    for rec in sorted((D / run).glob('*/record.json')):
        r = json.loads(rec.read_text())
        entry = {'run': run, 'note': note, 'case': r['case']['id'], 'commit': r.get('commit'),
                 'interrupted': r.get('interrupted'), 'missions': []}
        for m in r.get('official_result', {}).get('missions', []):
            d = m.get('data') or {}
            obs = d.get('vlm_observations') or []
            entry['missions'].append({
                'mission': m['mission'], 'success': m['success'], 'seconds': m.get('seconds'),
                'rooms': d.get('rooms'), 'truth': r['case'].get('room_order'),
                'error': d.get('error'), 'failed_stage': d.get('failed_stage'),
                'phase_seconds': d.get('phase_seconds'),
                'pose_recoveries': len(d.get('pose_recoveries') or []),
                'vlm_retries': len(d.get('vlm_retries') or []),
                'runner_up_margin': (d.get('room_assignment') or {}).get('runner_up_margin'),
                'vlm_inference_seconds': [round(v.get('inference_seconds', 0), 2)
                                          for ob in obs for v in (ob.get('views') or [ob])],
                'vlm_worker': sorted({v.get('worker', 'batch') for ob in obs for v in (ob.get('views') or [ob])})})
        entry['custom_code_sha256'] = {k: v for k, v in r.get('code_sha256', {}).items()
                                       if k.startswith(('custom/mission_2/', 'custom/mission_4/', 'custom/vlm.py'))}
        summary.append(entry)
out.write_text(json.dumps(summary, indent=1))
print(len(summary), 'records')

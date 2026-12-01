"""Compact per-run evidence for ys_m24_opt_20261201 (verdicts, phases, stop errors, VLM timing, hashes)."""
import json, sys
from pathlib import Path
D = Path(sys.argv[1]); out = Path(sys.argv[2])
runs = {
    'probe_m4': ('ce4d17c', 'candidate 1: travel 0.5, entry 0.35, turn 0.6, nearer-end survey, 8-thread last view'),
    'probe_m2': ('ce4d17c', 'candidate 1'),
    'base_trans_m4': ('dc0ddd5', 'old code (pushed M2 8e4c89c + M4 27cf8a5) + transition cases'),
    'base_trans_m2': ('dc0ddd5', 'old code + transition cases'),
    'cand_trans_m4': ('ce4d17c', 'candidate 1'), 'cand_trans_m2': ('ce4d17c', 'candidate 1'),
    'cand_m4': ('ce4d17c', 'candidate 1'), 'cand_m2': ('ce4d17c', 'candidate 1'),
    'cand2_m2': ('1661505', 'candidate 2: + M2 survey y 20.15, empty-heading give-up, approach 0.45'),
    'fast06_m4': ('dc860ab', 'candidate 2 + travel 0.6 (probe)'), 'fast06_m2': ('dc860ab', 'candidate 2 + travel 0.6 (probe)'),
    'fast06_m4_all': ('dc860ab', 'candidate 2 + travel 0.6'), 'fast06_m2_all': ('dc860ab', 'candidate 2 + travel 0.6'),
    'six': ('5f35632', 'final: six-mission chain M1-M6 (all-six-blue)'),
}
summary = []
for run, (commit, note) in runs.items():
    for rec in sorted((D / run).glob('*/record.json')):
        r = json.loads(rec.read_text())
        log = (rec.parent / 'simulator.log').read_text(errors='ignore')
        rtf = [l.split('RTF=')[1].strip() for l in log.splitlines() if 'RTF=' in l]
        entry = {'run': run, 'code': commit, 'note': note, 'case': r['case'], 'recorded_commit': r.get('commit'),
                 'rtf': rtf[-1] if rtf else None,
                 'total': r.get('official_result', {}).get('total'), 'missions': []}
        for m in r.get('official_result', {}).get('missions', []):
            d = m.get('data') or {}
            obs = d.get('vlm_observations') or []
            entry['missions'].append({
                'mission': m['mission'], 'success': m['success'], 'seconds': m.get('seconds'),
                'checks': [c.get('summary') for c in (m.get('checks') or [])],
                'error': d.get('error'), 'failed_stage': d.get('failed_stage'),
                'phase_seconds': d.get('phase_seconds'), 'survey_order': d.get('survey_order'),
                'rooms': d.get('rooms'), 'pose_recoveries': len(d.get('pose_recoveries') or []),
                'vlm_inference_seconds': [round(v.get('inference_seconds', 0), 2) for ob in obs for v in (ob.get('views') or [ob])],
                'runner_up_margin': (d.get('room_assignment') or {}).get('runner_up_margin')})
        entry['custom_code_sha256'] = {k: v for k, v in r.get('code_sha256', {}).items()
                                       if k.startswith(('custom/mission_2/', 'custom/mission_4/', 'custom/vlm.py'))}
        summary.append(entry)
out.write_text(json.dumps(summary, indent=1))
print(len(summary), 'records')

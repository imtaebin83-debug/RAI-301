"""Evaluation only: would a two-room classroom decision have been right on saved Mission 4 surveys?

Uses the per-room scores recorded by the real runs (no model re-run, no controller change).
For each survey and each visiting direction (north->south, south->north), assign labels to the
first two visited rooms with the public one-of-each prior (6 ordered label pairs), and record the
runner-up margin and whether both labels (hence the implied third) are correct.
"""
import glob, itertools, json, sys
from pathlib import Path

LABELS = ('classroom', 'medical', 'cafeteria')
roots = sys.argv[2:]
out = Path(sys.argv[1])
surveys, seen = [], set()
for root in roots:
    for f in sorted(glob.glob(root + '/**/record.json', recursive=True)):
        try:
            r = json.load(open(f))
        except Exception:
            continue
        for m in (r.get('official_result') or {}).get('missions', []):
            d = m.get('data') or {}
            obs = d.get('vlm_observations') or []
            if m.get('mission') != 4 or len(obs) != 3:
                continue
            views = [(o.get('views') or [o])[0] for o in obs]   # full-frame view per room
            kind = views[0].get('score_kind')
            truth = r['case'].get('room_order')
            key = (m.get('started_at'), tuple(truth))
            if key in seen or not truth:
                continue
            seen.add(key)
            surveys.append({'record': f, 'kind': kind, 'truth': truth,
                            'cal': [v['scores'] for v in views],
                            'raw': [v.get('raw_scores') for v in views],
                            'retry': bool(d.get('vlm_retries'))})

def two_room(scores, first, second):
    ranked = sorted(((scores[first][a] + scores[second][b], (a, b))
                     for a, b in itertools.permutations(LABELS, 2)), reverse=True)
    return ranked[0][1], ranked[0][0] - ranked[1][0]

rows = []
for s in surveys:
    for name, (first, second) in (('N->S', (0, 1)), ('S->N', (2, 1))):
        for which in ('cal', 'raw'):
            sc = s[which]
            if not sc or any(x is None for x in sc):
                continue
            (a, b), margin = two_room(sc, first, second)
            ok = (a == s['truth'][first] and b == s['truth'][second])
            rows.append({'record': s['record'], 'kind': s['kind'], 'scores': which, 'direction': name,
                         'truth': s['truth'], 'pred': [a, b], 'correct': ok, 'margin': margin,
                         'classroom_visit': [first, second, 3 - first - second].index(s['truth'].index('classroom'))})
    s['independent_cal'] = [max(x, key=x.get) for x in s['cal']]
out.write_text(json.dumps({'surveys': surveys, 'rows': rows}, indent=1))

print('surveys', len(surveys), {k: sum(s['kind'] == k for s in surveys) for k in {s['kind'] for s in surveys}})
for kind in sorted({s['kind'] for s in surveys}):
    ss = [s for s in surveys if s['kind'] == kind]
    ind = sum(p == t for s in ss for p, t in zip(s['independent_cal'], s['truth']))
    three = sum(max(itertools.permutations(LABELS), key=lambda o: sum(s['cal'][i][o[i]] for i in range(3))) == tuple(s['truth']) for s in ss)
    print(f'\n[{kind}] surveys={len(ss)} independent labels {ind}/{3*len(ss)}  three-room joint {three}/{len(ss)}')
    for which in ('cal', 'raw'):
        for direction in ('N->S', 'S->N'):
            rs = [r for r in rows if r['kind'] == kind and r['scores'] == which and r['direction'] == direction]
            if not rs:
                continue
            wrong = sorted(round(r['margin'], 2) for r in rs if not r['correct'])
            right = sorted(round(r['margin'], 2) for r in rs if r['correct'])
            print(f'  {which} {direction}: correct {len(right)}/{len(rs)}; wrong margins {wrong}; '
                  f'smallest correct margins {right[:5]}')

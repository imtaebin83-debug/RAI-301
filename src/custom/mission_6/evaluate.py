"""Evaluation only: Mission 6 ball-placement cases for the official runner.

Without --run it prints the frozen case manifest. The mission controller never
imports this module or receives the scenario; the stock referee judges.

Development cases may be used for tuning. Evaluation cases are drawn once
from the public random area (main_config.yaml randomize.ball_region) with a
fixed seed and must not be used for tuning.

Example (after checking the GPU lock is free):
    python -m custom.mission_6.evaluate --run --case dev-default --output /tmp/m6-eval-<new>
"""
import argparse
import json
import random
from pathlib import Path

from custom.mission_2.evaluate import run_case

BALL_REGION = (7.25, 11.25, 5.5, 8.5)      # public randomize.ball_region
EVAL_SEED = 6061

DEVELOPMENT = {
    'dev-default': [9.25, 8.15],            # official default placement (north-wall case)
    'dev-south-west': [7.5, 5.7],
    'dev-south-east': [11.0, 5.7],
    'dev-north-west': [7.5, 8.3],
    'dev-north-east': [11.0, 8.3],
    'dev-centre': [9.25, 6.8],
}

# Recovery checks only, outside the public spawn area: where wide kicks left
# the ball against a side wall (12/14 t3 dev-default stopped at (12.60, 3.89)).
STRESS = {
    'wall-east-low': [12.60, 3.88],
    'wall-east-mid': [12.65, 6.0],
    'wall-west-low': [5.95, 3.9],
    'wall-west-mid': [5.95, 6.5],
    # Beside the goal, where the keeper knocked goal-bound balls (12/15 n1/n2).
    'goal-side-east': [12.78, 2.60],
    'goal-side-west': [5.72, 2.60],
    # Beside the goal off the wall, out of the keeper's reach (12/16 ev1 eval-0).
    'goal-side-east-inner': [12.14, 3.10],
    'goal-side-west-inner': [6.36, 3.10],
    # Resting in front of the goal, just outside the keeper's box (y <= 2.94).
    'mouth-west': [7.60, 3.12],
    'mouth-centre': [9.00, 3.12],
    'mouth-east': [10.20, 3.12],
}


def evaluation_balls(count=6):
    rng = random.Random(EVAL_SEED)
    x0, x1, y0, y1 = BALL_REGION
    return {f'eval-{i}': [round(rng.uniform(x0, x1), 2), round(rng.uniform(y0, y1), 2)]
            for i in range(count)}


def cases():
    values = [{'id': key, 'missions': [6], 'split': 'm6-development', 'ball_xy': xy}
              for key, xy in DEVELOPMENT.items()]
    values += [{'id': key, 'missions': [6], 'split': 'm6-evaluation', 'ball_xy': xy}
               for key, xy in evaluation_balls().items()]
    values += [{'id': key, 'missions': [6], 'split': 'm6-stress', 'ball_xy': xy}
               for key, xy in STRESS.items()]
    # Continuation from the classroom end pose of Mission 4 (no reset between).
    values.append({'id': 'chain-4-5-6-default', 'missions': [4, 5, 6], 'split': 'm6-continuation',
                   'ball_xy': DEVELOPMENT['dev-default']})
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--case', action='append', required=True,
                        help="case id, 'dev' for all development cases or 'eval' for all evaluation cases")
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    groups = {'dev': 'm6-development', 'eval': 'm6-evaluation', 'stress': 'm6-stress'}
    selected = [c for c in cases() if c['id'] in args.case or c['split'] in
                {groups[g] for g in args.case if g in groups}]
    if not selected:
        parser.error('unknown Mission 6 case')
    if not args.run:
        print(json.dumps(selected, indent=2))
        return
    if args.output is None:
        parser.error('--output is required for actual execution')
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    records = []
    for case in selected:
        record = run_case(case, root, out, 1800. if len(case['missions']) > 1 else 900.)
        records.append(record)
        (out / 'summary.json').write_text(json.dumps(records, indent=2))
        if record['returncode'] == 75 or 'interrupted' in record:
            raise SystemExit(record['returncode'] or 1)


if __name__ == '__main__':
    main()

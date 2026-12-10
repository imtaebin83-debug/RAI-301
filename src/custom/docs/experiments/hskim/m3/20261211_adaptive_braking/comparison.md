# M3 코너 접근 가변 감속

2026-12-11 KST. 격리 RTX 5060 EGL, 제공 기본 G1 ONNX, 원본 Starter a12f99d 심판, 웹 명령 제출부터 실제 시간 30분 상한으로 시험했다. 기준 실행 코드는 47c851f다. 기존 배치와 함께 틈 순서 및 선행 미션 종료 위치를 바꾼 배치를 재사용했다.

고정 프로필은 코너 1.65 m 전부터 속도를 낮춰 1.10 m 전에서 평상 명령으로 돌아간다. 가변 프로필은 센서 추정 횡오차와 방향 오차가 작으면 감속을 최대 1.10 m 전까지 늦춘다. 편차가 커지면 고정 프로필에 연속적으로 가까워진다. 연결 통로, 원호 제어와 마지막 출구 정렬·감속에는 기존 프로필을 적용했다.

| 시험 | 공식 판정 | M3 초 | 5개 직선의 0.595 m/s 이상 명령 초 | 마지막 고속 명령의 코너까지 거리 중앙값 m | 출구 방향 정렬 초 |
|---|---|---:|---:|---:|---:|
| 고정 감속 재시험 | M1 PASS / M2 PASS / M3 PASS | 144.08 | 39.54 | 1.68 | 2.74 |
| 가변 감속 · 기존 배치 | M1 PASS / M2 PASS / M3 PASS | 141.57 | 44.69 | 1.15 | 2.86 |
| 가변 감속 · 변경 배치 | M2 PASS / M1 PASS / M3 PASS | 144.02 | 43.77 | 1.16 | 2.78 |

기존 배치에서 초기 공식 기록 145.32초 대비 3.75초 단축했다. 같은 계측의 고정 감속 재시험과 비교해 0.595 m/s 이상 명령 유지 시간이 +5.15초 바뀌었고, 마지막 고속 명령은 중앙값으로 코너에 +0.53 m 더 가까이 이어졌다. 명령 지속 시간은 연속 발행 시각 차이로 계산하고, 각 명령에는 0.5초 watchdog 상한을 적용했다. 표는 속도 명령이며 실제 발 속도를 뜻하지 않는다. [고정 감속 공식 JSON](control/official_result.json) · [기존 배치 공식 JSON](standard/official_result.json)

다른 틈 순서 및 M1 종료 위치의 변경 배치에서는 M2→M1→M3를 실행했다. 해당 배치의 이전 공식 기록은 146.61초였다. 두 후보 실행은 각각 연속 코너 9개와 9개, 리스폰 0회와 0회를 기록했다. [변경 배치 공식 JSON](alternate/official_result.json)

각 조건의 연속 실행은 1회다.

## 재현

    bash /home/aril/rai-worktrees/hskim-m3-adaptive-brake-20261211.Ey6E5t/control/evaluation/reproduce_web.sh
    bash /home/aril/rai-worktrees/hskim-m3-adaptive-brake-20261211.Ey6E5t/standard/evaluation/reproduce_web.sh
    bash /home/aril/rai-worktrees/hskim-m3-adaptive-brake-20261211.Ey6E5t/alternate/evaluation/reproduce_web.sh

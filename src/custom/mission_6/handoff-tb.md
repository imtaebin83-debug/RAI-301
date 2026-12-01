# 미션 6 축구 인수인계

2026-12-01 KST · 현재 가장 큰 시간 비용이다. 우선 실패 배치의 득점을 재현하고, 정렬·우회·재탐색을 줄인다.

## 확인한 상태

| 기준 | 실제 referee 결과 | 관측 |
|---|---|---|
| 통합 `58e43dd`, 12/01 `all-six-blue` | PASS **369.51초**, 리스폰 0, 공 (9.626, 0.908, 0.110)m | M6이 통합 868.48초의 42.5%. 5회 정렬·접근 주기, 4회 밀기, 좁은 정렬 timeout 1회. |
| 담당자 `945c8e9`, 11/29 단독 개발 배치 | **3/6 PASS** | 기본/북동/남동 실패 3건이 모두 420초 초과. |
| 담당자 `3ac1717`, 11/30 `dev-default` | FAIL **318.7초**, 공 (6.99, 4.12)m | 회전 정렬 오차 부호가 6회 바뀌었고, 옆으로 빗나간 뒤 골 입구에서 공을 놓치자 종료했다. |
| 서버 최신 `d4afab8`, 11/30 `dev-default` | PASS **311.1초**, 리스폰 0, 공 (8.79, 0.77)m | 공 중심을 지나는 직선 밀기와 재탐색을 보완했다. 이 커밋의 공식 완료 기록은 조회한 범위에서 1건이다. |

`opt/m6-ywj-20261129`는 서버 `/home/aril/rai-worktrees/ywj-m6-20261129`에서 `58e43dd`보다 3커밋 앞이고 GitHub 같은 이름의 브랜치는 조회되지 않았다. 커밋 보고서의 마지막 변경 미검증 문구 이후 `/tmp/m6-dev-20261130-d4afab8/dev-default/record.json`이 생성됐다. 같은 폴더의 `dev-south-west/simulator.log`는 중간에 종료됐고 판정 파일은 없다. 중단 원인은 이 로그로 확정할 수 없다. 311.1초는 단독 기본 출발 결과이고 369.51초는 M5 직후 출발 결과다. M2/M4 후보 `5f35632`의 같은 여섯 미션 배치에서도 M6 본문 변경 없이 298.98초가 기록돼, 단일 시간 차로 최적화를 판정하기 어렵다.

- 통합 원본은 `/home/aril/rai-backups/20261201-all-baseline/chain/all-six-blue/record.json`에 있다. [11/27 통합 기록](../docs/experiments/ys_all_missions_v2_20261127.md)
- 담당자 보고서와 개발 근거는 `git show d4afab8:src/custom/docs/experiments/ywj_m6_20261129.md`와 동일 커밋의 `src/custom/docs/experiments/ywj/m6/`에 있다. [M2/M4 통합 비교](https://github.com/imtaebin83-debug/RAI-301/blob/7a594a20ba2fba4224347c506d2247ad412f6d7f/src/custom/docs/experiments/ys_m24_opt_20261201.md)

## 작업 순서

1. **같은 출발 조건에서 계측.** `58e43dd` 기반과 `d4afab8` 후보를 각자 새 worktree에서 고정한다. 후보의 평가 모듈 `custom.mission_6.evaluate`와 `ball_xy` 전달 변경은 기준본에도 평가 전용으로 적용해 동일 YAML을 쓴다. `_acquire()`, `_go_behind()`, `_face()`/`_align()`, `_push()`, `_after_push()`에서 분할 시간과 시도 횟수를 기록한다. 센서 기반 공 관측 지연·안정 프레임 수·횡오차, Nav timeout, 밀기 전후 공 앞쪽 진행량과 횡편차, 재탐색 heading 수, 골 확인 소요를 남긴다.
2. **정렬과 벽 접근을 먼저 고정.** 공 중심을 지나는 후보 직선이 기둥 안쪽 안전 여유를 확보할 때, 기존 `kick_enters_goal()` 검사와 최신 관측을 사용해 반복 회전 없이 첫 밀기를 검증한다. 잘못된 진행 방향이나 오래된 관측은 정지 후 재관측으로 보낸다. 공이 벽 가까이 있을 때는 관측 가능한 대각 시점과 실제 차기 시작점을 분리하고, 기존 0.2m 도달 허용치와 25초 제한의 효과부터 기록한다. 자세 복구 중에는 공 좌표가 유효한지 확인한다.
3. **공을 놓쳤을 때의 비용 감소.** `_after_push()`의 골 쪽 확인, 짧은 주변 탐색, 후진 탐색, 전역 탐색을 순서대로 계측한다. 흔한 변위 범위가 확인되면 마지막 관측 방향 주변의 짧은 탐색을 우선하고 전역 탐색은 한정된 fallback으로 유지한다. 골 입구에서 미검출이면 재탐색을 유지한다. 현재 결승 밀기는 `ahead+12` 목표 길이 뒤에 경기장 한계 검사로 멈춘다. 한계에서 멈춘 뒤 반복 횟수가 크면 실제 접근선과 안전 여유를 반영해 관측 위치·후진 거리부터 개선한다.
4. **공통 정책 의존성을 독립 확인.** 현재 보행 정책의 횡이동 펄스로 실제 이동 거리가 얼마나 나오는지, 느린 후진 중 첫 유효 RGB-D 시야거리, 0.5m/s 접촉 중 넘어짐, 제자리 회전 후 정지 오차를 담당자와 공유한다. 보행 변경이 있다면 후보와 기준을 함께 고정해 재시험한다. `BUDGET=540`은 실패 제한으로 기록하고 시간 개선은 완주 사례의 실제 공식 시간으로 판단한다.

## 실제 검증

- **첫 GPU 슬롯:** `dev-default`와 이전 실패 `dev-north-east`를 기준·후보 쌍으로 실행한다. 둘의 실패 유형을 재현한 다음 남은 개발 4곳으로 확대한다. M6 한 건이 5~9분 걸리므로 2~3건마다 lock을 반납하고 팀과 다음 슬롯을 맞춘다.
- **연속 실행:** 후보를 고정하고 `chain-4-5-6-default`에서 M5의 실제 종료 자세를 보존한다. 그 뒤 `all-six-blue`를 run한다. seed 6061의 고정 6개 배치는 마지막까지 조정에 사용하지 않는다.
- **채택 기준:** 6개 개발·6개 신규 배치와 연속 실행의 공식 PASS/시도 수, 리스폰 수, 골 영역 여유를 기록한다. 골 유효성은 심판 확인으로 계산하고, 내부 확인 실패도 별도로 남긴다. 목표는 같은 성공 배치 쌍에서 M6 시간 중앙값 **15% 이상 단축**, 실패·리스폰 증가 없음이다. 기준이 실패한 쌍은 후보가 성공했는지와 타임아웃 원인을 따로 보고한다. 중단/lock 75는 새 출력 폴더로 재시도한다.

`haic_rai301_v2` 활성화 뒤 새 worktree의 `src`에서 `HAIC_ROOT`를 worktree 루트, `PYTHONPATH`를 해당 `src`로 지정한다. 평가기의 ROS domain은 `YS_EVAL_ROS_DOMAIN_ID`로 비어 있는 값에 지정한다. 평가기가 실행한 wrapper가 lock을 잡는다. 각 출력 위치는 새 경로를 쓴다. 완료 여부와 성공 여부는 `record.json`의 `official_result`를 읽는다.

```bash
python -m custom.mission_6.evaluate --run --case dev-default --case dev-north-east --output /tmp/m6-pair-new
python -m custom.mission_6.evaluate --run --case chain-4-5-6-default --output /tmp/m6-chain-new
python -m custom.mission_6.evaluate --run --case eval --output /tmp/m6-holdout-new
```

각 실행의 Git SHA와 정책·시나리오 해시, 공식 `record.json`, 단계 시간과 실패 직전 센서 로그를 보관한다. 공 실제 좌표·시나리오·referee는 평가에만 사용한다. 런타임에서는 공개 RGB-D·로봇 TF·추정 위치·리스폰 알림을 사용한다.

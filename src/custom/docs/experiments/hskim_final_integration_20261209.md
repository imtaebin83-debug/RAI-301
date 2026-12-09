# hskim 통합본 Final Rulebook 시뮬레이션 — 2026-12-09 KST

## 제공 소스와 검증 조건

- 브랜치 `opt/m3-hskim-20261127`, 실제 실행한 소스 `a279b29deed269bcc5e2c3bee5ed28ba3b341152`. 종료 후 기록 커밋과 구분한다.
- 원본 시뮬레이터·판정·웹 러너 `a12f99d437161706bddf406999c54fd1eb4229a3`. 별도 평가 체크아웃에 위 hskim 커밋의 `src/custom`을 올렸다. 실제로 각 모듈이 해당 평가 체크아웃에서 import되는 것을 확인했다.
- 공용 위치 추정·Navigator·M1 `c68108f`, M2 `7a594a2`, M3 `fa86a24`의 주행·계측 코드 기반, M4/VLM `b02a30a`, M5 `331c62c`, M6/공용 RGB-D `5451a53`. 조합용 로컬 스냅샷 `f01add1`의 해당 런타임과 공개 브랜치가 동일함을 비교한 뒤 사용했다. hskim 브랜치에는 공통 위치 추정의 의존성 `inertial.py`, `icp_registration.py`까지 포함했다.
- `main.py --llm-web`과 로컬 Qwen으로 실행했다. 개발 평가기가 Streamlit과 같은 요청 파일 방식으로 자연어 명령을 넣었다. 화면 조작/녹화 환경과 대회용 팀 GPU 서버는 별도 조건이다.
- 최초 명령은 Qwen이 M2 인자 스키마를 위반해 계획 단계에서 실패했다. 자연어 명령을 단순화한 뒤 동일 소스와 배치로 다시 실행했고, Qwen과 원본 심판이 순서 **M1 → M3 → M2 → M4 → M5 → M6**를 일치로 판정했다.
- 12/9 최종 Rulebook pp. 13–14, 23–24, 28–29, 33–34에 맞춰 팀이 정한 순서를 쓰고, M3는 공개된 다섯 폭의 배치 순서만 섞었다. 개발 seed 309의 폭 순서는 **0.50 / 0.75 / 0.85 / 0.65 / 0.35 m**다. 이 값은 평가용 시나리오에만 있다. 미션과 플래너는 순서를 알려받지 않는다. 팀 배치의 출발점 (16, 11, 0°)에서 시작해 중간 순간이동 없이 이전 미션 종료 위치를 이어받았다.
- Conda `haic_rai301_v2`, ROS 2 Humble, 기본 G1 보행, 팀 학습 M5 keypose와 로컬 Qwen. SmolVLM 가중치는 준비됐으나 M4가 관측점 전에 종료되어 VLM 호출은 없었다. ROS domain 146, 공유 시뮬레이터 잠금 사용. 명령 제출 후 30분 상한.
- NVIDIA 실행 모듈 580.178.04, 설치 라이브러리 580.196.07 불일치 확인. 이번 실행 속도는 sim 98.50s / wall 967.75s (RTF 0.10). 정상 GPU 환경 및 최종 녹화 환경에서 시간은 다시 비교해야 한다.

## 이번 실행의 원본 심판 판정

| 미션 | 판정 | 공식 시간 | 근거 |
|---|---|---:|---|
| M1 | PASS | 172.49초 | 0.11 m < 0.50 m from goal world (15.50, 18.00) |
| M3 | FAIL | 210.89초 | waypoint not reached (6.08, 20.12) |
| M2 | FAIL | 140.54초 | Could not reach cone observation point |
| M4 | FAIL | 101.78초 | Could not reach room observation waypoint |
| M5 | FAIL | 180.41초 | pencil tip -0.154 < 0.02 m below the rim, outside the opening, still held by the gripper |
| M6 | FAIL | 120.72초 | Could not enter soccer field |

- 정상 진행 표시는 `done`. 기록된 미션 6/6개 중 1 PASS, 리스폰 0회. 원본 집계 시간 926.83초.
- M3 기록 구간 3개, 도달 2개. 구간별 벽시계와 시뮬레이터 시간, 중단 이유는 공식 JSON의 M3 `data.segment_timings`를 확인한다.
- 공개 지형상 어떤 순서에서도 공통으로 남는 띠의 가운데로 M3 경유점을 옮겼다. 120개 조합의 중심선이 틈을 지나는 길이는 모두 0 m이고, 중심선과 틈의 최소 평면 거리는 0.20 m다. 발 폭·회전·위치 오차를 제외한 수치 검사다. 기존 통합/리스폰 단위 검사 12/12 PASS.
- [공식 JSON](hskim/final/20261209/official_result.json) · [로그 발췌](hskim/final/20261209/terminal_excerpt.log) · [시나리오](hskim/final/20261209/evaluation_scenario.yaml) · [수치 결과](hskim/final/20261209/integrated_floor_geometry.json).

웹 요청은 `state=done`이고 판정 JSON에 여섯 미션과 계획 종료 시간 966.69초가 모두 있다. 계속 대기하는 웹 서버를 그 뒤에 SIGINT로 종료했기 때문에, 원본 러너의 세션 필드 `total.complete`는 false로 저장된다.

M3는 입구와 첫 경유점을 통과했지만 두 번째 직선에서 벽시계 85.034초 동안 시뮬레이션 10.200초만 진행했고 첫 틈 앞의 평지에서 멈췄다. 위치 추정 상실이 기록된 이전 실행과 중단 이유가 다르다. 드라이버 복구 후 같은 프롬프트와 seed를 유지한 채 재실행하고, 별도 순서에서도 진입·출구 통과를 검증한다.

## 같은 GPU 노트북에서 재현

```bash
bash /home/aril/rai-worktrees/hskim-final-eval-20261209.T095yU/evaluation/reproduce_web.sh
```

원본 전체 로그는 `/home/aril/rai-worktrees/hskim-final-eval-20261209.T095yU/evaluation/web_136_20261209-231401/terminal.log`에 있다. `M1→M3→M2→M4→M5→M6` 외 다른 선행 미션과 별도 평가 배치는 이 한 실행의 성공률에 포함하지 않는다.

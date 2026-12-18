# RAI 301 기본 구현

**팀 13 제출 후보** · [H200 연결, 센서 기반 보행, 기본 배치 검증 결과](docs/SUBMISSION_TEAM13_20261217.md)

## 채점 전 준비: H200 접속 설정 (팀 13)

LLM 플래너(Qwen2.5-1.5B-Instruct)와 미션 4 VLM(SmolVLM-500M-Instruct)은 팀 13에 배정된 H200 GPU 서버에서 실행된다. 채점 PC는 SSH(쿠버네티스 exec 프록시)로 접속해 추론 결과만 받는다. 모델 가중치와 작업자 코드는 H200의 `~/haic-team13-submit-20261217/`에 이미 배포되어 있다.

접속 설정에는 인증 키가 들어 있어 이 ZIP에 넣지 않았다. 팀이 따로 전달하는 `haic-team13-h200-access.tar.gz`를 채점 계정에 설치한다.

```bash
mkdir -p ~/.config
tar -xzf haic-team13-h200-access.tar.gz -C ~/.config   # ~/.config/haic-team13/ 이 생긴다
chmod 700 ~/.config/haic-team13
```

- 위치는 반드시 `~/.config/haic-team13/`이다. SSH 설정이 이 경로의 `bin/kubectl`과 `kubeconfig.yaml`을 사용한다.
- 필요 조건: Linux x86-64, `ssh` 클라이언트, 학교 쿠버네티스 클러스터로 나가는 인터넷 연결. 접속 토큰 유효기간은 2027-01-13까지다.
- 설치 확인(`src/` 폴더, 대회 Conda 환경):

```bash
python3 -c "from custom import team13_models as t; t.require_h200(); print('H200 ready')"
```

- 설정이 없거나 접속에 실패하면 `python3 main.py --llm-web`의 웹 페이지에 `Team 13 H200 SSH configuration is missing` 또는 `H200 SSH or model readiness check failed` 오류가 표시되고 미션은 실행되지 않는다.

**2026-11-27 Starter/Rulebook v2 반영:** 조교 `f03a500`과 팀 구현을 병합하고 `robot.yaml`, 공개 센서 API·리스폰, Panda 행동 좌표를 호환시켰다. 새 `haic_rai301_v2`에서 M1→M2→M5 연속 3/3 PASS, 회귀 검사 110개 통과. 최신 미션별 main/팀원 브랜치 구분·미통합 성과·규칙상 준비 과제는 [v2 업데이트와 진행도](docs/V2_UPDATE_AND_MISSION_STATUS_20261127.md)를 먼저 읽는다. 아래 예전 성공 기록을 v2 전 배치 검증으로 해석하지 않는다.

아래는 CSH 공통 주행 최적화 전의 초기 통합 기록이다. 이 브랜치의 최신 Starter v2 측정·회귀·남은 과제는 [CSH 검증 보고서](docs/experiments/CSH_m1_20261127.md)를 따른다. 초기 검증에서 미션 1·2는 실제 시뮬레이터 PASS를 확인했다. 미션 4는 방 분류 3/3 정답이나 배달 실패이며, 미션 3·6도 아직 성공하지 못했다. 미션 5는 팀 학습 keypose 정책의 파지·몸통 검출을 안정화해 동일 배치 8개에서 기존 4/8 → 개선 8/8 PASS, 별도 새 배치에서 12/12 PASS를 확인했다. 실행·재학습은 [미션 5 안내](mission_5/README.md), 최신 증거·한계는 [파지 안정화 보고서](mission_5/STABILITY_20261122.md)에 있다. 다른 미션의 기존 결과는 `docs/VALIDATION_REPORT.md`와 `docs/validation/`을 확인한다. 팀별 작업 방법은 `docs/TEAM_OPTIMIZATION.md`에 있다.

## 설치와 실행

조교 원본에 이 `custom/`을 넣고 원본 README의 ROS 의존성·Conda 설치 스크립트를 실행한다. 추가 Python 패키지는 `requirements.txt`에 기록되어 있다. 모델 파일은 Git의 대용량 제한 때문에 Git 추적에서 제외했지만 현재 Ubuntu 작업 폴더에는 내려받아져 있다. 새 PC에서는 대회 Conda 환경에서 다음 명령으로 같은 revision을 내려받는다. 제출할 때는 실제 가중치 폴더도 `custom/models/`에 포함한다.

```bash
python custom/tools/download_models.py
```

현재 GPU 노트북에서 검증한 작업 폴더와 새 환경:

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda activate haic_rai301_v2
cd ~/RAI-301/src
export PYTHONDONTWRITEBYTECODE=1
python main.py --missions 1 2
```

SSH에서 화면 없이 실행할 때는 `bash custom/tools/run_sim.sh --headless --missions 1 2 --no-wait`를 사용한다.

위 명령의 GUI는 Ubuntu 화면에서 열린다. SSH 헤드리스 검증은 `MUJOCO_GL=egl`과 화면만 끈 임시 config를 사용한다. `python custom/testing/randomized_suite.py --seed 301 --cases 2 --missions 1 2`는 평가 목적으로 임시 시나리오를 생성하고 원본 main/referee를 실행한다. 같은 GPU에서 다른 시뮬레이터·학습이 실행 중이면 먼저 실행 시간을 조율한다.

```bash
python -m unittest discover -s custom/tests -v
HAIC_REQUIRE_LLM=1 python custom/planner/planner.py \
  'Go to the blue cone, then score a soccer goal.'
python main.py --llm-web
```

## 구조와 협업 경계

| 파일 | 역할 / 권장 담당 |
|---|---|
| `localizer_node.py`, `localization.py`, `navigation.py`, `bringup.launch.py` | 연속 LiDAR 위치 추정·이동. 공통 기반 담당 한 명이 관리 |
| `vision.py`, `mission_2/`, `mission_6/` | RGB-D 콘·공 인식과 접근. 물체 인식 담당 |
| `mission_3/` | 공개 틈 배치를 이용한 바닥 경로. 추락 회복·지도 개선 필요 |
| `vlm.py`, `mission_4/` | 실제 VLM 방 분류와 교실 이동. 인식·관측 자세 개선 필요 |
| `planner/` | 실제 CPU Qwen 또는 호환 API 플래너, 엄격한 JSON 검증 |
| `mission_5/` | 학습 keypose 기본 정책, 실제 시연 수집·학습·평가. 파지 안정성 개선 필요 |
| `testing/`, `tests/`, `docs/` | 평가·회귀 검사·실험 증거. 미션에서 평가 시나리오를 읽지 않음 |

각자 미션 브랜치에서 해당 파일을 수정하고 검증 결과와 함께 병합한다. `experiments/<이니셜>/`은 실험 기록에 사용하고 실행에 필요한 최종 코드는 `custom/`에 둔다. 공유 의존성, 센서 설정, 보행 상한은 통합 담당자와 조율한다.

## 실행 환경 변수

- 기본 플래너는 `models/Qwen2.5-1.5B-Instruct`를 CPU로 실행하며, 전용 자식 프로세스에서 가중치를 재사용한다. v2는 외부 LLM API를 금지한다. 팀의 local 모델 서버를 쓸 때만 `HAIC_LLM_MODEL`, 명시적인 `HAIC_LLM_BASE_URL`(localhost/사설 IP/Tailscale IP), 필요한 경우 `HAIC_LLM_API_KEY`를 설정한다. 공개 API URL·기본 상용 endpoint·redirect·환경 proxy는 사용하지 않는다.
- `HAIC_REQUIRE_LLM=1`: 규칙 기반 개발 모드를 차단한다. `HAIC_ALLOW_RULE_PLANNER=1`은 모델 없는 오프라인 개발 전용이며 대회 검증에 쓰지 않는다.
- 기본 VLM은 `models/SmolVLM-500M-Instruct`를 CPU로 실행한다. v2에서 비전 API도 팀의 local 모델 서버만 허용된다. 이 경우에만 `HAIC_VLM_BASE_URL`, `HAIC_VLM_MODEL`, `HAIC_VLM_API_KEY`를 설정하며 외부 상용 API를 사용하지 않는다. VLM 실행 코드는 담당자 영역으로 유지했고 이 브랜치의 실제 검증은 로컬 모델을 사용했다.
- `HAIC_INITIAL_POSE=x,y,yaw_deg`: 평가에서 초기 배치를 명시적으로 바꾼 경우에만 설정한다. 기본값은 README의 공개 시작 자세 `16,11,0`이다. 미션 선택 응답의 nominal 위치를 현재 위치로 사용하지 않는다.
- `HAIC_MAP_CORRECTION=1`: 공개 벽 좌표에 대한 실험적 보정. 실제 절벽 시험에서 실패해 기본값은 꺼져 있다.
- `HAIC_LOCALIZATION_TRACE=/path/to/run/localization.jsonl`: 허용된 센서 추정과 정합 품질·실패 이유를 JSONL로 기록한다. 상위 폴더는 먼저 만든다. 정답 위치는 기록기 입력에 사용하지 않는다.
- `HAIC_PLANNER_ONESHOT=1`: 비교·진단용으로 매 명령마다 CPU 모델을 다시 읽는다. 기본값은 같은 플래너 프로세스의 소유 자식 프로세스 하나에서 모델을 재사용한다. 각 호출의 모델 로딩·입출력·추론 대기는 합계 45초로 제한되며 종료 정리는 최대 2초 추가된다. 오류 때 규칙 기반 플랜으로 대체하지 않는다.

기본 KISS-ICP 경로는 스캔 시각 사이의 실제 LiDAR IMU 회전과 센서 간격으로 정합을 예측한다. 움직임·IMU 일치·대응점 비율·잔차·pelvis 변환 검사를 통과한 스캔만 로컬 지도에 추가한다. 불량 스캔은 기존 지도와 마지막 추정 자세를 보존한 채 다음 센서 관측으로 재시도한다. 마지막 정합 이후 센서 시각이 1초 이상 벌어지면 새 리스폰/재시작까지 정지하며, 정답이나 waypoint로 위치를 재설정하지 않는다. SciPy 대체 구현의 제한적 재앵커링은 기본 KISS 경로와 구분한다.

localizer는 `custom.sensor_mission.Mission`으로 공개 센서만 구독한다. 조교 `SimLink`나 상태 토픽을 생성/조회하지 않는다. 공개 `/g1/respawned` Empty 알림에서만 문서의 시작점 `(16,11,0°)`으로 재초기화하며, 직전 캐시 스캔을 버리고 새 관측을 기다린다. `HAIC_INITIAL_POSE`는 별도 평가 하네스가 명시한 시작 자세에만 쓰고 미션 전환에는 사용하지 않는다.

`/custom/estimated_pose`와 `map -> pelvis` TF는 실제로 채택한 스캔 시각을 유지한다. 새 스캔 없이 오래된 자세의 시각을 갱신하지 않는다. 추가 토픽 `/custom/localization_status`는 `std_msgs/String` JSON(`version=1`)으로 유효성·종료 필요 상태·원인·품질을 전달한다. Navigator의 공개 메서드는 그대로이며, `goto/face`는 무효 추정에서 정지하고 최대 0.8초 재관측한다. 직접 `pose()` 호출은 무효 추정에서 계속 예외를 반환한다. 정체 재관측은 구간당 최대 두 번, 공개 문 경로 재계획은 최대 한 번이며 기존 시간 제한 안에서 수행한다. 누적 드리프트와 위치를 완전히 잃은 뒤의 전역 재위치 추정은 여전히 별도 문제다.

전진·횡속도는 목표 오차 벡터의 방향을 유지하도록 전체 크기를 먼저 제한한 뒤 기존 body 축별 상한을 적용한다. 큰 오차의 각 성분을 따로 잘라 목표와 다른 방향으로 걷던 문제를 수정했다. 보행 정책과 walking.yaml 상한은 변경하지 않았다.

개인 worktree에서는 Conda 활성화 직후 원본 경로를 덮어쓰는 hook을 확인한다. 해당 worktree의 `src`에서 다음처럼 확인한 뒤 실행한다.

```bash
export HAIC_ROOT="$(dirname "$PWD")"
export PYTHONPATH="$PWD:$PYTHONPATH"
python -c 'import os,custom.navigation; print(os.environ["HAIC_ROOT"], custom.navigation.__file__)'
```

장거리·초기 위치·미션 2/4 통합 검증의 조건, 실제 판정과 남은 실패는 [CSH 미션 1 기록](docs/experiments/CSH_m1_20261127.md)에 있다. `custom/testing/m1_regression.py`는 평가 도구다. 원본 referee의 중간 측정은 제어기에 전달하지 않으며, 왕복/문 통과 probe의 완료 여부와 마지막 목표에 대한 공식 판정을 별도로 기록한다.

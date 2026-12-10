# Mission 3 남은 시간 예산 재시험 — 2026-12-10 KST

- 실행 브랜치는 `opt/m3-hskim-20261127`, 실행 커밋은 `10d3ce138d65e8feab15639c0443b790928a956a`이다. 팀 통합 `58e43dd`의 11/27 OMEN 기록은 v2 한 배치 6/6 PASS, M3 247.88초, 리스폰 0회였다. 이번 시험은 공식 v3 `a12f99d437161706bddf406999c54fd1eb4229a3`에서 실행했다. [팀의 6/6 판정 기록](https://github.com/imtaebin83-debug/RAI-301/blob/58e43dd/src/custom/docs/experiments/ys_all_missions_v2_20261127.md)
- 12/10 팀 `main` `6957e69`과 M2·M4·VLM을 일치시켰다. M1·공통 위치 추정은 공개 브랜치 `c68108f` 계열, M5·M6는 이미 통합된 `331c62c`, `5451a53`을 유지했다. M3는 `fa86a24`의 직선 속도 0.34 m/s를 반영했다. 틈 순열 대응 중심선과 연결 구간 속도 0.28 m/s는 유지했다.
- M3의 600초 상한을 전체 남은 시간으로 대체했다. 외부 평가기가 명령 제출부터 1,800초를 적용하고 M3는 동일한 단조 시계 마감에서 심판 응답용 5초를 남긴다. 경유점 300초·입구 접근 140초 상한 및 원본 심판은 유지했다. M3 시작 시 주행에 사용할 수 있었던 시간은 1528.23초다.
- 원본 `main.py --llm-web`에 로컬 Qwen으로 M1→M2→M3만 제출했다. 12/10의 직전 시험과 같은 개발 seed 309, 초록 콘, (16,11,0°) 시작점을 사용했다. 틈 폭 순서는 0.50 / 0.75 / 0.85 / 0.65 / 0.35 m다. 로봇의 자세를 중간에 초기화하지 않았다.
- 공용 lock을 사용했다. 실행 전 NVIDIA 드라이버/라이브러리 불일치가 남아 있었다. 실행 통계는 시뮬레이션 101.76초 / 실제 906.80초 (RTF 0.11)다.

## 원본 심판 결과

| 미션 | 판정 | 실제 시간 | 근거 |
|---|---|---:|---|
| M1 | PASS | 169.13초 | 0.11 m < 0.50 m from goal world (15.50, 18.00) |
| M2 | FAIL | 69.03초 | green cone box: /dx/ 0.01 < 0.25, /dy/ 3.99 > 0.25 m / 컨트롤러: Could not face cone survey heading |
| M3 | FAIL | 638.00초 | did not cross the course entrance -> exit; pelvis (12.38, 17.66) outside the exit zone x 13.00..14.20, y 10.78..11.97 / 컨트롤러: waypoint not reached (12.43, 16.65) |

명령 제출부터 마지막 판정까지 906.0초. 미션 시간 합계 876.16초, 리스폰 0회, 웹 종료 상태 `done`. 웹 요청 완료 후 대기 중인 러너가 종료되는 구조에서는 `total.complete`와 개별 미션 판정이 별도로 기록된다.

**M3는 입구→출구 통과 및 출구 영역 도달을 함께 충족하지 못했다.** 공식 기록은 `crossed=False`, `in_exit_zone=False`, 최종 골반 위치 `[12.383, 17.656, 0.781]`다. 컨트롤러가 경유점 4개와 틈 우회 연결 구간 1개에 도달했다.

| 구간 | 목표 (m) | 실제 초 | 시뮬레이션 초 | 도달 여부 |
|---|---|---:|---:|---|
| entry | (14.000, 20.125) | 61.586 | — | 도달 |
| strip | (12.400, 20.125) | 44.758 | 5.4 | 도달 |
| strip | (6.075, 20.125) | 157.171 | 18.75 | 도달 |
| connector | (6.075, 18.425) | 68.352 | 8.2 | 도달 |
| strip | (12.425, 18.425) | 204.454 | 21.502 | 도달 |
| connector | (12.425, 16.650) | 101.0 | 8.1 | 미도달 |

[공식 JSON](hskim/m3/20261210_remaining_time/official_result.json) · [로그 발췌](hskim/m3/20261210_remaining_time/terminal_excerpt.log) · [평가 시나리오](hskim/m3/20261210_remaining_time/evaluation_scenario.yaml)

## 중단 원인

직전 시험은 두 번째 직선에서 M3 자체의 600초 상한으로 끝났다. 이번에는 그 직선 이후 (12.425, 18.425)에 도달했고 두 번째 틈의 우회 연결 구간을 주행했다. 구간 시작 101.00초 후 유효한 LiDAR 추정이 늦어지는 구간에서 공용 Navigator가 센서를 두 번 다시 관측하고 정체로 반환했다. M3에 주어진 시간은 약 890초 남아 있었고, 이 경유점의 300초 상한에도 도달하지 않았다.

## 재현 명령

```bash
bash /home/aril/rai-worktrees/hskim-m3-budget-20261210.3UH2gt/evaluation/reproduce_web.sh
```

전체 터미널 로그는 `/home/aril/rai-worktrees/hskim-m3-budget-20261210.3UH2gt/evaluation/web_elapsed_budget_20261210-194105/terminal.log`다. 결과는 개발 배치 1회의 직접 실행 기록이다.

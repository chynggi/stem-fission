# Stem Fission GPU 추론 최적화 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Large 4스템의 처리 시간을 줄이고 모든 음질 비교를 사람이 직접 청취한 결과에 근거해 판정한다.

**Architecture:** 독립 벤치마크로 기준 출력과 측정 기록을 만든다. 기존 추론기에 배치, 컴파일, 양자화를 개별 선택 사항으로 추가한다. 성능 측정과 블라인드 청취 결과를 비교 단위로 결합해 장치별 채택 여부를 결정한다.

**Tech Stack:** Python ≥3.11, torch·torchaudio ≥2.11, torchcodec ≥1.0, unittest, 선택적 torchao

**Spec:** [승인된 설계와 장치별 조건](../specs/2026-12-31-inference-optimization-design.md) · c7644fe

## Global Constraints

- 모든 음질 비교는 사람이 기준과 후보 양쪽을 직접 듣는다. 자동 지표, AI 평가, 무응답으로 청취 판정을 대체하지 않는다. 실행 실패는 음질 미평가다.
- 4070 Ti와 A6000만 원본 Large / highest / BF16 / 4스템 / 3패스 / overlap 4 / 배치 1 / eager 기준선을 측정한다.
- 로컬 5060은 사용자 경험상 원본 처리에 ‘수십 분’이 걸렸다. VRAM 초과와 시스템 RAM 전송 때문에 원본 로딩 시험·워밍업·프로파일·재시도·비양자화 실험을 모두 생략한다. 원본 시간 및 가속 배수는 null이다.
- 공식 .pt, 기존 프리셋, CPU 기본 경로, WebUI 배치 1과 취소 동작을 유지한다. 음원·가중치·실행 결과는 작업 트리 밖에 둔다.
- 각 작업에서 먼저 합성 데이터로 실패를 확인한다. GPU 검증은 작업 8에서 별도로 시행한다. 명령은 프로젝트 환경을 활성화한 저장소 루트 기준이다.

## Review Focus

1. 5060에서 기본값이나 오류 복구가 원본 Large 실행을 유발하지 않는지 확인한다(1, 6).
2. 누락·유보·낡은 청취 기록이 품질 승인으로 처리되지 않아야 한다(3).
3. 마지막 짧은 청크의 특징 길이와 취소 시점이 달라지지 않아야 한다(4).
4. bias가 있는 Attention과 불완전 배치에서 실제 실행 경로를 잘못 보고하지 않아야 한다(5).
5. 무음과 정답 부재를 완벽한 품질로 기록하지 않아야 한다(2, 3).

---

### Task 1 — 실행 대상과 기준선 차단

**파일** 새로 작성할 `benchmarks/__init__.py`, `benchmarks/run.py`, `tests/test_benchmark.py`
**인터페이스** `plan_runs(target: str) -> list[dict]`, `validate_run(target: str, quant: str, baseline: bool) -> None`. 대상은 `4070ti`, `5060-laptop`, `a6000`이다.

- [ ] `test_local_excludes_original`에서 `assert all(r["quant"] in {"mxfp8", "fp8"} and not r["baseline"] for r in plan_runs("5060-laptop"))`와 첫 후보 MXFP8 배치 1을 확인한다. `test_local_rejects_explicit_baseline`에서 잘못된 수동 요청에 ValueError와 로더 호출 0회를 확인한다. 다른 두 장치는 기준선이 한 번씩 포함돼야 한다.
- [ ] `python -m unittest discover -s tests -p test_benchmark.py -v` 실행 시 새 모듈 부재로 실패하는지 확인한다.
- [ ] 장치명·SM을 설계 표와 대조한 뒤 로더 호출 전에 실행 목록과 개별 요청을 모두 검사한다. 로컬 보고서에 `{"status":"skipped","reason":"user_reported_vram_spill","note":"수십 분","seconds":null,"speedup":null}`을 기록한다. 자동 후보와 직접 지정한 요청 모두 같은 검사를 거친다.
- [ ] 위 테스트를 재실행해 모두 통과시키고 `git add benchmarks/__init__.py benchmarks/run.py tests/test_benchmark.py && git commit -m "test: define device runs and exclude local Large baseline"`을 실행한다.

### Task 2 — 프로파일, 시간 측정과 수치 비교

**파일** 수정 `benchmarks/run.py`, `tests/test_benchmark.py` · 생성 `benchmarks/metrics.py`, `tests/test_metrics.py`
**인터페이스** `measure(config: dict, manifest: Path, out: Path) -> dict`, `compare(reference: Tensor, candidate: Tensor, rate: int) -> dict`. 입력 목록은 곡 ID, 장르, 원본 경로, 선택적 정답 스템 경로, 청취·무음·잔향 구간의 시작과 끝 샘플, 180초 측정 구간을 담는다.

- [ ] `test_timing`에서 180초 입력, 기준 90초, 후보 [60, 30, 45]초의 중앙값 45, RTF 0.25, 실시간 4배, 가속 2배를 검증한다. `test_silence_and_missing_truth`에서 무음의 비율과 정답 없는 cSDR이 None인지 검사한다. `test_band_snr`에서 44.1 kHz의 10 kHz 정현파에 진폭 10% 오차를 더해 약 20 dB를 확인한다.
- [ ] `python -m unittest discover -s tests -p 'test_*.py' -v`로 새 함수 부재에 따른 실패를 확인한다.
- [ ] 작업 1 검사를 거친 별도 프로세스에서 기존 load_audio → separate → save_wav를 호출한다. 최초 실행, 워밍업 후 동기화된 E2E 3회, 순수 추론을 나눈다. 별도 프로파일 실행에서 설계 Phase 0의 구간별 시간과 인코더·분리기별 FQN·차원·dtype·파라미터 수를 수집한다. 프로파일러 실행은 중앙값에서 제외한다.
- [ ] 환경, 소스·입력·가중치 식별값, 설정, 실제 백엔드, 원시 시간, 할당·예약·장치 피크, 오류를 `run.json`에 저장한다. 비교는 동일 길이·채널을 확인한 뒤 최대 절대 오차, RMS, SI-SDR, other 8~20 kHz 대역 SNR, 구간 RMS dBFS를 기록한다. 에너지 0과 비유한 값은 사유와 함께 JSON null로 처리한다. 정답이 있으면 동일 평가 구현·버전으로 전체 곡 cSDR을 계산하고 곡별 4스템 평균과 other의 하락폭을 각각 곡 간 균등 평균한다. 모든 결과는 청취 전까지 수치 자료로만 표시한다.
- [ ] 같은 명령으로 전체 통과를 확인하고 `git add benchmarks/run.py benchmarks/metrics.py tests/test_benchmark.py tests/test_metrics.py && git commit -m "feat: measure inference and report per-stem diagnostics"`을 실행한다.

### Task 3 — 사람의 블라인드 A/B 청취와 채택 판정

**파일** 생성 `benchmarks/listening.py`, `tests/test_listening.py` · 수정 `benchmarks/run.py`
**인터페이스** `prepare_pairs(reference: Path, candidate: Path, manifest: Path, out: Path) -> list[str]`, `listening_status(expected: list[str], reviews: dict) -> str`. 결과는 pending, retry, rejected, confirmed 중 하나다.

- [ ] 다음 검사를 `test_human_review_required`에 넣는다. ok, unsure, worse는 양쪽 직접 청취 확인과 의견이 있는 사람의 판정 예시다.

  ```python
  assert listening_status([], {}) == "pending"
  assert listening_status(["a", "b"], {"a": ok}) == "pending"
  assert listening_status(["new"], {"old": ok}) == "pending"
  assert listening_status(["a"], {"a": unsure}) == "retry"
  assert listening_status(["a"], {"a": worse}) == "rejected"
  assert listening_status(["a"], {"a": ok}) == "confirmed"
  ```
- [ ] `test_numeric_pass_cannot_approve`에서 수치가 전부 통과해도 미청취·한쪽만 청취·의견 누락 시 채택 불가를 확인한다. `test_blind_pairs`에서 두 파일의 길이, 동일 공통 게인, A/B 순서 반전 시 판정 매핑, 파일 변경 시 ID 갱신을 검사한다.
- [ ] `python -m unittest discover -s tests -p test_listening.py -v`로 미구현 실패를 확인한다.
- [ ] 장치·실행 설정·곡·구간·스템·두 파일 해시로 비교 ID를 만든다. 같은 구간을 무작위 순서의 A.wav와 B.wav로 내보내고 두 신호에 같은 게인을 적용한다. 정답표는 청취 폴더 밖에 보관한다. 사람에게 양쪽 청취 여부, A 우세/B 우세/차이 없음/판정 유보, 들린 차이를 기록할 빈 양식을 제공한다. 재생이나 파일 생성으로 답을 채우지 않는다.
- [ ] 사람이 제출한 결과만 ID로 연결한다. 기준 우세는 후보 제외, 유보는 재청취, 미완료는 대기다. 후보 우세 또는 차이 없음으로 모든 비교가 완료돼야 청취 확인이다. 두 파일의 무작위 순서는 같은 비교 ID에서 유지하고 순서를 다시 섞으면 새 ID를 부여한다. 악화가 하나라도 있으면 우선 제외한다. 수치 기준 미달 또는 증거 누락은 별도 기록한다. 청취 확인만으로 전체 통과를 부여하지 않는다.
- [ ] 위 명령으로 통과 후 `git add benchmarks/listening.py benchmarks/run.py tests/test_listening.py && git commit -m "feat: require direct human review of every comparison"`을 실행한다.

### Task 4 — 완전한 청크만 배치 처리

**파일** 수정 `stem_fission/pipeline.py`의 생성자, from_pretrained, _separate_song, _separate_chunk 및 `tests/test_stem_fission.py`
**인터페이스** 두 생성 경로에 `chunk_batch_size: int = 1` 추가. `_separate_batch(self, chunks: Tensor) -> Tensor`는 [B,2,352800]을 [B,S,2,352800]으로 변환한다.

- [ ] `test_batch_matches_single`에서 기존 NoFeatures·Identity로 352799, 352800, 352801 및 5청크 이상 입력에 대해 `torch.testing.assert_close(batched, single)`을 확인한다. overlap 2·4, 양쪽 extend_edges, 모노·스테레오, 48 kHz, other 단독과 부분 스템을 포함한다. `test_batch_cancel`은 첫 완료 콜백 예외 뒤 다음 배치 호출이 없고 진행률이 [0,1]인지 확인한다.
- [ ] `python -m unittest discover -s tests -p test_stem_fission.py -v` 실행 시 새 인수 부재로 실패하는지 확인한다.
- [ ] 1 미만 배치를 거부한다. 기존 starts를 순서대로 묶고 완전한 묶음만 한 번 인코딩한다. 동일 피처를 모든 분리기에 전달하고 결과를 청크 순서로 누적한다. 미완성 묶음은 단건으로 처리하고 짧은 입력은 기존처럼 인코딩 후 패딩한다. 창·CPU 누적·리샘플링·잔차 순서를 보존한다.
- [ ] 위 명령으로 진행률, 취소, 경계, 잔차 회귀까지 통과 후 `git add stem_fission/pipeline.py tests/test_stem_fission.py && git commit -m "feat: batch complete chunks without changing tail handling"`을 실행한다.

### Task 5 — 컴파일과 Attention 백엔드 분리 측정

**파일** 생성 `stem_fission/optimization.py`, `tests/test_optimization.py` · 수정 `stem_fission/pipeline.py`, `stem_fission/encoder.py`, `stem_fission/separator.py`, `benchmarks/run.py`
**인터페이스** `configure_compile(engine: StemSeparator, mode: str, scope: str) -> None`. mode는 off/default/max-autotune, scope는 encoder/separator/both다. 공개 로더에 `compile: bool = False`를 추가한다.

- [ ] `test_compile_dispatch`에서 컴파일러를 대역으로 바꾸고 off 호출 0회, 완전 배치에서 선택한 코어만 호출, 짧은 꼬리와 불완전 묶음에서 eager 호출을 확인한다. `test_bias_backend_failure`에서 미지원 강제 백엔드가 성공으로 기록되지 않는지 확인한다.
- [ ] `python -m unittest discover -s tests -p test_optimization.py -v`로 실패를 확인한다.
- [ ] 원래 함수와 컴파일한 함수를 분리해 완전 배치에서만 AudioEncoder._encode와 Separator._transform의 선택 경로를 사용한다. 신호 변환은 유지한다. 벤치마크에서 자동 SDPA, Flash, cuDNN을 따로 비교하고 bias 유무, 실제 커널, 그래프 단절·재컴파일, 첫 실행 비용과 NaN·Inf를 기록한다. FP16, 2패스, overlap 변경은 별도 후보로 표시한다.
- [ ] 위 명령과 `python -m unittest discover tests` 통과 후 `git add stem_fission/optimization.py stem_fission/pipeline.py stem_fission/encoder.py stem_fission/separator.py benchmarks/run.py tests/test_optimization.py && git commit -m "feat: isolate fixed-shape compilation and measure attention backends"`을 실행한다.

### Task 6 — GPU별 양자화와 로컬 메모리 제한

**파일** 수정 `stem_fission/optimization.py`, `stem_fission/pipeline.py`, `tests/test_optimization.py`, `benchmarks/run.py` · 참조 `stem_fission/models.py::load_pretrained`
**인터페이스** `eligible(name: str, module: nn.Module, group: int) -> bool`, `quantize_module(module: nn.Module, precision: str, device: torch.device, group: int) -> nn.Module`. 공개 로더에 `quant: str = "none"` 추가. group 1~4는 설계의 누적 허용 범위다.

- [ ] `test_allowlist`에서 blocks.0.qkv, layers.0.time.feed_forward.1, layers.0.band.attention.qkv, layers.0.time.attention.out을 각 단계부터 허용한다. gate, adapter, decoder, conv, norm, 255차원과 이름이 비슷한 다른 모듈은 거부한다.
- [ ] `test_low_memory_load_order`에서 로더·변환기를 대역으로 교체해 5060 후보가 CPU 로드 → 부분 변환·전송 → 컴파일 순서인지 확인한다. 변환 실패 시 전체 원본 GPU 이동 및 BF16 재시도가 0회여야 한다. `test_no_conversion`에서 실제 변환 0개는 미지원으로 분류한다.
- [ ] `python -m unittest discover -s tests -p test_optimization.py -v`로 새 함수 부재를 확인한다.
- [ ] 대상별 설치 버전의 torchao 지원 형식과 커널을 소형 텐서로 먼저 검증한다. 선택 요청에서만 import한다. 그룹별 실제 FQN과 입력·출력 차원 ≥256을 검사한다. 5060은 기존 로더로 각 모듈을 CPU에 읽고 지원되는 단위로 변환·이동한다. 전체 원본 선적재가 필요한 구현은 로컬에서 미지원 처리한다. 전용·공유 메모리와 반복 전송을 확인하며 지속적 전송 시 중단한다.
- [ ] 4070 Ti는 행·채널별 E4M3, 5060은 32원소 E8M0 MXFP8 후 필요시 FP8, A6000은 동적 INT8을 시험 목록에 넣는다. 양자화 뒤 컴파일한다. 실제 저정밀 커널이 확인되지 않은 경우 성공 집계에서 제외한다. A6000은 필요시 별도 32~64청크로 보정하며 Phase 1 대비 처리량 증가 <15%이고 평균 cSDR 하락 ≥0.20 dB이면 중단한다. 실제 청감 판정은 작업 3을 따른다.
- [ ] 전체 테스트 통과 후 `git add stem_fission/optimization.py stem_fission/pipeline.py tests/test_optimization.py benchmarks/run.py && git commit -m "feat: restrict low-precision inference to verified modules and devices"`을 실행한다.

### Task 7 — CLI와 기본 동작 검증

**파일** 수정 `stem_fission/cli.py`, `tests/test_stem_fission.py::CommandLineTest`, `README.md`
**인터페이스** `--compile` → compile, `--quant none|fp8|int8|mxfp8` → quant, `--chunk-batch-size` → chunk_batch_size. 공개 옵션은 작업 4~6의 로더에 연결한다.

- [ ] `test_optimization_flags`에서 기존 run_cli 대역으로 기본값 (False, "none", 1), 명시값 (True, "fp8", 2)를 확인한다. `test_invalid_batch`에서 0·음수는 로드 전에 거부한다. torchao 없는 CPU 기본 실행과 명시적 미지원 요청 오류도 확인한다.
- [ ] `python -m unittest discover -s tests -p test_stem_fission.py -v`에서 옵션 미인식 실패를 확인한다.
- [ ] 기존 입력·덮어쓰기 검사를 유지하고 새 옵션을 전달한다. 명시적 컴파일은 both/max-autotune으로 시작한다. 미지원 시 원인과 가능한 대안을 표시하고 자동 재실행하지 않는다. README에 선택 의존성 및 기본값을 적고 WebUI 기본 경로는 바꾸지 않는다.
- [ ] `python -m unittest discover tests`와 `stem-fission --help`로 전체 통과와 세 플래그 노출을 확인한다. `git add stem_fission/cli.py tests/test_stem_fission.py README.md && git commit -m "feat: expose opt-in inference controls"`을 실행한다.

### Task 8 — 세 장치 실측과 사람의 최종 판정

**파일** 수정 `benchmarks/run.py`, `tests/test_benchmark.py`, `README.md` · 생성 `docs/benchmarks/inference-results.md`
**인터페이스** `python -m benchmarks.run --target DEVICE --manifest FILE --out DIR`를 작업 1~7에 연결한다. 각 실측 실행은 새 출력 디렉터리를 사용한다. `--dry-run`은 모델을 로드하지 않고 실행 목록만 출력한다. `--reviews FILE`은 저장된 실행과 청취 기록만 결합하며 추론을 반복하지 않는다.

- [ ] `test_report_gates`에서 1.30배·1.65배, 평균 0.15 dB·other 0.25 dB, 4070 Ti 배치 2의 예약 10,500,000,000바이트 경계와 바로 미달하는 경우를 검사한다. 로컬은 속도 배수 검사를 생략하고 후보 시간과 메모리 기록을 요구한다. `test_review_import`는 추론 호출 0회, 미청취 채택 0건을 확인한다.
- [ ] `python -m unittest discover -s tests -p test_benchmark.py -v`로 실패를 확인한다. CLI와 보고서 집계를 구현한 뒤 `python -m unittest discover tests`로 전체 통과를 확인한다.
- [ ] 4070 Ti의 기존 bd89309와 A6000의 환경을 확인하고 동일 구현 커밋의 격리 사본을 준비한다. 세 장치의 입출력 경로, 의존성, 입력·가중치 해시를 대조한다. 사용 가능한 록·EDM·어쿠스틱·보컬 발라드·재즈 5곡과 평가 구간을 manifest.json에 기록한다. 재료가 부족하면 누락을 표시하고 확보한 범위만 측정한다.
- [ ] 각 장치에서 아래 해당 명령에 먼저 `--dry-run`을 붙인다. 로컬 목록에 원본이나 비양자화 실행이 하나라도 있으면 중단한다. 실측은 아래 순서로 진행한다. 첫 명령이 완료된 뒤 4070 Ti의 기준 WAV를 로컬 manifest에 연결하고 해시를 확인한 다음 5060 명령을 실행한다.

  ```text
  python -m benchmarks.run --target 4070ti --manifest ../manifest.json --out ../results-4070
  python -m benchmarks.run --target 5060-laptop --manifest ../manifest.json --out ../results-5060
  python -m benchmarks.run --target a6000 --manifest ../manifest.json --out ../results-a6000
  ```

- [ ] 4070 Ti는 배치 1→2→여유 시 4, 로컬은 양자화 배치 1→여유 시 2, A6000은 1→2→4→8 순서로 시험한다. 메모리 실패 시 더 큰 배치는 중단한다. 각 장치에서 공통 기준과 한 요소만 바꾼 후보를 비교하고 조합 실험은 별도 기록한다.
- [ ] 모든 음질 비교의 A/B 파일과 빈 판정표를 사람에게 전달한다. 보컬 치찰음, 심벌즈 잔향, 조용한 인트로의 펌핑·링잉, other 누출을 포함한다. 사람이 직접 청취하고 답할 때까지 채택은 보류한다. 기존 출력 디렉터리를 그대로 지정한 각 명령에 `--reviews ../reviews.json`을 추가해 해당 장치의 결과를 반영한다.
- [ ] 보고서에 기준·후보·실제 커널·실행 시간·RTF·피크 메모리·수치·청취 상태·채택 사유를 남긴다. 청취 누락이나 정답 부재를 통과로 바꾸지 않는다. 5060은 ‘수십 분(사용자 경험)’과 실측 후보 시간을 구분한다. README에는 통과 구성만 추천한다. `git add benchmarks/run.py tests/test_benchmark.py docs/benchmarks/inference-results.md README.md && git commit -m "docs: record measured GPU results and human listening decisions"`을 실행한다.

## Phase 3 — 조건부 후속 작업

상시 서비스 또는 대량 처리 수요와 프로파일 근거가 모두 있을 때 별도 계획을 작성한다. 고정 입력 인코더와 1패스 신경망만 TensorRT 후보로 두고 나머지 신호 처리와 길이 복원은 유지한다. 엔진 빌드 비용과 작업 8의 장치별 검증을 반복한다. 사람의 직접 청취 조건과 5060 원본 측정 제외는 이 단계에도 적용한다.

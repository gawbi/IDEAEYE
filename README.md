# AI 기반 파각 검출 및 검란 시스템 (산학 프로젝트)

계란 선별기 영상에서 깨진 계란(파각란)을 실시간으로 찾아 배출하고, 투광 영상으로 종란 검란(백신용 유정란 선별)을 하는 시스템입니다.
PC에서 모델을 학습하고, Jetson Orin Nano가 카메라 2대의 영상을 세 시점에서 판정해 투표한 뒤 PLC로 배출합니다. 판정 집계는 무선으로 모니터링 웹서비스(FastAPI)에 올리고, KS B 7956-4 형식으로 내보냅니다.

![소프트웨어 아키텍처](docs/web_architecture.png)

## 결과

모든 수치는 AI Hub 계란 데이터의 내부 test 분할 기준입니다. 자세한 내용은 [docs/final_summary.md](docs/final_summary.md)에 있습니다.

처음엔 33개 소분류를 한 번에 맞히려 했는데, 그러다 보니 크랙을 놓치지 않으려면 멀쩡한 계란을 너무 많이 버려야 했습니다. 크랙만 따로 보는 분류기로 바꾸자, 크랙을 95% 잡을 때 정상 계란을 잘못 버리는 비율이 35.7%에서 9.6%로 줄었습니다.
판당 분류 시간은 전처리를 GPU로 옮겨 66ms에서 13ms로 줄였습니다.

아래 표는 크랙을 정해진 비율만큼 잡을 때 정상 계란을 잘못 버리는 비율입니다(MONO 영상).

| 모델 | Recall 90% | Recall 95% | Recall 98% |
|---|---:|---:|---:|
| 33소분류 베이스라인 | 15.8% | 35.7% | 66.3% |
| 크랙 vs 정상 2클래스 320px (B0) | 2.9% | 9.6% | 22.6% |

계란 검출기(YOLO11n)의 mAP@0.5는 MONO 0.670, COLOR 0.582입니다. 검란은 33클래스 통합 모델로 하며, 혈반과 육반을 Recall 88%로 잡을 때 정상 오검출이 0.4%입니다.

## 안 된 것과 한계

- 자사 라인 영상으로는 아직 검증하지 못했습니다. 위 수치는 전부 AI Hub 데이터에서 나온 것이고, 도메인 적응은 스크립트와 절차만 준비했습니다.
- 촬영 환경이 다른 공개 사진에 AI Hub 임계값을 그대로 쓰면 정상 오검출이 76%입니다. 새 환경에서는 임계값을 다시 잡아야 합니다.
- 2클래스 모델은 음성으로 정상 계란만 보고 학습했습니다. 라인에서는 탈색이나 이물질이 있는 계란도 들어오므로 따로 확인해야 합니다.
- 파형크랙 미검출은 한 시점 사진에서 균열이 거의 보이지 않는 경우가 많았습니다. 3시점 투표 규칙은 구현했지만 실제 장비 영상으로는 재 보지 못했습니다.
- TensorRT 변환과 실제 PLC 연동은 장비가 정해진 뒤에 할 일로 남아 있습니다. 지금 PLC는 mock입니다.
- 크랙 소분류 이름은 나열 순서로 가정한 것이며 공식 코드표로 확정하지 못했습니다.
- COLOR test 분할은 촬영일이 하루뿐이고 크랙이 110개라 COLOR 수치는 신뢰구간이 넓습니다.

## 먼저 읽을 문서

1. [docs/final_summary.md](docs/final_summary.md): 지금까지의 결론, 수치, 한계 (AI Hub 데이터 기준)
2. [docs/field_info.md](docs/field_info.md): 현장 조건(카메라, Jetson, KS 기준, 일정)과 기업 답변 정리
3. [docs/TODO.md](docs/TODO.md): 끝낸 일과 남은 일, 기업 결정을 기다리는 항목
4. [docs/web_monitoring_design.md](docs/web_monitoring_design.md), [docs/webmon_howto.md](docs/webmon_howto.md): 모니터링 웹서비스 설계와 실행법
5. [docs/labeling_guide.md](docs/labeling_guide.md): 자사 영상 라벨링 규칙 (팀원 작업)
6. [CLAUDE.md](CLAUDE.md): 프로젝트 전체 맥락과 설계 원칙, 진행 현황 요약

## 시작하기

```powershell
git clone <저장소 URL>
cd <폴더>
python -m venv .venv ; .\.venv\Scripts\Activate.ps1        # Python 3.10 권장
python -m pip install -r requirements.txt
# GPU: torch 2.6.0+cu124 (드라이버가 CUDA 12.x 를 지원해야 함)  https://pytorch.org/get-started/locally/
python -m pytest -q                                         # 단위 테스트 76개
```

경로에 한글이나 공백이 있고 길면 Windows 260자 제한에 걸릴 수 있습니다. `C:\egg` 처럼 짧은 경로에 클론하는 것을 권장합니다.

## 자주 쓰는 명령

```powershell
# 모니터링 웹서비스 (http://127.0.0.1:8000/, API 문서 /docs)
python -m uvicorn src.webmon.app:app --host 127.0.0.1 --port 8000
python scripts\simulate_device.py --server http://127.0.0.1:8000     # 가상 장비 데모

# 기업 영상 → 크롭 → 라벨링 → 인덱스
python scripts\ingest_video.py "data\own\videos\<영상>.mkv"
python scripts\label_crops.py data\own\frames\<영상>                    # 키: n 정상 c 크랙 u 모름, 1/2/3 심각도, w/b 난각색, s 도장
python scripts\own_build_index.py

# 학습과 평가 (RTX 4060 8GB 기준, DataLoader workers 는 4 이하)
python scripts\train_cls.py --config exp_cls_mono_crackbin
python scripts\run_queue.py configs\queue_all.yaml
python scripts\collect_results.py
```


## 저장소에 없는 것 (별도 전달)

- AI Hub 계란 데이터(92 GB zip, 내국인 신청): AI Hub에 직접 신청합니다. 원본 zip은 아무 곳에나 두고, 라벨 xml만 `C:\aihub_egg\labels\`에 둡니다(`configs/data.yaml`).
- 파생 크롭과 분할(`data/crops/`, `data/splits/`): `scripts/make_split.py`, `scripts/make_crops.py` 순서로 다시 만들 수 있습니다. 팀 공유 드라이브에도 있습니다.
- 기업 제공 영상과 사진(`data/own/`): 기업이 개발 중인 데이터라 외부 공유 금지이며 git에 올리지 않습니다. 담당자에게 직접 받습니다.
- 학습된 모델(`*.pt`, `*.onnx`, `*.engine`): `experiments/<run>/model.pt`와 `models/`에 둡니다. 팀 공유 드라이브에서 받습니다.
- 실험 결과(`experiments/`, `outputs/`): `experiments/SUMMARY.md`만 git에 있습니다. 다시 실행하거나 공유 드라이브에서 받습니다.
- 검수 자료(`검수/`): 격자 이미지, 좌표계 확인처럼 사람이 눈으로 확인하는 자료입니다. 공유 드라이브에 있습니다.

`.gitignore` 가 위 폴더와 영상 파일(`*.mkv *.mp4`)을 막고 있습니다. 커밋 전 `git status` 로 데이터 파일이 섞이지 않았는지 확인해 주세요.

## 디렉터리

```
configs/        모든 설정 (data.yaml 경로와 좌표계, exp_*.yaml 실험, infer.yaml 판정과 투표, video_ingest.yaml, queue_*.yaml)
src/common/     config.py            YAML 로더
src/datasets/   aihub_xml.py coords.py split.py audit.py crops.py   AI Hub 파서, 좌표계, 그룹 분할, 감사, 크롭
                video_ingest.py      기기 영상 → 카메라 화면 분리 → ROI → 정지 구간 → 크롭
                roboflow_yolo.py fake_aihub.py   보조 데이터, 테스트용 합성 데이터
src/train/      classifier.py        크롭 분류기 학습과 평가 (운영점, 축별 지표, label_map, epochs=0 평가 전용)
src/models/     patchcore.py         이상탐지 (실험 결과 제외됨)
src/eval/       metrics.py tracker.py   소분류별 P/R과 운영점, experiments/ 기록
src/infer/      pipeline.py adapters.py   2단계 추론 (YOLO 검출 → 크롭 분류), ONNX/TensorRT 어댑터
                voting.py            3시점 투표 규칙, EggAggregator (타임아웃)
src/plc/        base.py mock.py      PLC 인터페이스 + mock (기종 확정 후 실장)
src/telemetry/  uploader.py          장비 → 서버 집계 전송 (오프라인 큐, 백오프, 설정 폴링)
src/webmon/     app.py db.py schemas.py templates/   모니터링 서버 (FastAPI + SQLite, 대시보드, KS 송출 CSV)
deploy/jetson/  README, export_onnx.py, setup.sh, build_trt.sh, bench_jetson.py
scripts/        make_split.py → make_crops.py → export_det.py      데이터 준비
                train_det.py train_cls.py run_queue.py               학습 (GPU 작업은 큐 하나로만)
                ingest_video.py label_crops.py own_build_index.py    자사 영상 → 크롭 → 라벨링 → 인덱스
                simulate_device.py                                   가상 장비로 웹서비스 데모
                collect_results.py ablation_table.py reject_policy.py demo_infer.py   분석과 데모
                draw_architecture.py                                 구조도 다시 그리기
docs/           설계와 결과 문서 (위 "먼저 읽을 문서")
tests/          단위 테스트 (python -m pytest)
```

## 규칙
- 설정값은 `configs/*.yaml` 에만 둔다 (코드 하드코딩 금지).
- 추론, PLC, 웹, 텔레메트리 모듈은 단위 테스트를 함께 올린다.
- 실험은 `experiments/` 에 config, seed, git hash, 지표가 기록되어야 결과로 인정한다.
- 기업 제공 자료(영상, 사진, 도면)는 저장소와 외부 서비스에 올리지 않는다.

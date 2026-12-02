# KUGOLF 분석 서버

정면에서 촬영한 드라이버 스윙 한 편에서 8개 이벤트를 검출하고, 자세와 스윙 리듬을 프로 기준과 비교합니다. 휴대폰에서 [KUGOLF 앱](https://github.com/golf-posture/kugolf-app#readme)을 쓰려면 아래의 **빠른 시작**을 따르세요. 분석 결과를 파일로 저장하려면 같은 환경에서 [CLI로 영상 분석](#cli로-영상-분석)을 실행하세요.

## 빠른 시작

### 1. 환경 설치

Git과 [Pixi](https://pixi.sh/latest/installation/)를 설치한 후 아래 명령을 실행합니다. 명령 예시는 Windows PowerShell 기준입니다. 이후 백엔드 명령은 모두 `golf-posture` 폴더에서 실행합니다.

```powershell
git clone https://github.com/golf-posture/golf-posture.git
Set-Location golf-posture
pixi install --locked
```

### 2. 모델 가중치 준비

| 저장소 안의 경로 | 준비 방법과 용도 |
|---|---|
| `event_detection/models/swingnet_1800.pth.tar` | [GolfDB 공개 체크포인트](https://drive.google.com/file/d/1MBIDwHSM8OKRbxS8YfyRLnUBAdt0nupW/view)를 받아 배치합니다. 스윙 이벤트 검출에 사용합니다. |
| `yolov8n-pose.pt` | 아래 명령으로 저장소 루트에 내려받습니다. 앱 자동 분석에서 영상 속 골퍼를 찾는 데 사용합니다. |
| `models/golfpose/vitpose_huge.ts` 및 `models/golfpose/yolov8x-pose.pt` | 팀에서 공유하는 `SnapshotModel.zip`에서 두 파일을 꺼내 이 폴더에 함께 둡니다. 앱의 자동 분석과 수동 재계산에서 팔 관절을 보정할 때 사용합니다. |

```powershell
New-Item -ItemType Directory -Force event_detection/models, models/golfpose | Out-Null
pixi run --locked python -c "from ultralytics import YOLO; YOLO('yolov8n-pose.pt')"
```

후보정 모델과 프로 기준 통계는 저장소에 들어 있습니다. 추론에 필요한 SwingNet 가중치는 첫 번째 행의 파일 하나입니다. 가중치가 올바른지 확인하려면 받은 파일의 SHA-256을 대조하세요. [모델별 크기와 체크섬](docs/server_dependencies.md)

### 3. 서버 실행과 연결 확인

```powershell
pixi run --locked start
```

서버는 `0.0.0.0:8000`에서 worker 1개로 실행됩니다. 서버 터미널을 열어 둔 상태에서 새 PowerShell 창으로 확인합니다.

```powershell
Invoke-RestMethod http://localhost:8000/health
```

`status`가 `ok`이면 서버가 요청을 받을 수 있습니다. 휴대폰 브라우저에서도 `http://<서버-PC-IP>:8000/health`를 연 뒤 앱을 실행하세요. 모델 로딩과 분석까지 확인하려면 영상 한 편을 업로드합니다. 서버를 끝낼 때는 `Ctrl+C`를 누릅니다. [앱 실행 및 서버 주소 설정](https://github.com/golf-posture/kugolf-app#readme)

GPU를 쓸 때는 서버를 구동할 Python 환경에서 CUDA 인식을 확인합니다. Pixi 환경에서는 아래 명령을 사용합니다. 이미 필요한 패키지를 갖춘 별도 CUDA 환경을 쓴다면 그 환경을 활성화한 뒤 `python -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers 1`로 실행합니다.

```powershell
pixi run --locked python -c "import torch; print(torch.cuda.is_available())"
```

## 앱 연결용 이벤트 API

앱 입력은 **오른손잡이의 정면 드라이버 한 스윙**을 담은 단일 화면 MP4 또는 MOV입니다. 업로드 한도는 30초, 200MB(200,000,000바이트)입니다. 어드레스부터 피니시까지 보이는 영상을 사용하세요.

| 순서 | 요청 | 동작 |
|---|---|---|
| 1 | `POST /event-jobs` | 새 작업을 만들고 `id`를 받습니다. |
| 2 | `PUT /event-jobs/{id}/video` | multipart 필드 `file`에 영상 한 편을 전송합니다. 수동 재계산은 같은 요청에 `event_frames`도 담습니다. |
| 3 | `GET /event-jobs/{id}` | `status`와 `stage`를 조회합니다. `completed`일 때 `result`를 읽고, `failed`이면 `error`를 확인합니다. |
| 선택 | `POST /event-jobs/{id}/cancel` | 작업 취소를 요청합니다. 정리가 끝나면 `cancelled`가 됩니다. |

**앱 없이 영상 한 편 분석하기.** 서버를 실행한 상태에서 새 PowerShell 창을 열고 `$video`를 실제 파일 경로로 바꿉니다.

```powershell
$api = "http://localhost:8000"
$video = "C:/videos/swing.mp4"
$job = Invoke-RestMethod -Method Post -Uri "$api/event-jobs"
$jobUrl = "$api/event-jobs/$($job.id)"
curl.exe --fail --silent --show-error -X PUT -F "file=@$video" "$jobUrl/video"
if ($LASTEXITCODE -ne 0) { throw "영상 업로드 실패" }

function Wait-SwingJob($url) {
    do {
        Start-Sleep -Seconds 1
        $state = Invoke-RestMethod -Uri $url
    } until ($state.status -in @("completed", "failed", "cancelled"))
    if ($state.status -ne "completed") { throw "$($state.status) $($state.error)" }
    return $state
}

$job = Wait-SwingJob $jobUrl
$job.result.events | Format-Table name, frame_index, time_seconds
$job.result.feedback.summary
$job.result.feedback.meta.pose_refiner
```

`feedback.summary.posture_score`는 100점 만점이며 앱 상단에서는 10점 만점으로 환산합니다. `feedback.issues`와 `feedback.praise`에는 각각 교정할 항목과 잘한 동작이 들어 있습니다.

**이벤트 프레임을 수정해 다시 계산하기.** 새 작업 ID를 발급받고 같은 영상과 `event_frames`를 함께 업로드한 뒤 위와 같이 상태를 조회합니다. 이 필드는 **0부터 시작하는 프레임 번호 8개의 JSON 배열**입니다. 순서는 Address, Toe-up, Mid-backswing, Top, Mid-downswing, Impact, Mid-follow-through, Finish입니다. 측정에서 제외할 이벤트는 `null`을 사용합니다. 예를 들어 앱에 표시된 탑이 113프레임이면 API 배열의 네 번째 값은 `112`입니다.

앞 예시를 실행한 PowerShell 창에서 다음 명령으로 탑을 수정할 수 있습니다. `$topOnScreen`을 영상에서 확인한 번호로 바꿉니다.

```powershell
$topOnScreen = 113
if ($topOnScreen -lt 1 -or $topOnScreen -gt $job.result.total_frames) { throw "영상 범위를 벗어난 탑 프레임" }
$frames = [object[]]::new(8)
foreach ($swingEvent in $job.result.events) { $frames[$swingEvent.id] = $swingEvent.frame_index }
$frames[3] = $topOnScreen - 1
$frameJson = ConvertTo-Json -Compress -InputObject $frames

$newJob = Invoke-RestMethod -Method Post -Uri "$api/event-jobs"
$newUrl = "$api/event-jobs/$($newJob.id)"
curl.exe --fail --silent --show-error -X PUT -F "file=@$video" -F "event_frames=$frameJson" "$newUrl/video"
if ($LASTEXITCODE -ne 0) { throw "수정 프레임 전송 실패" }
$updated = Wait-SwingJob $newUrl
$updated.result.feedback.summary
```

자동 분석은 골퍼 중심 이벤트 후보정(`subject-phase`)을 사용합니다. 관절 보정에 성공하면 `result.feedback.meta.pose_refiner`에 `status: applied`, `reference: refined`가 표시됩니다. 이때 동작 지표에는 `data/refined/pro_motion_stats.json`을 사용합니다. 보정용 가중치 누락 등으로 MediaPipe 기준을 사용한 경우에는 `status: fallback`, `reference: legacy`와 사유가 표시됩니다. [피드백 응답 필드](docs/app_feedback_schema.md)

서버는 영상을 한 번에 한 편씩 처리하고 완료·실패·취소 후 임시 영상 파일을 삭제합니다. 완료 결과와 미사용 작업 ID는 메모리에 30분간 보관합니다. 결과를 파일로 보관하려면 응답을 저장하거나 아래 CLI를 사용하세요.

## CLI로 영상 분석

`$video`에 실제 입력 파일을 지정합니다. 첫 번째 명령은 기본 분석이고, 두 번째 명령은 앱에서 사용하는 이벤트 후보정과 GolfPose 보정·프로 기준을 선택하는 예입니다. 두 번째 명령에는 위 표의 가중치 네 개가 필요합니다.

```powershell
$video = "C:/videos/swing.mp4"
pixi run --locked python -m pipeline.run_analysis --video $video --output "outputs/baseline/"
pixi run --locked python -m pipeline.run_analysis --video $video --event-refinement subject-phase --pose-refiner golfpose --reference refined --output "outputs/refined/"
```

| 확인할 내용 | 출력 폴더의 파일 |
|---|---|
| 먼저 읽을 한국어 피드백 | `feedback_user.txt` |
| 검출한 프레임·측정값·오류 | `*_result.json`, `*_summary.txt` |
| 상세 평가와 앱용 카드 데이터 | `feedback_ko.txt`, `feedback_table.csv`, `feedback_user.json`, `feedback_app.json` |
| 이벤트별 원본 장면과 스켈레톤 비교 그림 | `frames/`, `skeletons/` |

`--output`을 생략하면 `outputs/<영상 이름>/`에 저장됩니다. 새 폴더를 지정할 때는 예시처럼 끝에 `/`를 붙입니다. CLI 기본값은 `--event-refinement none`, `--extraction tracked`, `--pose-refiner none`, `--reference legacy`입니다. 왼손잡이 영상은 CLI에서 `--handedness left`로 지정할 수 있습니다. 나머지 옵션은 `pixi run --locked python -m pipeline.run_analysis --help`로 확인합니다.

이미 생성한 분석 JSON으로 피드백 파일만 다시 만들 때는 다음 명령을 사용합니다.

```powershell
pixi run --locked python -m pipeline.generate_feedback_report --analysis-json "outputs/refined/refined_result.json" --output-dir "outputs/refined/"
```

## 자주 막히는 부분

| 증상 | 확인 방법 |
|---|---|
| PC에서는 서버가 열리지만 휴대폰에서 연결되지 않음 | 휴대폰 브라우저에서 서버 PC 주소의 `/health`를 엽니다. 같은 Wi-Fi 또는 VPN 연결과 서버 PC의 8000번 포트 접근 여부를 확인합니다. |
| `/health`는 정상인데 자동 분석이 실패함 | 영상의 확장자·길이·용량을 확인하고, 작업 응답의 `error`와 서버 터미널을 읽습니다. SwingNet 체크포인트와 루트의 `yolov8n-pose.pt` 경로를 확인합니다. |
| `pose_refiner.reason`이 `missing_weights`임 | `models/golfpose/`의 두 파일 이름·크기·체크섬을 확인한 뒤 새 분석을 요청합니다. |
| 작업 조회 시 404가 반환됨 | 작업이 만료되었거나 서버가 재시작된 경우입니다. 새 작업 ID를 받아 영상을 다시 전송합니다. |

API 명세는 서버 실행 후 `http://localhost:8000/docs`에서 열 수 있습니다. 개발 시 회귀 테스트는 `pixi run --locked python -m pytest tests -q`로 실행합니다. 관절 보정과 기준 통계 재생성 절차는 별도 문서에 있습니다. [관절 보정 및 기준 통계](docs/pose_benchmark.md) · [ViTPose-H 실행](docs/vitpose_server.md)

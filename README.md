# piano2sheet

상단 피아노 건반이 빛나는 영상을 분석해서 악보(MIDI, MusicXML, PDF)를 만드는 CLI입니다.
하단 keyboard 트랙은 무시합니다.

## 설치

Python 3.11+ 필요.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

PDF 출력은 [MuseScore](https://musescore.org) 3 또는 4가 설치되어 있어야 합니다
(`mscore` 명령으로 MusicXML을 PDF로 변환). 없으면 MIDI/MusicXML만 저장되고 경고가 출력됩니다.

## 사용법

### 1. 캘리브레이션 (반자동)

```bash
piano2sheet calibrate song.mp4 -o roi.json [--frame 0]
```

1. 마우스로 상단 piano 영역을 드래그하고 Enter
2. 확대된 건반 띠에서 **C1, C2, … C8** 건반의 중심을 왼쪽에서 오른쪽 순서로 클릭
3. Enter로 확정 (`r` 초기화, `Esc` 취소)

영상의 첫 프레임이 검은 화면이면 `--frame`으로 건반이 보이는 프레임을 지정하세요.

### 2. 전사

```bash
piano2sheet transcribe song.mp4 --roi-config roi.json \
    --bpm 120 --key "C major" -o out/ --debug-video
```

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--roi-config` | (없음) | 캘리브레이션 JSON. 없으면 실행 중 캘리브레이션 후 `out/roi.json`에 저장 |
| `--bpm` | 자동 추정 | 템포. 추정은 근사치이므로 정확도가 중요하면 직접 지정 |
| `--key` | `C major` | 조표. 예: `Bb minor`, `F#`, `Am` |
| `--debug-video` | off | 검출 오버레이 영상 `<name>_debug.mp4` 저장 |
| `--lit-ratio` | ROI 설정값 | 건반이 "켜짐"으로 판정되는 픽셀 비율 |
| `--min-on-ms` | 30 | 이보다 짧은 점등은 노이즈로 무시 |
| `--min-gap-ms` | 60 | 이보다 짧은 소등 구간은 채터링으로 간주해 메움 |
| `--min-note-ms` | 60 | 이보다 짧은 노트는 버림 |
| `--no-pdf` | off | PDF 생성 생략 |

출력: `<name>.mid`, `<name>.musicxml`, `<name>.pdf`(가능한 경우).

## 동작 방식

1. **keyboard**: 영상에서 흰건반 구분선(흰건반 52개)과 검은건반(36개) 경계를 직접 읽고, 88건반(A0~C8, MIDI 21~108)에 번호를 붙입니다. 검은건반이 흰건반 경계에 맞는지 검증하며, 사용자가 찍은 C1~C8은 오차 확인용입니다. 건반 구간이 영상에서 얻어지므로 선형 추정보다 정확합니다.
2. **detection**: 가장 색이 적은 프레임(건반이 덜 가려진 프레임)에서 건반 경계를 잡고, 각 건반의 실제 구간을 막대색이 얼마나 덮는지 측정합니다. 구간의 85% 이상이 칠해져 있어야 켜진 것으로 봅니다. 옆 건반 막대가 검은건반 일부만 덮는 경우는 켜진 것으로 보지 않습니다.
3. **segmentation**: 슬롯별 점등 구간에 최소 점등 길이, 소등 메움, 최소 노트 길이 필터 적용 → 노트 onset/offset.
4. **quantize**: 16분음표 격자에 스냅 (`--bpm` 또는 추정 템포 사용).
5. **notation / exporters**: music21로 2단 악보(높은음/낮은음자리, 조표, 4/4) 생성, mido로 MIDI 작성.

## 구조

```
piano2sheet/
  cli.py          명령행 인터페이스
  calibration.py  반자동 캘리브레이션 (cv2 GUI)
  config.py       ROI/캘리브레이션 설정 로드·저장·검증
  keymap.py       C1~C8 → 건반 슬롯 x좌표
  video.py        OpenCV 프레임 입출력
  detection.py    색상 마스크 기반 점등 측정
  segmentation.py onset/offset 검출, 채터링 제거
  quantize.py     템포 추정, 16분음표 양자화
  notation.py     music21 악보 생성
  exporters.py    MIDI / MusicXML / PDF 출력
  overlay.py      디버그 오버레이 영상
  pipeline.py     전체 흐름 조립
tests/            단위 테스트 + 합성 영상 end-to-end 테스트
```

## 테스트

```bash
pytest
```

## 알려진 한계

- 템포 자동 추정은 onset만으로는 모호할 수 있습니다 (예: 90 vs 120 BPM). 정확한 결과가 필요하면 `--bpm`을 지정하세요.
- MusicXML의 화음은 가장 긴 음 길이로 표기됩니다. MIDI는 각 음의 정확한 길이를 유지합니다.
- 이 영상처럼 막대가 건반 위에 내려오는 방식은 막대가 건반을 덮는 구간에서 판정합니다. 색 범위가 맞지 않으면 ROI JSON의 `detection`(`hsv_low`, `lit_ratio`)을 조정하세요.

## 데모

실제 녹화 영상 없이 합성 영상으로 전체 흐름을 확인할 수 있습니다.

```bash
python scripts/make_demo.py      # demo/ 에 합성 영상, roi.json, 결과물 생성
```

- `demo/demo.mp4`: C4-E4-G4 → C4-E4-G4 화음 → C5 가 빛나는 합성 영상 (하단 keyboard에는 노이즈)
- `demo/result/demo.mid`, `demo.musicxml`: 전사 결과
- `demo/result/demo_debug.mp4`: 검출 오버레이 (노란 박스 = ROI, 초록 = 점등된 건반, 상단에 시간과 점등 음 표시)

실제 영상에 쓰려면 `calibrate` → `transcribe` 순서로 실행하세요.

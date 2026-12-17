# Team Invictus — Vehicle Identification & Traceability (AIML-01)

[![Hack-a-Sol 5.0](https://img.shields.io/badge/Hack--a--Sol_5.0-IIIT_Naya_Raipur-blue.svg)](https://hackasol.devpost.com/)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-brightgreen.svg)](https://www.python.org/)
[![PyTorch 2.6 CUDA](https://img.shields.io/badge/PyTorch-2.6.0%2BCU124-orange.svg)](https://pytorch.org/)
[![Ultralytics 8.4](https://img.shields.io/badge/Ultralytics-8.4_(YOLO26s)-purple.svg)](https://docs.ultralytics.com/)
[![FastAPI 0.165](https://img.shields.io/badge/FastAPI-0.165.0-009688.svg)](https://fastapi.tiangolo.com/)
[![React 18.3](https://img.shields.io/badge/React-18.3-61DAFB.svg)](https://react.dev/)
[![Tailwind CSS 3.4](https://img.shields.io/badge/Tailwind_CSS-3.4-38B2AC.svg)](https://tailwindcss.com/)
[![GPU Accelerated](https://img.shields.io/badge/NVIDIA-RTX_3050_GPU-76B900.svg)](https://developer.nvidia.com/)

An end-to-end computer vision, multimodal OCR/VLM, and probabilistic matching system built for real-world traffic surveillance, forensic vehicle traceability, and continuous multi-vehicle tracking across complex urban intersections and highways.

---

## 📑 Living Documentation Suite

To maintain transparency and a persistent engineering audit trail throughout Hack-a-Sol 5.0, three living documentation files track our progress:

- **[challanges.md](challanges.md)**: Real engineering hurdles encountered during development—CPU latency bottlenecks, motion-blur vs. background clutter trade-offs, occlusion ID splits, perspective scale growth, dense-lane identity jumping, overhead gantry bar occlusions, bumper-edge plate clipping, random-seek latency, and border-truncated plates.
- **[solutions.md](solutions.md)**: Technical specifications, mathematical formulations, algorithms, and empirical verification results for resolved CV and plate-cropping challenges.
- **[changes.md](changes.md)**: Chronological changelog with exact timestamps documenting repository milestones across Stages 1–4, backend API integration, React UI development, and test verifications.

---

## 🎯 Problem Statement (Track AIML-01)

Traffic monitoring and law enforcement agencies face severe challenges when tracking vehicles through congested CCTV feeds:
1. **Broken Identities**: Vehicles passing behind buses or crossing traffic disappear temporarily, causing standard trackers to assign new identity numbers when they emerge.
2. **Identity Jumping**: In dense parallel lanes, tracks frequently hop onto adjacent vehicles of similar color or size.
3. **Environmental Occlusions**: Overhead gantry poles, traffic lights, and tree branches momentarily clip bounding boxes, fragmenting vehicle traces.
4. **Scale Dynamics**: Vehicles approaching fixed CCTV cameras grow up to $2\times$ in size, defeating naive scale-matching thresholds.
5. **Partial / Occluded License Plates**: CCTV motion blur, glare, low resolution, and perspective skew result in incomplete character sequences (e.g., `MH12??1432` or `UP15?E5580`).

**Invictus Vehicle Trace** delivers a unified end-to-end solution: a GPU-accelerated CV tracking and tracklet-stitching pipeline, dual-detector plate localization, dual-engine OCR + blind multi-tier VLM slot reconciliation, Stage 3 visual vehicle intelligence, a dynamic probabilistic RTO registry matching engine, ReportLab forensic PDF dossiers, and a 3-screen React forensic workstation.

---

## 🏗️ End-to-End System Architecture

```mermaid
flowchart TD
    subgraph Stage1["Stage 1: Vehicle Tracking, Stitching & Web Artifacts (cv_pipeline/)"]
        VideoInput["Input CCTV Video (.mp4/.mov/.avi/.mkv)"] --> Detection["YOLO Inference with CUDA FP16 & Smart Striding\n(imgsz=960, conf=0.20, vid_stride=2 if >=24 FPS)"]
        Detection --> Filter["COCO Road Vehicle Filtering\n(bicycle, car, motorcycle, bus, truck)"]
        Filter --> BoTSORT["Fixed-CCTV BoT-SORT Tracking\n(gmc_method: None, track_buffer: 90, match_thresh: 0.72, with_reid: False)"]
        BoTSORT --> Splitter["Pre-Stitch Jump Splitter (splitter.py)\n- 3-frame class-switch hysteresis\n- Sustained scale jumps (>2.2x) / immediate (>3.5x)\n- 1-frame overhead bar dip/recovery resilience"]
        Splitter --> Stitcher["Trajectory & Central-Body Stitcher (stitcher.py)\n- Occlusion-safe interior sampling + central body ([0.18-0.82]H, [0.12-0.88]W)\n- Velocity projection (lateral_err <= 65px, max_gap=3.0s)\n- Footprint allowance (>=60px) & perspective growth (<=2.1x)\n- Disjoint-Set Union (DSU) clustering"]
        Stitcher --> PostFilter["Post-Tracking Filter & Temporal Interpolation\n(min_frames=15 scaled by stride, min_box_area=1200px, interpolate_track_gaps)"]
        PostFilter --> BestCrop["Laplacian Sharpness Best-Crop & Web Artifacts\n(crop_selector.py, web_artifacts.py, video_renderer.py)"]
        BestCrop --> Stage1Exports["Stage 1 Deliverables\n- H.264 Tracked Video (*_tracked_web.mp4) & *_tracked.mp4\n- tracks_summary.json, track_history.json & boxes.json\n- tracks/ sharpest crops & thumbnails/"]
    end

    subgraph Stage2["Stage 2: Target Extraction, Dual Plate Detection, OCR & Blind VLM"]
        Stage1Exports --> Selection["Single or Multi-ID Target Selection\n(parse_target_ids, skips interpolated frames, max_crops=40)"]
        Selection --> CropExtractor["Three-Tier Lossless Crop Extractor (crop_extractor.py)\n- vehicle_crops_raw/ (native px, 8% padding)\n- vehicle_crops_unenhanced/ (Lanczos4 >=480px, capped 4x)\n- vehicle_crops_enhanced/ (bilateral + luminance CLAHE + unsharp)\n- Optional 4K --crop-video mapping & crop_manifest.json"]
        CropExtractor --> DualDetector["Stage 2.2 Dual Plate Detectors (plate_detector.py)\n- Custom Indian YOLO26s (models/yolo26s_plate_best.pt, conf=0.15)\n- Global YOLOv9-s ONNX (open-image-models, conf=0.18)"]
        DualDetector --> PlateGates["Geometry, Cross-Verify, Border Guard & Lanczos4\n- AR in [0.85, 6.5], area <= 45%\n- DUAL_VERIFIED (IoU >= 0.35, 1.25x bonus) / CONFLICT_RESOLVED\n- Border-truncation guard & pure Lanczos4 (>=320w or >=120h)\n- p90 dynamic gate (0.45 * p90, max 60 frames) -> plate_manifest.json"]
        PlateGates --> DualOCR["Stage 2.3 Dual-Pipeline OCR & Arbitration (ocr_engine.py)\n- Pipe A (Unenhanced): RapidOCR PP-OCRv6/v5 + PARSeq check\n- Pipe B (Enhanced): PARSeq + RapidOCR check + two-line split (AR < 2.2)\n- 3-Bucket Slots: LOCKED / CONTRADICTORY / UNREADABLE -> ocr_result.json"]
        DualOCR --> BlindVLM["Stage 2.4 Blind Multi-Tier VLM Triple-Check (vlm_verifier.py)\n- 2x2 labeled grids (unenhanced & enhanced)\n- Tier 1: NVIDIA NIM Nemotron-3.5-VL-120B (multi-key failover)\n- Tier 2: Groq Qwen3.8-27B | Tier 3: Ollama Qwen3-VL\n- Anti-hallucination reconciliation + UNANIMOUS_LOW_CONF_RESCUE\n- Beam-search top-3 ghost_predictions -> final_plate_result.json"]
    end

    subgraph Stage34["Stage 3 & Stage 4: Vehicle Intelligence, Matching & Forensic Reports"]
        CropExtractor --> Top3Crops["Stage 3 Top-3 Vehicle Crops (vehicle_crop_selector.py)\n- 3-bucket temporal diversity + stage3_vehicle_crops_top3.png"]
        Top3Crops --> AttrVLM["4-Tier Open-Source VLM Cascade (opensource_extractor.py)\n- Tier 1: NVIDIA NIM (multi-key) -> Tier 2: OpenRouter Gemma 4\n- Tier 3: OpenRouter Nemotron -> Tier 4: Local HSV Heuristic\n- Extracts body_type, colour, make, model -> vehicle_attributes.json"]
        BlindVLM --> FastAPI["FastAPI Backend (backend/main.py)"]
        AttrVLM --> FastAPI
        FastAPI --> Matcher["Stage 4 Probabilistic Matcher (backend/matcher.py)\n- Dynamic Fusion: Clear (65/35), Partial (45/55), Visual-Only (10/90)\n- Visual weights: body 30%, colour 30%, make 25%, model 15%\n- CCTV OCR swap matrix, BH/9/10-char alignment, Om's RTO Prior Boost\n- SUSPECTED_CLONED_PLATE & No Confident Match gate (<65%)"]
        FastAPI --> RegistryDB[("SQLite Registry (data/registry.db)\n1,080 Synthetic Vehicles + Sightings History")]
        Matcher --> Reports["Forensic Dossiers\n- ReportLab PDF (backend/pdf_report.py)\n- Self-contained HTML (backend/report.py)"]
    end

    subgraph Stage5["Stage 5: Investigator Forensic Cockpit (frontend/)"]
        FastAPI --> ReactApp["React 18.3 + TypeScript + Tailwind 3.4 Dashboard\n- Screen 1: IntakePage (local clip library + hover previews)\n- Screen 2: TrackSelectPage (H.264 tracked video + Tracks List + multi-ID)\n- Screen 3: VerificationPage (PlateGhostStack, VehicleDetailsCard, MatchesPanel, PDF Export)"]
    end
```

---

## 🚀 Key Technical Innovations

### 1. Stage 1: GPU-Accelerated Tracking, Stitching & Web Artifacts (`cv_pipeline/`)
- **GPU Throughput & Smart Striding (`pipeline.py`, `config.py`)**: Runs on PyTorch 2.6.0 (`cu124`) with automatic CUDA FP16 (`half=True`), default `imgsz=960`, `conf=0.20`, and adaptive frame striding (`vid_stride=2` for $\ge 24\text{ FPS}$ clips, mapping every detection back to its true video frame index and timestamp).
- **Fixed-CCTV BoT-SORT (`botsort_reid.yaml`)**: Disables Camera Motion Compensation (`gmc_method: None`), extends track memory (`track_buffer: 90`), tightens matching (`match_thresh: 0.72`), and uses Kalman + IoU motion association (`with_reid: False`) so sharp intersection turns do not fragment IDs.
- **Pre-Stitch Jump Splitter (`splitter.py`)**:
  - Uses **3-frame class-switch hysteresis** to ignore 1–2 frame YOLO label flickers while splitting persistent transitions between two-wheelers and larger vehicles.
  - Splits sustained bounding-box area jumps ($>2.2\times$ multi-frame, or $>3.5\times$ immediate) while preserving momentary 1-frame dips caused by thin overhead gantry bars.
- **Trajectory-Projected & Central-Body Stitcher (`stitcher.py`)**:
  - Skips the 2 outermost boundary frames on tracks with $\ge 6$ frames (`extract_robust_appearance_features`) and compares the central body (`[0.18, 0.82] * H`, `[0.12, 0.88] * W`) in HSV and Lab space to reject roof-bar and shadow interference.
  - Bridges occlusions up to `DEFAULT_MAX_STITCH_GAP_SEC = 3.0s`, projects velocity $\vec{v}_A$ with $\text{lateral\_err} \le 65\text{px}$, accommodates boundary expansion ($\ge 60\text{px}$), and permits camera-approach scale growth up to $2.1\times$ before clustering via Disjoint-Set Union (DSU).
- **Smooth Temporal Interpolation & Web Playback (`pipeline.py`, `video_renderer.py`, `web_artifacts.py`)**:
  - Linearly interpolates small striding gaps (`interpolate_track_gaps`, tagged `"interpolated": True`) for flicker-free Pass 2 rendering at native FPS while keeping Stage 2/3 crops strictly on real detections (`"interpolated": False`).
  - Transcodes Pass 2 preview video (max 1280px width) to browser-safe H.264 (`*_tracked_web.mp4`, `yuv420p`, `+faststart`) and exports $O(1)$ frame-indexed `boxes.json` and `thumbnails/track_<ID>.jpg`.

### 2. Stage 2.1 & 2.2: Three-Tier Cropping & Dual-Detector Plate Localization
- **Single & Multi-ID Target Extraction (`crop_extractor.py`)**: Pools chronological detections across single or merged track IDs (e.g., `20, 33` $\to$ `track_020_033`), deduplicating overlapping frames by highest confidence, sampling up to `max_crops=40` frames (`select_representative_frames` balancing uniform timeline coverage and peak close-up area), and supporting `--crop-video` coordinate mapping onto 4K sources.
- **Three-Tier Lossless `.png` Architecture**:
  - `vehicle_crops_raw/`: Untouched native crops with $8\%$ safety margin padding.
  - `vehicle_crops_unenhanced/`: Adaptive `INTER_LANCZOS4` upscaling (minimum longer side $480\text{px}$, capped at $4.0\times$) with zero post-filtering.
  - `vehicle_crops_enhanced/`: Identical dimensions with bilateral denoise ($d=5, \sigma_c=30, \sigma_s=30$), luminance-only LAB CLAHE (`clipLimit=1.8, tileGridSize=(4, 4)`), and controlled unsharp mask (`1.35 * img - 0.35 * blurred`).
- **Dual-Detector Plate Ensemble & Readability Selection (`plate_detector.py`)**:
  - Fuses Custom Indian YOLO26s (`models/yolo26s_plate_best.pt`, `conf=0.15`) and Global YOLOv9-s ONNX (`yolo-v9-s-608-license-plate-end2end`, `conf=0.18`).
  - Filters invalid box geometries (AR outside $[0.85, 6.5]$ or area $>45\%$ of crop), resolves overlaps (`DUAL_VERIFIED` for $\text{IoU} \ge 0.35$ with $1.25\times$ bonus) and conflicts (`CONFLICT_RESOLVED_CUSTOM` / `CONFLICT_RESOLVED_GLOBAL`), rejects border-truncated exit frames ($\le 2$ native px from crop edge, $\le 6$ px from outer video frame, or exit AR $< 0.75 \times \text{median\_ar}$ within 5% border), enlarges small plates cleanly via pure Lanczos4 ($\ge 320\text{px}$ width or $\ge 120\text{px}$ height, max $4.0\times$), and selects up to 60 evenly spaced frames above $0.45 \times p90$ readability score.

### 3. Stage 2.3 & 2.4: Dual-Pipeline OCR & Blind Multi-Tier VLM Verification
- **Dual Parallel OCR Streams (`ocr_engine.py`)**:
  - Runs **RapidOCR** (`PP-OCRv6` detector + `PP-OCRv5` English recognizer) and **PARSeq** (`baudm/parseq` on CUDA) in complementary streams (*Pipeline A* on unenhanced crops with RapidOCR primary + PARSeq cross-check; *Pipeline B* on enhanced crops with PARSeq primary + RapidOCR cross-check).
  - Automatically splits two-line Indian scooter/auto plates ($\text{AR} < 2.2$) into upper (`0–58%`) and lower (`42–100%`) reading strips.
  - Assigns each slot into **LOCKED** (agreement, $\text{effective\_conf} \ge 0.65$, $\ge 2$ frames or single-frame $\ge 0.85$), **CONTRADICTORY** (disagreement or $[0.38, 0.65)$), or **UNREADABLE** ($<0.38$ or $<15\%$ frame coverage $\to$ `'?'`), computing $\text{effective\_conf} = \text{vote\_share} \times \text{mean\_char\_conf}$ and packaging top-4 distinct frames into `vlm_evidence_pack`.
- **Blind Multi-Tier VLM Triple-Check (`vlm_verifier.py`)**:
  - Assembles two 2×2 labeled composite grids (`vlm_evidence_unenhanced_grid.png`, `vlm_evidence_enhanced_grid.png`) and queries VLMs **blind** (withholding OCR text) across a 3-tier fallback chain: **Tier 1 NVIDIA NIM** (`nvidia/nemotron-3.5-super-vl-120b-a12b` with `api_keys.py` multi-key failover) $\to$ **Tier 2 Groq** (`qwen/qwen3.8-27b`) $\to$ **Tier 3 Local Ollama** (`qwen3-vl:4b-instruct` / `qwen3-vl:2b-instruct`).
  - Applies typed optical disambiguation ($0.92\times$ confidence discount) and strict slot reconciliation:
    - `LOCKED`: Confirmed as `TRIPLE_CHECK_CONFIRMED` (`green` tile) or protected against single-VLM override (`LOCKED_VLM_DISPUTED`, $-0.05$ penalty, `black` tile).
    - `CONTRADICTORY`: Tie-broken strictly between OCR candidates (`TIE_BREAK_PIPE_A` / `TIE_BREAK_PIPE_B`, `black` tile) or demoted to `'?'` (`VLM_ABSTAINED`).
    - `UNREADABLE`: Hard-blocked (`FORBIDDEN_KEEP_UNKNOWN` $\to$ `'?'`) unless unanimous OCR + VLM agreement passes `UNANIMOUS_LOW_CONF_RESCUE` ($\text{conf}_A, \text{conf}_B \ge 0.15$, $\text{conf}_{\text{VLM}} \ge 0.80$, valid slot type).
  - Runs width-8 beam search to emit up to Top-3 advisory `ghost_predictions` and per-slot `ghost_stack` alternatives without mutating the zero-hallucination `final_plate`.

### 4. Stage 3: Multi-Angle Vehicle Intelligence (`vehicle_crop_selector.py`, `backend/opensource_extractor.py`)
- Selects up to 3 temporally diverse, sharpest vehicle crops using $\sqrt{\text{area}} \cdot \ln(1 + \text{lap\_var})$ across early/middle/late track buckets and stitches `stage3_vehicle_crops_top3.png`.
- Executes a 4-tier open-source VLM cascade (**NVIDIA NIM multi-key** $\to$ **OpenRouter `google/gemma-4-26b-a4b-it:free`** $\to$ **OpenRouter `nvidia/nemotron-3.5-super-vl:free`** $\to$ **Tier 4 local HSV/heuristic fallback**) to extract `body_type`, `colour`, `make`, and `model` with calibrated confidences into `vehicle_attributes.json`.

### 5. Stage 4: Dynamic Probabilistic Matching & Forensic Reporting (`backend/`)
- **Dynamic Confidence-Weighted Fusion (`backend/matcher.py`)**:
  - **Clear Plate** ($\ge 80\%$ confident slots, no `'?'`): $0.65 \cdot S_{\text{plate+RTO}} + 0.35 \cdot S_{\text{visual}}$
  - **Partial / Blurry Plate** (`'?'` or low-confidence slots): $0.45 \cdot S_{\text{plate+RTO}} + 0.55 \cdot S_{\text{visual}}$
  - **Visual-Only Mode** (`plate_detected=False` or `NO_PLATE`): $\min(0.75,\; 0.10 \cdot S_{\text{RTO}} + 0.90 \cdot S_{\text{visual}})$
  - **Visual Sub-Weights**: Confidence-scaled combination of `body_type` ($30\%$), `colour` ($30\%$, with partial compatibility for `silver` $\leftrightarrow$ `grey`, `white` $\leftrightarrow$ `off-white`, `maroon` $\leftrightarrow$ `red`, etc.), `make` ($25\%$), and `model` ($15\%$).
- **Indian Plate Alignment, Confusion Matrix & Anomaly Alerts**:
  - Aligns standard 10-char (`AA00AA0000`), single-letter 9-char (`AA00A0000`), and BH-series (`YYBH0000AA`) formats.
  - Tolerates CCTV OCR visual swaps ($0 \leftrightarrow O \leftrightarrow D \leftrightarrow Q$, $8 \leftrightarrow B$, $5 \leftrightarrow S$, $1 \leftrightarrow I \leftrightarrow L \leftrightarrow 7$, $2 \leftrightarrow Z$, $6 \leftrightarrow G$, $4 \leftrightarrow A$, $M \leftrightarrow N$, $U \leftrightarrow V$), incorporates **Om's RTO Prior Boost** for occluded prefixes, accepts investigator `known_partial_plate` hints, flags **`SUSPECTED_CLONED_PLATE`** on high plate similarity ($\ge 0.95$) with strong visual contradiction, and enforces `CALIBRATED_CONFIDENCE_THRESHOLD = 0.65` (**No Confident Match** safety gate).
- **SQLite Registry & Multi-Camera Sightings (`backend/database.py`, `scripts/seed_registry.py`)**:
  - Auto-seeds `data/registry.db` with **1,080 synthetic vehicles** (6 benchmark dummy cases including `STOLEN` / `FLAGGED` tags, 23 ground-truth test-clip vehicles, hard-negative OCR/last-4-digit lookalikes, and background fleet) plus **33+ historical multi-camera sightings** (`CAM_01`–`CAM_07`).
- **Forensic PDF & HTML Dossiers (`backend/pdf_report.py`, `backend/report.py`)**:
  - Generates multi-page ReportLab PDF dossiers (`Invictus_Report_<job_id>_<track_key>.pdf`) with embedded crops, color-coded character vector tiles, Top-3 ghost predictions, slot-by-slot audit table, vehicle attributes, ranked registry matches, sighting timelines, and `Page X of Y` footers—plus self-contained printable HTML reports.

### 6. Stage 5: 3-Screen Forensic Dashboard (`frontend/`)
- Built with **React 18.3**, **TypeScript 5.6**, **Vite 5.4**, and **Tailwind CSS 3.4** (`ErrorBoundary`-protected 3-step stepper):
  1. **Screen 1 (`IntakePage.tsx`)**: Scans local `data/Final` recordings via Vite's `/local-clips` middleware with hover video preview and HTTP 206 byte-range streaming.
  2. **Screen 2 (`TrackSelectPage.tsx`)**: Triggers/polls Stage 1 tracking, plays baked H.264 annotated video (`*_tracked_web.mp4`) with `0.5× / 1.0×` playback speed and keyboard controls, includes an interactive **Tracks List** popover (click to populate Track ID & seek to start frame), and validates single or merged track IDs (`e.g. 20 or 20, 33`).
  3. **Screen 3 (`VerificationPage.tsx`)**: 12-column Studio Bento workspace combining `PlateGhostStack` (animated tile reveal, rising Top-3 ghost prediction stack synchronized on hover with registry matches, slot-by-slot hover audit tooltip, and lightbox evidence modal), `VehicleDetailsCard` (`Primary Crop` / `1×3 Multi-Angle` toggle + 2×2 confidence grid), and `MatchesPanel` (expandable ranked registry candidates, match bars, sighting timeline, and one-click PDF dossier download).

---

## 📊 Verified Benchmark Results & Scenarios

### Live Video & End-to-End Pipeline Benchmarks

| Scenario / Clip | Resolution & Config | Track / Funnel Stats | Verified Outcomes |
| :--- | :---: | :---: | :--- |
| **`activa_signal.mp4`** (Stage 1) | 1080p @ 30 FPS (`imgsz=1280`, 300f) | 29 tracks, 27 merges | Crossing white Activa consolidated into **Track 27** (`[27, 38, 51]`, 98f); stationary Activa maintains **Track 4** across all 300 frames. |
| **`activa_signal.mp4`** (Stage 2.2–2.4, Track 27) | 98 vehicle crops | 63 plates detected, 3 border-truncated | Custom: 58 \| Global: 55 \| Dual: 50 (`58=58, 55=55`); 26 selected ($p90=1774.56$). Stage 2.3 OCR: **`UP15BE5580`** (`0.6989` conf, 7 LOCKED / 3 CONTRADICTORY). Stage 2.4 VLM: **`UP15?E5580`** (`0.6489` conf, Ghost #3 `UP15BE5580`). |
| **`file_07.mp4`** (Full-Stack 1–4) | 1080p @ 30 FPS (`imgsz=960`, 600f) | 44 tracks, 36 merges | Stage 1 runs in ~18–22s. Track 38 full verification recovers **`UP15BE5580`** (`UP15?E5580` plate + `white Honda Activa`), ranking **`UP15BE5580`** #1 (`100%` match, 2 historical sightings). Merged Track `[20, 33]` Stage 2.3 OCR recovers **`UP15BE5580`** (`0.7068` conf, 6 LOCKED / 4 CONTRADICTORY). |
| **`highway_traffic.mp4`** (Stage 1) | 1080p @ 30 FPS (`imgsz=1280`, 812f) | 88 tracks, 55 merges | Overhead gantry bar tracks cleanly stitched (`39-66`, `49-95`, `55-90`, `56-87`, `61-91-93`, `63-96-98`); parallel cross-lane swaps rejected. |
| **`simple_traffic_30s.mp4`** (Stage 1–2.4) | 1080p tracking $\to$ 4K crop (900f) | 144 tracks, 57 merges | Track 2: 202 crops $\to$ 184 plates detected (8 border-truncated, 52 selected, $p90=1923.64$, `76=76, 177=177`). Stage 2.3/2.4 safely preserves **`????BG718?`** (`0.4274` conf, Ghost #1 `MH01BG7184`) with zero hallucination. |

### Probabilistic Matcher & API Scenarios (`scripts/test_matcher.py` & `tests/test_forensic_matcher.py`)

| Test Scenario | Observed Input | Verified Outcome |
| :--- | :--- | :--- |
| **Scenario 1 (Blurry Partial Scooter)** | `MH12??1432`, white two-wheeler (Honda Activa 6G) | Ranks **`MH12DE1432`** #1 at **99.67%** composite confidence (beats 3 hard decoys; **100.00%** with witness hint `MH12DE`). |
| **Scenario 2 (OCR Confusion SUV)** | `DL03C880?1`, red SUV (Tata Nexon) | Ranks **`DL03CB8051`** #1 at **99.69%** composite confidence via `8 ↔ B` confusion tolerance and wildcard handling. |
| **Scenario 3 (Partial Auto-Rickshaw)** | `MH02??5820`, yellow auto-rickshaw (Bajaj Compact 4S) | Ranks **`MH02AZ5820`** #1 at **99.60%** composite confidence. |
| **Scenario 4 (Out-of-Registry Gate)** | `GJ05XX9999`, blue car | Highest candidate (`GJ05S6998`) scores **56.87%** (`< 65%` threshold) $\to$ triggers **`no_confident_match: True`**. |
| **Case 5 & Case 6 (`test_forensic_matcher.py`)** | Cloned plate `TN09BY7104` / occluded prefix `??14EU8899` | Flags **`SUSPECTED_CLONED_PLATE`** on visual contradiction; resolves **`MH14EU8899`** via Om's RTO Prior Boost (`{"MH14": 0.82, ...}`). |

---

## 📁 Repository Structure

```text
invictus-vehicle-trace/
├── backend/
│   ├── main.py                  # FastAPI app, REST endpoints, async Stage 1 executor, static mounts
│   ├── matcher.py               # Dynamic fusion matcher, OCR swap matrix, RTO priors, cloned-plate guard
│   ├── database.py              # SQLite access layer, auto-seeding, multi-camera sightings queries
│   ├── schemas.py               # Shared Pydantic V2 contracts (TrackSummary, VehicleEvidence, AnalysisResponse)
│   ├── opensource_extractor.py  # Stage 3 4-tier VLM cascade (NVIDIA NIM -> OpenRouter -> local heuristic)
│   ├── cv_bridge.py             # Bridge for /api/videos/scan & /api/vehicles/analyze
│   ├── demo_data.py             # 6 ground-truth dummy cases + 6 ready-to-run DemoScenario payloads
│   ├── pdf_report.py            # ReportLab multi-page forensic PDF dossier generator
│   └── report.py                # Self-contained printable HTML forensic case report generator
├── cv_pipeline/
│   ├── pipeline.py              # Stage 1 YOLO + BoT-SORT runner, temporal interpolation, Pass 2 render
│   ├── config.py                # Road classes, tracking/stitching defaults (DEFAULT_IMGSZ=960, etc.)
│   ├── botsort_reid.yaml        # Fixed-CCTV BoT-SORT tracker parameters
│   ├── splitter.py              # 3-frame class-switch hysteresis & scale-jump track splitter
│   ├── stitcher.py              # Central-body HSV/Lab & velocity-projected DSU tracklet stitcher
│   ├── crop_selector.py         # Laplacian sharpness best-crop selector
│   ├── crop_extractor.py        # Stage 2.1 single/multi-ID 3-tier lossless .png extractor
│   ├── plate_detector.py        # Stage 2.2 dual plate detector, border guard, Lanczos4, p90 selector
│   ├── ocr_engine.py            # Stage 2.3 RapidOCR + PARSeq dual-pipeline OCR & 3-bucket arbitration
│   ├── vlm_verifier.py          # Stage 2.4 2x2 evidence grids, blind VLM failover, ghost stack & beam search
│   ├── vehicle_crop_selector.py # Stage 3 top-3 diverse vehicle crop selector & 1x3 contact strip builder
│   ├── video_renderer.py        # FFmpeg H.264 web transcoding & fast Pass 2 history renderer
│   ├── web_artifacts.py         # O(1) boxes.json & per-track JPEG thumbnail generator
│   ├── api_keys.py              # Multi-key NVIDIA NIM failover & deduplication loader
│   ├── annotator.py             # Frame bounding-box & HUD overlay renderer
│   └── grid_generator.py        # Legacy overview contact-sheet generator
├── frontend/
│   ├── package.json             # React 18.3, TypeScript 5.6, Vite 5.4, Tailwind CSS 3.4, lucide-react
│   ├── vite.config.ts           # /local-clips middleware, HTTP 206 Range streaming, FastAPI proxy
│   └── src/
│       ├── App.tsx              # 3-screen workflow wrapped in ErrorBoundary
│       ├── pages/               # IntakePage.tsx, TrackSelectPage.tsx, VerificationPage.tsx
│       ├── components/          # TopNav, PlateGhostStack, VehicleDetailsCard, MatchesPanel, ErrorBoundary
│       └── services/api.ts      # AbortController-safe API client & PDF download helper
├── models/
│   └── yolo26s_plate_best.pt    # Fine-tuned Indian license plate YOLO26s weights
├── scripts/
│   ├── test_full_pipeline.py    # Interactive / CLI Stage 1 -> 4 end-to-end runner & PDF opener
│   ├── run_tracking.py          # Stage 1 + optional Stage 2.1–2.4 CLI runner
│   ├── run_ocr.py               # Stage 2.3 standalone OCR CLI (--track-dir)
│   ├── run_vlm.py               # Stage 2.4 standalone blind VLM verification CLI (--track-dir)
│   ├── seed_registry.py         # Seeds 1,080 synthetic vehicles & sightings into data/registry.db
│   ├── convert_to_1080p.py      # 4K-to-1080p 30 FPS OpenCV downsampler
│   ├── download_clips.py        # YouTube traffic clip downloader & segment extractor
│   ├── test_matcher.py          # Matcher & FastAPI ASGI verification suite
│   └── test_opensource_extractor.py # Stage 3 extractor schema & cascade verification suite
├── tests/                       # 90 pytest unit & API tests across 7 test modules
├── data/                        # SQLite registry (registry.db), clips/, Final/ (gitignored media)
├── run_invictus.ps1             # Windows dual-terminal full-stack launcher
├── requirements.txt             # Core CV Python dependencies
└── .env.example                 # Template for NVIDIA_API_KEY & OPENROUTER_API_KEY
```

---

## 🛠️ Usage & Execution

### 1. Prerequisites & Environment Setup
- **Python**: 3.10+ (verified on Python **3.12.16**, PyTorch `2.6.0+cu124` with NVIDIA CUDA GPU recommended; CPU supported).
- **Node.js & npm**: Node.js 18+ (verified on Node `v24.22.1` / npm `12.2.2`).
- **Python Environment**:
  ```bash
  # Install core CV dependencies
  pip install -r requirements.txt

  # Full-stack API, OCR, VLM, video transcoding, PDF & test packages (installed in .venv)
  pip install fastapi uvicorn pydantic pillow rapidocr open-image-models openai reportlab imageio-ffmpeg pytest
  ```
- **API Keys (`.env`)**: Copy `.env.example` to `.env` for cloud VLM tiers (optional if running offline Ollama / Stage 4 local fallback):
  ```env
  NVIDIA_API_KEY=nvapi-...
  # Optional additional NVIDIA NIM failover keys: NVIDIA_API_KEY_1=..., NVIDIA_API_KEY_2=...
  GROQ_API_KEY=gsk_...          # Stage 2.4 Tier 2 fallback
  OPENROUTER_API_KEY=sk-or-...  # Stage 3 Tiers 2 & 3 fallback
  ```

### 2. One-Click Full-Stack Launch (Windows)
Launches Terminal 1 (`uvicorn backend.main:app --host 127.0.0.1 --port 8000`) and Terminal 2 (`npm run dev` on `http://localhost:5173`):
```powershell
.\run_invictus.ps1
```

Or start each service manually:
```bash
# Terminal 1: FastAPI Backend (auto-seeds data/registry.db if missing)
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
# Swagger API docs: http://127.0.0.1:8000/docs

# Terminal 2: React Frontend
cd frontend
npm install
npm run dev
# Dashboard UI: http://localhost:5173
```

### 3. Seeding the Synthetic RTO Database (Optional / Manual)
`backend/database.py` automatically seeds `data/registry.db` on startup if missing, or you can re-seed manually:
```bash
python scripts/seed_registry.py
```

### 4. End-to-End Interactive & CLI Pipeline (`scripts/test_full_pipeline.py`)
Runs Stage 1 $\to$ Stage 2.1–2.4 $\to$ Stage 3 $\to$ Stage 4 SQLite matching & ReportLab PDF generation (outputs written to `test_outputs/`):
```bash
# Interactive video picker, track selection, and PDF/contact-strip viewer
python scripts/test_full_pipeline.py

# Direct non-interactive run on a single or merged track ID and auto-open PDF
python scripts/test_full_pipeline.py --video data/Final/file_07.mp4 --track-id "20, 33" --reuse-tracking --open-pdf

# Fast Stage 1 benchmark without Pass 2 video rendering
python scripts/test_full_pipeline.py --video data/Final/file_07.mp4 --no-video --fresh
```

### 5. Stage-by-Stage CLI Runners
```bash
# Stage 1 + Interactive Stage 2 extraction
python scripts/run_tracking.py --video data/clips/activa_signal.mp4 --output-dir outputs --interactive

# Instant crop + plate + OCR + VLM re-run reusing cached Stage 1 tracking
python scripts/run_tracking.py --video data/clips/activa_signal.mp4 --output-dir outputs --reuse-tracking --target-id 27

# High-resolution 4K source-mapped crop extraction from 1080p tracking
python scripts/run_tracking.py --video data/clips/simple_traffic_30s.mp4 --crop-video data/clips/simple_traffic.mp4 --reuse-tracking --target-id 2

# Standalone Stage 2.3 Dual-Pipeline OCR Arbitration
python scripts/run_ocr.py --track-dir outputs/activa_signal/track_027
python scripts/run_ocr.py --track-dir outputs/simple_traffic_30s/track_002

# Standalone Stage 2.4 Blind VLM Triple-Check & Ghost Predictions
python scripts/run_vlm.py --track-dir outputs/activa_signal/track_027 --provider auto
python scripts/run_vlm.py --track-dir outputs/simple_traffic_30s/track_002 --provider groq

# Custom highway tracking parameters
python scripts/run_tracking.py \
  --video data/clips/highway_traffic.mp4 \
  --output-dir outputs/highway_traffic \
  --output-video highway_traffic_tracked.mp4 \
  --device 0 \
  --imgsz 960 \
  --conf 0.20 \
  --max-gap 3.0 \
  --max-lateral-err 65.0
```

### 6. Running the Verification Suites & Frontend Build
```bash
# Run all 103 collected pytest checks (90 in tests/ + 13 in scripts/test_*.py)
python -m pytest -v

# Run unit & backend API tests only (90 tests)
python -m pytest tests/ -v

# Run standalone verbose verification scripts
python scripts/test_matcher.py
python scripts/test_opensource_extractor.py

# Frontend TypeScript check and production bundle
cd frontend && npm run build
```

---

## 🔌 API Endpoints Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service healthcheck and SQLite registry vehicle count |
| `GET` | `/api/registry/stats` | Returns `{"total_records": <int>}` from `data/registry.db` |
| `GET` | `/api/pipeline/clips` | Enumerates local `.mp4` clips in `data/Final` with metadata and `/media/clips/` URLs |
| `POST` | `/api/videos/select-local` | Path-traversal-safe local clip selection; returns instant cache hit, triggers fast Pass 2 render, or queues Stage 1 tracking |
| `GET` | `/api/videos/{job_id}/status` | Polls async Stage 1 progress and returns track list, `boxes_url`, and `tracked_video_url` |
| `POST` | `/api/pipeline/verify` | Runs (or serves cached) end-to-end Stage 2 $\to$ Stage 3 $\to$ Stage 4 verification & PDF generation for single or merged `track_ids` |
| `GET` | `/api/reports/{job_id}/{track_key}/pdf` | Downloads the generated ReportLab forensic PDF dossier |
| `GET` | `/api/demo-scenarios` | Lists the 6 curated `DEMO_SCENARIOS` forensic payloads |
| `POST` | `/api/videos/scan` | Scans an uploaded video or demo clip via `cv_bridge` |
| `POST` | `/api/vehicles/analyze` | Executes probabilistic matching (`backend/matcher.py`) on direct `evidence`, `scenario_id`, or `track_id`, auto-logging confident sightings |
| `GET` | `/api/sightings/{plate_number}` | Retrieves chronological multi-camera sightings for a plate |
| `POST` | `/api/reports/export` | Generates a self-contained printable HTML forensic report (`backend/report.py`) |

> **Static & Dev Media Mounts**: FastAPI serves `/outputs` (`outputs/`) and `/media/clips` (`data/Final`). During development, `frontend/vite.config.ts` additionally exposes `/local-clips` and `/local-clips/stream/{filename}` (with HTTP `206 Partial Content` range support) and proxies `/api`, `/outputs`, and `/media` to `http://127.0.0.1:8000`.

---

## ⚖️ Hack-a-Sol 5.0 Disclosures & Compliance

In strict adherence to the **Hack-a-Sol 5.0 Rules & Code of Conduct**, we provide full attribution for all open-source libraries, pre-trained weights, test footage, and AI assistance:

### 1. Pre-Trained Models, OCR & VLM Weights
- **Vehicle Detector (`yolo26s.pt` / `yolo11s.pt`)**: [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (Pre-trained on COCO dataset, filtering classes `1: bicycle, 2: car, 3: motorcycle, 5: bus, 7: truck`; `cv_pipeline/config.py` and CLI scripts default to `yolo26s.pt`, while `backend/main.py` Stage 1 endpoints invoke `yolo11s.pt`).
- **BoT-SORT**: Built-in Ultralytics BoT-SORT tracker tuned for fixed CCTV in `cv_pipeline/botsort_reid.yaml`.
- **Custom Indian License Plate Detector (`models/yolo26s_plate_best.pt`)**: Fine-tuned YOLO26s detector trained on the [Kedar Sai Indian License Plates with Labels Dataset](https://huggingface.co/datasets/kedarsai/indian-license-plates-with-labels).
- **Global License Plate Detector (`yolo-v9-s-608-license-plate-end2end`)**: MIT-licensed open-source ONNX model loaded via `open-image-models`.
- **Local OCR Engines**: [RapidOCR](https://github.com/RapidAI/RapidOCR) (`PP-OCRv6` small detector + `PP-OCRv5` English mobile recognizer via ONNX Runtime) and [PARSeq](https://github.com/baudm/parseq) (`baudm/parseq` via PyTorch Hub).
- **Open-Source Multimodal VLMs (Stage 2.4 & Stage 3)**: `nvidia/nemotron-3.5-super-vl-120b-a12b` (NVIDIA NIM), `qwen/qwen3.8-27b` (Groq), `google/gemma-4-26b-a4b-it:free` & `nvidia/nemotron-3.5-super-vl:free` (OpenRouter), and local Ollama (`qwen3-vl:4b-instruct` / `qwen3-vl:2b-instruct`).

### 2. Video Footage Sources & Synthetic Registry
- Publicly available traffic surveillance test clips extracted via `scripts/download_clips.py`:
  - `activa_signal.mp4` & `intersection_traffic.mp4`: [QA-POV YouTube Channel](https://www.youtube.com/watch?v=_5nGL47gNzo)
  - `highway_traffic.mp4`: [QA-POV Highway Traffic Clip](https://www.youtube.com/watch?v=tQnVX3nj3Co)
- **Synthetic Registry Privacy**: All 1,080 vehicle records, owner names, synthetic owner IDs (`SYN-*`), and camera sightings in `data/registry.db` are 100% synthetic data generated by `scripts/seed_registry.py` for non-commercial academic evaluation.

### 3. AI Coding Tools Disclosure
- **Antigravity IDE & Agentic Assistant (Google DeepMind)**: Used for architecture brainstorming, script execution, automated debugging, and test evaluation.
- All generated code has been reviewed, analyzed, debugged, and verified by Team Invictus.

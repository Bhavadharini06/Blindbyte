# 📰 Blind Byte — On-Device Newspaper Reader for the Visually Impaired

An **offline, edge-AI assistive device** that lets visually impaired individuals independently read physical newspapers. The system captures an image of a newspaper page, intelligently parses its multi-column layout, skips over photos/ads, extracts the text using OCR, and converts it into natural-sounding speech — all **100% on-device**, with zero internet dependency.

---

## 🎯 Problem Statement

Existing assistive reading apps for the visually impaired typically require an active internet connection and struggle with the broken, multi-column layout of physical newspapers. **Blind Byte** solves this by running the entire pipeline — image capture, layout parsing, OCR, and text-to-speech — locally on a Raspberry Pi.

### Technical Requirements
- **Operating Mode:** 100% offline processing on Raspberry Pi hardware
- **Layout Handling:** Accurately identifies column boundaries, reads column-by-column, and skips photo/graphic regions
- **OCR Accuracy:** ≥ 85% on standard printed newspaper text
- **Processing Latency:** ≤ 5 seconds from image capture to text extraction
- **Audio Quality:** High-quality, natural-sounding speech (no robotic eSpeak output)

### Scope
**In Scope:** Image preprocessing, newspaper column layout parsing, non-text (photo) filtering, OCR, offline natural speech synthesis
**Out of Scope:** Handwritten document translation, live news feed fetching, AI-based text summarization

---

## 🧠 Core Functionality

- **Image Capture** — Captures high-resolution images of physical newspapers
- **Layout & Graphic Parsing** — Isolates multi-column text in correct reading order; skips photo/ad regions
- **Consistent Text Extraction** — Uses PaddleOCR Mobile to read text reliably despite shadows, uneven lighting, or skewed angles
- **Natural Audio Output** — Converts extracted text into human-like speech via the offline Piper TTS engine

---

## 🏗️ System Architecture

```
NEWSPAPER (Input)
      │
      ▼
Camera Module (Logitech Brio 100, 1080p)
      │
      ▼
┌─────────────────────────────────────────┐
│           PROCESSING (On-device)         │
│  1. Image Acquisition                    │
│  2. Image Preprocessing (OpenCV)         │
│     - noise removal, alignment,          │
│       contrast enhancement, skew fix     │
│  3. Layout Detection                     │
│     - columns, headlines, reading order  │
│  4. OCR Engine (PaddleOCR Mobile)        │
│  5. Text-to-Speech Engine (Piper TTS)    │
└─────────────────────────────────────────┘
      │
      ▼
Audio Output (Speaker / Headphones)
```

**Main Controller:** Raspberry Pi 5 (4GB/8GB) — runs all on-device processing
**User Interaction:** Tactile buttons (Start / Next / Prev / Repeat / Power) + voice guidance
**Storage:** microSD card (optional local logging/image storage)
**Power:** Power bank / UPS HAT

### System Features
- ✅ Works fully offline
- ✅ Real-time processing
- ✅ Voice guidance and feedback
- ✅ Handles multi-column layouts
- ✅ Portable and affordable

---

## 🔄 Solution Evolution

The project went through four major iterations before arriving at the final architecture:

| Phase | Approach | Outcome |
|-------|----------|---------|
| **1 — Baseline** | Tesseract OCR + pyttsx3 | Blind to column layout; robotic eSpeak audio |
| **2 — Algorithmic & Audio Upgrades** | Custom OpenCV column detection + Piper TTS | Fixed audio quality; layout issues persisted |
| **3 — YOLO Trial** | Custom YOLO model for headline/text/photo detection | Promising accuracy, but too heavy for Raspberry Pi |
| **4 — Final Architecture** | PaddleOCR Mobile (replacing Tesseract & YOLO) | Deterministic, reliable, edge-optimized pipeline |

### What Worked
- **PaddleOCR Mobile** — the turning point; deterministic outputs, handled skewed angles and complex layouts reliably
- **Piper TTS** — drastically improved user experience with natural speech
- **Custom photo-skipping & column-ordering logic** — highly effective at preserving reading order

### What Didn't
- **Tesseract OCR** — inconsistent (misread background objects, unpredictably skipped headlines)
- **YOLO layout detection** — accurate but too computationally heavy for the Raspberry Pi
- **pyttsx3** — poor, robotic audio quality on Linux (eSpeak backend)

---

## 🛠️ Tech Stack

**Programming Language:** Python 3.9+

**Core Libraries / Firmware:**
- `opencv-python` (cv2) — image preprocessing, denoising, skew correction, photo-skipping
- `paddleocr` — lightweight, edge-optimized OCR
- `piper-tts` — high-quality offline text-to-speech synthesis
- `RPi.GPIO` — physical button/tactile interaction

**Design & Fabrication:**
- Autodesk Fusion 360 / SolidWorks — hardware mounting/enclosure design
- 3D print slicing software
- Laser-cut enclosure design

---

## 🔩 Hardware / Bill of Materials

| # | Item | Specification | Qty | Price (₹) |
|---|------|---------------|-----|-----------|
| 1 | Raspberry Pi 5 (8GB RAM) | ARM Cortex-A76 CPU, 64-bit | 1 | 19,618 |
| 2 | Logitech Brio 100 Webcam | Full HD 1080p | 1 | 3,899 |
| 3 | Power Bank | 10,000 mAh, USB-A | 1 | 1,500 |
| 4 | SD Card | SanDisk Ultra 64GB microSD | 1 | 1,600 |
| 5 | Raspberry Pi 5 PSU | 100–240 VAC adapter | 1 | 1,235 |
| 6 | Jumper Wires | M–M, F–F, F–F combo | 4 | 499 |
| 7 | Breadboard | REES52, battery powered | 1 | 300 |
| 8 | Push Buttons | 12V, 50mA | 1 | 199 |
| 9 | Resistor | 220 Ω | 1 | 200 |
| 10 | LEDs | 5mm diodes | 1 | 100 |
| 11 | Heat Sink | — | 1 | 300 |
| 12 | Speaker | 5W | 1 | 600 |
| 13 | Micro-HDMI to HDMI Cable | — | 1 | 459 |
| 14 | USB to Type-C Cable | Portronics Konnect X | 1 | 150 |

**Total BoM Cost: ₹30,659**

### Component Justification
- **Raspberry Pi 5:** ARM Cortex-A76 core provides the compute headroom needed to run PaddleOCR Mobile inference and Piper TTS synthesis together in real time.
- **Logitech Brio 100 (1080p):** Compact newspaper fonts required a high-resolution, fixed-focus camera; mobile-phone webcam prototyping (via IP Webcam) introduced too much perspective distortion.
- **Piper TTS:** Chosen over heavier neural TTS options (Kokoro, MegaTTS) because it balances natural, non-robotic speech with fast inference on ARM hardware.

---

## 📁 Project Structure (suggested)

```
blind-byte/
├── src/
│   ├── capture/          # Camera image acquisition
│   ├── preprocessing/    # OpenCV: denoising, skew correction, contrast
│   ├── layout/           # Column detection & reading-order logic
│   ├── ocr/               # PaddleOCR Mobile integration
│   ├── tts/               # Piper TTS integration
│   └── controller/        # GPIO / button interaction logic
├── hardware/
│   ├── 3d-design/         # Enclosure 3D print files
│   └── laser-cut/         # Laser-cut design files
├── docs/                  # Architecture diagrams, documentation
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites
- Raspberry Pi 5 (4GB/8GB) running Raspberry Pi OS
- Python 3.9+
- Logitech Brio 100 (or similar 1080p) webcam
- Speaker/headphones for audio output

### Installation
```bash
git clone <your-repo-url>
cd blind-byte
pip install -r requirements.txt
```

### Running the System
```bash
python src/main.py
```

> All processing runs on-device — no internet connection required.

---

## 👥 Team — Alpha Team 2

| Name | Role | Focus Area |
|------|------|-----------|
| Gokilshree E S | AI & DS | Edge AI system architecture, module integration, project leadership |
| Abinaya R | AI & DS | System testing, QA, technical documentation |
| Abhimanyoo K K | AI & DS | Computer vision (OpenCV), image preprocessing, layout detection |
| Abinanth N B | MCE | Raspberry Pi hardware, GPIO, thermal management, power distribution |
| Bhavadharini P | AI & DS | Offline TTS integration, user-interaction audio design |
| Shankaran A | EEE | OCR engine evaluation & optimization (PaddleOCR, EasyOCR, Tesseract) |

---

## 📎 Resources

- **Demo Video:** [Watch here](https://drive.google.com/drive/folders/18jAvepYMC_UX21-PBw2qVWkZJ42EYsrh?usp=drive_link)
- **Design Files (3D/Laser Cut):** [View here](https://drive.google.com/drive/folders/1fuSufkdPWixXwZf-2qpzZ3pcUXw2vT0m?usp=drive_link)
- **Meeting Minutes:** [View here](https://drive.google.com/drive/folders/1PuwnlbZIJdxPuFKWKS3p0b1Tfs3hVhRH?usp=drive_link)

---



## 🙏 Acknowledgments

Built as part of a product development challenge focused on accessible, offline-first assistive technology.

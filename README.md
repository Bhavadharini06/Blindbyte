# 📰 Blind Byte – Offline Newspaper-to-Audio System

## Overview

Blind Byte is an assistive technology project designed to help visually impaired individuals access printed newspaper content through audio.

The system captures newspaper pages using a camera, processes the images, extracts text using Optical Character Recognition (OCR), and converts the extracted content into speech. It focuses on an offline approach using Raspberry Pi, reducing dependency on internet connectivity.

## Problem Statement

Visually impaired individuals may face difficulties reading printed newspapers independently. Existing digital solutions may require internet access or additional manual steps.

Blind Byte aims to address this challenge through an accessible system that converts printed newspaper content into audio, with a focus on offline operation.

## Proposed Workflow

1. **Image Capture:** Capture newspaper pages using a camera.
2. **Image Preprocessing:** Use OpenCV to prepare captured images for text extraction.
3. **Text Extraction:** Use PaddleOCR Mobile to recognize printed newspaper text.
4. **Text Normalization:** Process extracted text to improve readability before speech conversion.
5. **Speech Generation:** Convert the processed text into speech using Piper TTS.
6. **Audio Output:** Play the generated speech through a speaker or headphones.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Computer Vision | OpenCV |
| OCR | PaddleOCR Mobile |
| Text-to-Speech | Piper TTS |
| Hardware | Raspberry Pi 5 |
| Camera | Logitech Brio 100 |
| Hardware Interaction | RPi.GPIO |

## Key Features

- Designed for offline newspaper-to-audio conversion.
- Camera-based newspaper image capture.
- OCR-based printed text extraction.
- Text normalization before speech generation.
- Offline text-to-speech conversion.
- Raspberry Pi-based hardware approach.
- Designed with accessibility and ease of use in mind.

## Technology Evaluation

Different technologies were researched and evaluated during development to identify suitable options for the system.

- **Tesseract OCR:** Initially explored for text recognition, but produced inconsistent results on some newspaper backgrounds.
- **YOLO:** Considered for layout and object detection, but its computational requirements were a concern for Raspberry Pi deployment.
- **PaddleOCR Mobile:** Evaluated and selected for printed text extraction.
- **Piper TTS:** Evaluated for generating speech without requiring an internet connection.
- **pyttsx3:** Explored during the initial TTS evaluation, but its voice output did not meet the desired quality.

## Project Structure

```text
Newspaper/
│
├── main.py
├── capture_frame.py
├── preprocess_image.py
├── extract_text.py
├── normalize_text.py
├── speak_text.py
├── gpio_buttons.py
├── README.md
└── .gitignore
```

## Team Contributions

We collaboratively researched and evaluated different OCR and offline Text-to-Speech technologies, with each member testing different approaches on their laptops. We worked together on selecting suitable technologies, Raspberry Pi implementation, GPIO-based button controls, hardware integration, and the physical tabletop setup. We also contributed to system testing and project documentation.

### My Contribution – Bhavadharini P

- Researched and evaluated different OCR and offline Text-to-Speech technologies.
- Set up and tested the OCR-to-TTS workflow.
- Worked on code refinement and debugging to improve text extraction and speech output.
- My implementation was taken forward for final team evaluation and integration.

## Project Outcome

Blind Byte explored an offline, Raspberry Pi-based approach to making printed newspaper content more accessible through speech. The project provided practical experience in Python, computer vision, OCR, text normalization, offline speech technologies, debugging, hardware integration, and collaborative development.

## 📎 Resources

- **Demo Video:** [Watch here](https://drive.google.com/drive/folders/18jAvepYMC_UX21-PBw2qVWkZJ42EYsrh?usp=drive_link)
- **Design Files (3D/Laser Cut):** [View here](https://drive.google.com/drive/folders/1fuSufkdPWixXwZf-2qpzZ3pcUXw2vT0m?usp=drive_link)
- **Meeting Minutes:** [View here](https://drive.google.com/drive/folders/1PuwnlbZIJdxPuFKWKS3p0b1Tfs3hVhRH?usp=drive_link)

## Acknowledgment

Developed as a team project focused on accessible technology and offline-first assistive solutions.
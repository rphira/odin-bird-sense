# ODIN Bird Sense (Youtube: https://www.youtube.com/watch?v=vniFLJppTzg&feature=youtu.be)

ODIN runs two offline bird detectors on a Jetson: **Seen** analyzes video frames and **Heard** analyzes audio. The live page shows the camera preview and updates both predictions while recording. Press **Stop** to finalize and save the synchronized clip and report; saved replay pages remain available when reports are supplied locally.

## Repository contents

- `demo/` — live capture service, synchronized Seen/Heard pipeline, and browser interface.
- `seen/` — visual bird detection and BirdTrace classifier code.
- Root Python scripts — dataset preparation and detector evaluation tools.
- `data/` — dataset manifests, source metadata, and build documentation. Raw recordings and generated audio are excluded from this repository.

LLM weights and runtime binaries, captured demo clips, generated replay reports, and the packaged `version0`/`version1` snapshots are not included. Detector model weights are also external assets and must be placed at the paths configured for the Jetson deployment.

## Detector models

- **Seen — YOLOv8n (ONNX):** detects bird regions in each video frame.
- **Seen — BirdTrace (ONNX, FP32):** classifies the detected bird crops into species labels.
- **Heard — BirdNET v3 (mixed-precision ONNX):** classifies bird sounds from audio windows.

The model files are not included; their source links can be added here later.

## System design

```mermaid
flowchart LR
    Camera[Camera video] --> Capture[FFmpeg synchronized capture]
    Mic[Microphone audio] --> Capture

    Capture --> Preview[Live preview]
    Capture --> Frames[Sample video frames at 2 fps]
    Frames --> YOLO[YOLOv8n detects bird regions]
    YOLO --> Crops[Detected bird crops]
    Crops --> Trace[BirdTrace species classifier]

    Capture --> Windows[3 second audio windows]
    Windows --> BirdNET[BirdNET v3 sound classifier]

    Trace --> Results[Timestamped Seen and Heard results]
    BirdNET --> Results
    Results --> UI[Live browser interface]

    Stop[Stop button] -. stops .-> Capture
    Capture --> Recording[Local MP4 and JSON report]
```

## Jetson live service

Install the Jetson-compatible Python dependencies and provide the Seen/Heard ONNX models, labels, FFmpeg binary, and ALSA capture configuration. The service defaults to these model paths:

- Seen detector: `~/yolov8n.onnx`
- Seen BirdTrace model and labels: `birdtrace/model.onnx`, `birdtrace/classes.json`
- Heard BirdNET model and labels: `v3-test/models/mixed.onnx`, `v3-test/labels.csv`

From the project directory, start the service with:

```bash
python3 -m demo.server --bind 192.168.55.1 --port 8765
```

Open `http://192.168.55.1:8765/live.html` for the live camera interface. The live page records continuously until **Stop** is pressed. Capture and saved replay outputs are written locally and are ignored by Git.

The Jetson deployment uses its system's JetPack/CUDA and ONNX Runtime setup; `requirements-windows.txt` is for the Windows development environment and is not a Jetson install manifest.

## Sources

1. YOLOv8n: Ultralytics YOLOv8 – GitHub · (https://github.com/ultralytics/yolov8)

2. BirdTrace FastViT-MA36-10K: Model card (10,480 classes, FP32 ONNX) · (https://huggingface.co/warden123/BirdTrace-FastViT-MA36-10K)

3. BirdNET v3: Official GitHub repository · (https://github.com/birdnet-team/birdnet-V3.0-dev)

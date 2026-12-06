ODIN Bird Sense

ODIN runs two offline bird detectors on a Jetson: Seen analyzes video frames and Heard analyzes audio. The live page shows the camera preview and updates both predictions while recording. Press Stop to finalize and save the synchronized clip and report; saved replay pages remain available when reports are supplied locally.

Repository contents
demo/ — live capture service, synchronized Seen/Heard pipeline, and browser interface.
seen/ — visual bird detection and BirdTrace classifier code.
Root Python scripts — dataset preparation and detector evaluation tools.
data/ — dataset manifests, source metadata, and build documentation. Raw recordings and generated audio are excluded from this repository.

LLM weights and runtime binaries, captured demo clips, generated replay reports, and the packaged version0/version1 snapshots are not included. Detector model weights are also external assets and must be placed at the paths configured for the Jetson deployment.

Detector models
Seen — YOLOv8n (ONNX): detects bird regions in each video frame.
Source: Ultralytics YOLOv8
Documentation: YOLOv8 model documentation
The standard YOLOv8n checkpoint is yolov8n.pt, which can be exported to ONNX.
The deployed file is yolov8n.onnx. Its provenance and checksum are not recorded in this repository, so the exact correspondence to the standard checkpoint cannot be verified.
Licensing: AGPL-3.0 or an Ultralytics Enterprise license.
Seen — BirdTrace FastViT-MA36-10K (ONNX, FP32): classifies the detected bird crops into species labels.
Model: birdtrace/model.onnx
Labels: birdtrace/classes.json
The deployed files appear to match BirdTrace FastViT-MA36-10K.
The model card describes a 10,480-class FP32 ONNX model.
License: CC BY-NC 4.0.
Heard — BirdNET v3 (mixed-precision ONNX): classifies bird sounds from audio windows.
Upstream project: BirdNET V3.0 Developer Repository
Model releases: BirdNET v3 on Zenodo
The upstream project describes its FP16 ONNX model as mixed precision.
ODIN uses v3-test/models/mixed.onnx.
The deployed file has been renamed, and no checksum is recorded, so its exact upstream release cannot currently be verified.
Model licensing and provenance

The model files are not included in this repository and must be obtained separately.

The licensing conditions differ between models:

YOLOv8n: AGPL-3.0 or a commercial Enterprise license from Ultralytics.
BirdTrace: CC BY-NC 4.0, which restricts commercial use.
BirdNET v3: refer to the license and terms accompanying the specific upstream model release.

The deployed YOLOv8n and BirdNET files cannot be tied to exact upstream releases based on the information currently stored in the repository. Recording SHA-256 checksums and upstream release identifiers would improve reproducibility.

System design
mermaid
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

Jetson optimizations

ODIN uses lightweight models and GPU acceleration to manage inference throughput on the Jetson platform.

Current optimizations include:

YOLOv8n: uses the lightweight nano model for visual detection.
BirdNET v3: uses the upstream mixed-precision ONNX model.
ONNX Runtime with CUDA: uses GPU acceleration for model inference.
Frame sampling: Seen processes video frames at 2 FPS to reduce computational load.

The current implementation does not use TensorRT engine conversion or additional model quantization.

BirdTrace remains an FP32 ONNX model; it has not been converted to FP16 or quantized. Therefore, these optimizations should not be described as a complete TensorRT or INT8 deployment.

Jetson live service

Install the Jetson-compatible Python dependencies and provide the Seen/Heard ONNX models, labels, FFmpeg binary, and ALSA capture configuration. The service defaults to these model paths:

Seen detector: ~/yolov8n.onnx
Seen BirdTrace model and labels: birdtrace/model.onnx, birdtrace/classes.json
Heard BirdNET model and labels: v3-test/models/mixed.onnx, v3-test/labels.csv

From the project directory, start the service with:

bash
python3 -m demo.server --bind 192.168.55.1 --port 8765


Open http://192.168.55.1:8765/live.html for the live camera interface. The live page records continuously until Stop is pressed. Capture and saved replay outputs are written locally and are ignored by Git.

The Jetson deployment uses its system's JetPack/CUDA and ONNX Runtime setup; requirements-windows.txt is for the Windows development environment and is not a Jetson install manifest.

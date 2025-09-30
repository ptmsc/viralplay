---
title: Viralplay
emoji: 🔥
colorFrom: pink
colorTo: purple
sdk: gradio
sdk_version: 5.15.0
app_file: app.py
pinned: false
---

# Viralplay 🔥

An AI-powered video processing application that automatically converts horizontal football match videos (16:9) into engaging vertical short-form content (9:16) optimized for social media platforms like TikTok, Instagram Reels, and YouTube Shorts.

## Features

- **Smart Frame Extraction**: Automatically identifies and extracts key moments from football videos
- **Object Detection**: Uses YOLOv8 to detect footballs and players in each frame
- **Intelligent Cropping**: Dynamically crops frames to 9:16 aspect ratio while keeping the ball and players in view
- **Automated Processing**: End-to-end pipeline from video upload to short-form video generation
- **Web Interface**: Easy-to-use Gradio interface with preview functionality

## How It Works

The application processes videos through four main stages:

1. **Frame Extraction**: Extracts frames from the uploaded video at the original frame rate
2. **Key Frame Detection**: Identifies frames containing a football (sports ball) and adds context frames before major movements
3. **Smart Cropping**: Crops each key frame to 9:16 aspect ratio while preserving important objects:
   - Prioritizes keeping the football in frame
   - Falls back to centering on player groups when no ball is detected
   - Maintains consistent cropping across consecutive frames for smooth transitions
4. **Video Generation**: Compiles cropped frames into a final video at 24 FPS

## Technology Stack

- **Gradio**: Web interface framework
- **YOLOv8**: Object detection for identifying footballs and players
- **OpenCV**: Video processing and frame manipulation
- **FFmpeg**: Frame extraction
- **Ultralytics**: YOLO model implementation

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Web Interface

```bash
python app.py
```

Then open your browser and navigate to the provided local URL. Upload a football video and click "Process Video" to generate your short-form video.

### Programmatic Usage

See [handlers/app_yolo.py](handlers/app_yolo.py) for a command-line example:

```python
import handlers.video_handler as vh
import handlers.frame_handler_yolo as fh

# Extract frames
vh.extract_frames_by_rate(video_path, all_frames_folder, frame_rate)

# Detect key frames
fh.extract_key_frames(all_frames_folder, key_frames_folder, original_fps, model_path)

# Crop frames to 9:16
fh.crop_preserve_key_objects(key_frames_folder, cropped_frames_folder, model_path, (360, 640))

# Generate final video
vh.create_video_from_frames(cropped_frames_folder, output_video_path, target_fps, (360, 640))
```

## Requirements

- Python 3.8+
- GPU support recommended (uses `spaces.GPU` decorator for Hugging Face Spaces deployment)
- See [requirements.txt](requirements.txt) for full dependency list

## Project Structure

```
viralplay/
├── app.py                              # Main Gradio application
├── handlers/
│   ├── video_handler.py               # Video I/O operations
│   ├── frame_handler_yolo.py          # YOLO-based frame processing
│   ├── app_yolo.py                    # CLI processing example
│   └── app_yolo_test.py               # Testing utilities
├── input_data/                        # Sample input videos
└── output_data/                       # Generated outputs
```

## Configuration

- **Model**: Uses YOLOv8 Nano (`yolov8n.pt`) for fast inference
- **Output Resolution**: 360x640 (9:16 aspect ratio)
- **Target FPS**: 24 frames per second
- **Detection Confidence**: 0.1 threshold for object detection

## Deployment

This application is designed to be deployed on Hugging Face Spaces with GPU support. The `@spaces.GPU(duration=150)` decorator ensures GPU access for processing.

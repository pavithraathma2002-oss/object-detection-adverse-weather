# object-detection-adverse-weather

A two-stage object detection pipeline built for adverse weather conditions. Instead of throwing a pretrained model at foggy or rainy images and hoping for the best, we built a preprocessing stage that cleans the image first — dehazing or deraining depending on detected weather — and then runs a custom-trained YOLOv8 on the cleaned output.

Built as a university project at Technology Campus Cham. Team of four.

---

## The Problem

Pretrained YOLO models are trained on clean, well-lit images. In fog, rain, or low light, detection accuracy drops significantly — missed detections, wrong bounding boxes, low confidence scores. This matters a lot for autonomous driving and surveillance systems.

---

## Our Approach

Rather than just fine-tuning YOLO on adverse weather images directly, we added a preprocessing stage:

```
Input Image → Weather Classifier (CNN) → Dehazing / Deraining → YOLOv8 Detection
```

**Stage 1 — Weather Classification**
A CNN classifier (3x Conv2D + MaxPooling, Adam optimizer) identifies whether the input is foggy, rainy, or clear. Routes the image to the correct preprocessing pipeline.

**Stage 2A — Dehazing**
Uses airlight estimation and transmission map computation to mathematically remove atmospheric haze. The transmission map tells us how much light reaches each pixel — we invert the haze model to recover the original scene.

**Stage 2B — Deraining**
Uses guided filters to separate low-frequency (scene content) and high-frequency (rain streaks) components. The rain streaks live in the high-frequency layer — we filter them out and reconstruct the clean image with edge enhancement.

**Stage 3 — Object Detection**
Custom YOLOv8 fine-tuned on the DAWN dataset. Detects 6 classes: cars, trucks, motorcycles, bicycles, humans, buses.

---

## Dataset

**DAWN (Detection in Adverse Weather Nature)** — 2,000+ images of real driving scenes under fog, rain, snow, and normal conditions.

Annotated manually using Roboflow — bounding boxes drawn for all 6 classes, exported in YOLO format.

---

## Results

Custom-trained model with preprocessing consistently outperforms the pretrained baseline on adverse weather conditions, particularly on foggy and rainy scenes where pretrained YOLO misses detections entirely.

Pretrained models perform well in clear (summer) conditions but degrade noticeably in fog and rain. Our pipeline maintains detection quality across weather types.

---

## Tech Stack

| Component | Tool |
|-----------|------|
| Object Detection | YOLOv8 (Ultralytics) |
| Image Enhancement | OpenCV, guided filters, airlight estimation |
| Weather Classification | Keras CNN |
| Data Annotation | Roboflow |
| Dataset | DAWN |
| Language | Python |

---

## Project Structure

```
object-detection-adverse-weather/
├── main.py                          ← full pipeline runner
├── obj_detect.py                    ← YOLOv8 inference
├── Image_preprocessing.py           ← dehazing + deraining logic
├── instancenormalization.py         ← custom instance norm layer
├── cycleGAN_model.py                ← CycleGAN implementation
├── predict.py                       ← inference script
├── DataPreparation.ipynb            ← dataset prep and annotation
├── Image Weather Classification.ipynb ← CNN weather classifier
├── TrainingYolo.ipynb               ← YOLOv8 fine-tuning
├── TrainA/                          ← domain A training images
├── TrainB/                          ← domain B training images
└── requirements.txt
```

---

## Setup

```bash
git clone https://github.com/sidharth-1005/object-detection-adverse-weather.git
cd object-detection-adverse-weather
pip install -r requirements.txt
```

Update the dataset paths in `main.py` to point to your local DAWN dataset, then:

```bash
python main.py
```

---

## What I learned

- How classical image restoration techniques (guided filters, dark channel prior) complement deep learning rather than compete with it
- Why domain-specific fine-tuning matters — pretrained COCO weights are blind to rain streaks
- How to build and annotate a custom dataset end-to-end using Roboflow
- The tradeoffs between CycleGAN-based enhancement vs classical filtering for real-time use

---



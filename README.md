# Mahindra AI Car Model Object Detection

A custom YOLOv8 object detection web application built with **Python**, **FastAPI**, and **HTML/CSS/JavaScript** that detects Mahindra vehicles in uploaded images and identifies their **Manufacturer Company** and **Exact Model Name**.

## 1. Custom Dataset (Web Scraped)
- **Dataset Source:** Custom-built dataset web-scraped from Bing Images using `icrawler` (`1_scrape_cars.py`) and automatically annotated into YOLO bounding-box format with strict single-vehicle quality filtering (`2_auto_label.py`) across an 80/20 train/validation split.
- **Custom Object Categories (5 Mahindra Models — Non-Standard COCO Classes):**
  1. `Mahindra Bolero`
  2. `Mahindra Scorpio N`
  3. `Mahindra Thar`
  4. `Mahindra XUV 3XO`
  5. `Mahindra XUV700`

## 2. Model Architecture & Training
- **Base Architecture:** YOLOv8s (`ultralytics`) trained at 640px resolution for 40 epochs on the custom 5-class Mahindra dataset.
- **Inference Confidence Threshold:** Set to `0.65` in `app.py` to prevent false positives on non-Mahindra vehicles, buses, or people.
- **Evaluation Charts:** Training loss curves and validation Precision/Recall/mAP plots are included in `results (1).png`.

## 3. Project Structure
- `1_scrape_cars.py` — Multi-threaded web scraper (`icrawler`) to collect high-resolution exterior images.
- `2_auto_label.py` — Quality-filtered bounding-box generator, YOLO label formatter, and `data.yaml` builder.
- `best (1).pt` — Custom-trained YOLOv8 weights file.
- `results (1).png` — Training and validation evaluation graphs.
- `app.py` — FastAPI backend serving the UI and `/predict` inference endpoint.
- `index.html` — Interactive frontend interface with drag-and-drop upload, image preview, and vehicle identification cards.

## 4. How to Run Locally
1. Install required dependencies:
   ```bash
   python -m pip install ultralytics opencv-python fastapi uvicorn python-multipart icrawler
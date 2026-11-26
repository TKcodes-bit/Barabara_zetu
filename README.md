# Barabara Zetu AI
## Intelligent Road Damage Detection and Monitoring System

[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://www.python.org/)
[![YOLO](https://img.shields.io/badge/Model-YOLO11n-green)](https://docs.ultralytics.com/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Deployment-Docker-2496ED)](https://www.docker.com/)

**Barabara Zetu AI** is an end-to-end machine learning system designed to detect and classify road damage from images using computer vision and deep learning.

The system uses a custom-trained YOLO11n object detection model to identify four categories of road damage: longitudinal cracks, transverse cracks, alligator cracks and potholes.

It provides an interface for image-based predictions, model monitoring, dataset management and model retraining. The system is designed to demonstrate how machine learning models can be developed, 
evaluated, deployed and maintained in a practical application.

---

# 1. Project Objectives

The main objectives of Barabara Zetu AI are to:

- Develop a computer vision model for road damage detection.
- Classify road damage into four predefined categories.
- Localize detected damage using bounding boxes.
- Provide real-time image prediction through a REST API.
- Support bulk image processing and dataset uploads.
- Implement a retraining pipeline using newly uploaded and annotated data.
- Monitor model availability and prediction performance.
- Containerize and deploy the application.
- Evaluate the deployed system under different workloads.

# 2. Problem Statement

Road damage, including cracks and potholes, presents challenges for road safety, infrastructure maintenance and transportation efficiency.

Traditional road inspection methods often require manual observation and reporting. These methods can be time-consuming and difficult to scale across large road networks.

Barabara Zetu AI explores an automated approach using computer vision to identify visible road damage from images.

By applying object detection, the system can identify the location and category of damage within an image, potentially supporting more efficient road inspection and maintenance workflows.

# 3. Technology Stack

| Component | Technology | Purpose |
|---|---|---|
| Programming language | Python | Main development language |
| Deep learning | PyTorch | Model training and inference |
| Object detection | Ultralytics YOLO11n | Road damage detection |
| Dataset processing | Python, OpenCV | Image and annotation preprocessing |
| Model development | Google Colab | GPU-based training |
| Backend | FastAPI | Prediction and management API |
| Frontend | Streamlit | Interactive dashboard |
| Data handling | Pandas, NumPy | Data processing and analysis |
| Visualization | Matplotlib | Training and evaluation visualizations |
| Containerization | Docker | Application packaging |
| Orchestration | Docker Compose | Multi-service management |
| Load testing | Locust | Performance and scalability testing |
| Deployment | [INSERT HOSTING PLATFORM] | Cloud deployment |

# 4. Dataset

## 4.1 Dataset Source

The project uses the **Road Damage Detection 2022 (RDD2022)** dataset.

Dataset source: https://figshare.com/articles/dataset/RDD2022/21431547

The dataset contains road images collected from multiple countries and annotated with road damage categories.

The project uses the India subset for model development.

**Dataset licence:** Creative Commons Attribution 4.0 International (CC BY 4.0). Refer to the original dataset publication and licence when redistributing or using the dataset.

## 4.2 Dataset Preparation

The original India dataset contained:

- 7,706 training images.
- 7,706 corresponding XML annotation files.
- 1,959 official test images without corresponding labels.

The images were checked for consistency, dimensions, corruption and annotation validity.

Image properties:

| Property | Value |
|---|---|
| Image dimensions | 720 × 720 pixels |
| Image format | JPG |
| Training images | 7,706 |
| Annotation files | 7,706 |
| Corrupted images detected | 0 |

## 4.3 Target Classes

Four road damage categories were selected.

| Class ID | Class Code | Damage Category | Annotation Count |
|---|---|---|---:|
| 0 | D00 | Longitudinal cracks | 1,555 |
| 1 | D10 | Transverse cracks | 68 |
| 2 | D20 | Alligator cracks | 2,021 |
| 3 | D40 | Potholes | 3,187 |
| | | **Total** | **6,831** |

Other damage categories outside the project's scope were excluded.

Images containing only out-of-scope damage were not incorrectly treated as clean road images.

## 4.4 Dataset Splitting

The prepared dataset contained 7,144 images, consisting of target-positive images and clean-background images.

An image-level iterative multilabel splitting strategy was used to distribute the data while reducing class imbalance between subsets.

| Dataset split | Images |
|---|---:|
| Training | 5,000 |
| Validation | 1,072 |
| Internal testing | 1,072 |
| **Total** | **7,144** |

The splits were checked for image overlap to prevent the same image from appearing in multiple subsets.

## 4.5 YOLO Dataset Structure

The prepared dataset follows the YOLO object detection format.

```text
yolo_dataset/
│
├── images/
│   ├── train/
│   ├── val/
│   └── test/
│
├── labels/
│   ├── train/
│   ├── val/
│   └── test/
│
└── data.yaml
```

The annotation files contain normalized bounding-box coordinates and class identifiers in YOLO format.

# 5. Model Architecture

The project uses **YOLO11n**, a lightweight object detection architecture from Ultralytics.

The model was selected to explore the balance between detection performance and computational efficiency.

The model performs two primary tasks:

1. Object classification: identifying the type of road damage.
2. Object localization: identifying the position of the damage through bounding boxes.

The four output classes are:

```python
CLASS_NAMES = {
    0: "D00",
    1: "D10",
    2: "D20",
    3: "D40"
}
```

The model was initialized using pretrained YOLO weights and fine-tuned on the prepared RDD2022 dataset.

# 6. Model Training and Experiments

Model development was conducted using Google Colab with GPU acceleration.

The initial training experiment used an NVIDIA Tesla T4 GPU.

## 6.1 Baseline Experiment

The baseline YOLO11n configuration used:

| Parameter | Configuration |
|---|---|
| Architecture | YOLO11n |
| Epochs | 50 |
| Image size | 640 × 640 |
| Batch size | 16 |
| Optimizer | AdamW |
| Random seed | 42 |
| Early stopping patience | 10 |
| Hardware | NVIDIA Tesla T4 |

The model was trained on the training subset and evaluated using the validation subset.

## 6.2 Baseline Evaluation Results

The baseline model achieved the following validation results:

| Metric | Result |
|---|---:|
| Precision | 0.483 |
| Recall | 0.277 |
| mAP@50 | 0.252 |
| mAP@50–95 | 0.0957 |

The results demonstrate that the model learned to identify road damage, although its detection performance leaves room for improvement.

D20 (alligator cracks) showed the strongest validation mAP@50 among the four classes.

D10 (transverse cracks) presented a particular challenge due to its low representation in the validation subset.

## 6.3 Hyperparameter Tuning

A second experiment uses Ultralytics' hyperparameter tuning functionality to explore alternative training configurations.

The tuning process explores:

- Initial learning rate.
- Final learning-rate factor.
- Weight decay.
- Warmup epochs.
- Mosaic augmentation.
- MixUp augmentation.
- Image scaling.
- Image translation.
- HSV saturation and value augmentation.

The tuning experiment is configured for six iterations, with 15 epochs per iteration.

The objective is to identify a configuration that improves validation performance.

**Final tuning results:** [INSERT VERIFIED RESULTS AFTER ALL ITERATIONS]

**Selected hyperparameters:** [INSERT FINAL BEST CONFIGURATION]

## 6.4 Final Model Evaluation

After selecting the best configuration, a full training run is conducted using the selected hyperparameters.

The final model is evaluated on the held-out internal test subset.

Evaluation metrics include:

- Precision.
- Recall.
- F1-score.
- mAP@50.
- mAP@50–95.
- Per-class detection performance.
- Inference time.

Final test results:

| Metric | Final result |
|---|---:|
| Precision | [INSERT] |
| Recall | [INSERT] |
| F1-score | [INSERT] |
| mAP@50 | [INSERT] |
| mAP@50–95 | [INSERT] |
| Average inference time | [INSERT] |

# 7. System Architecture

Barabara Zetu AI follows a modular architecture that separates the user interface, prediction API and model training functionality.

```text
                 USER
                   |
                   v
          STREAMLIT DASHBOARD
                   |
                   v
              FASTAPI
                   |
          -------------------
          |        |        |
          v        v        v
       Health   Prediction  Upload
          |        |        |
          |        v        |
          |     YOLO11n     |
          |        |        |
          |        v        |
          |    Detection    |
          |     Results     |
          |                 |
          -------------------
                   |
                   v
             DATA STORAGE
                   |
                   v
          RETRAINING WORKER
                   |
          -------------------
          |        |        |
          v        v        v
       Validate Preprocess Train
                   |
                   v
             Model Evaluation
                   |
                   v
             Model Promotion
```

The prediction service handles inference requests independently of the retraining worker to reduce interference between resource-intensive training operations and normal application usage.

# 8. Repository Structure

The final repository is organized as follows:

```text
Barabara_zetu/
│
├── api/
│   ├── __init__.py
│   └── main.py
│
├── dashboard/
│   └── app.py
│
├── src/
│   ├── __init__.py
│   ├── model.py
│   ├── prediction.py
│   ├── preprocessing.py
│   └── retraining.py
│
├── models/
│   └── best.pt
│
├── data/
│   ├── incoming/
│   ├── processed/
│   └── temp/
│
├── outputs/
│   ├── training/
│   ├── tuning/
│   └── evaluation/
│
├── tests/
│   ├── test_api.py
│   └── test_prediction.py
│
├── notebooks/
│   └── road_damage_training.ipynb
│
├── locustfile.py
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── .gitignore
└── README.md
```

Large datasets, temporary images and model checkpoints should be stored outside Git where appropriate. The final model artifact should be made available through the project submission's designated 
model storage location.

# 9. API Documentation

The backend is implemented using FastAPI.

## 9.1 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Returns API information |
| GET | `/health` | Checks API and model status |
| POST | `/predict` | Performs single-image inference |
| POST | `/upload-data` | Uploads and stores multiple images |
| POST | `/retrain` | Triggers model retraining |

Additional endpoints for batch inference, retraining status and evaluation results may be included in the final implementation.

## 9.2 Starting the API Locally

Create and activate a Python virtual environment.

```bash
python3.12 -m venv .venv

source .venv/bin/activate

python -m pip install --upgrade pip

pip install -r requirements.txt
```

Start the API:

```bash
uvicorn api.main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

Interactive API documentation:

```text
http://127.0.0.1:8000/docs
```

## 9.3 Example Prediction Request

A client uploads a JPG or PNG image to the prediction endpoint.

```bash
curl -X POST \
  "http://127.0.0.1:8000/predict" \
  -H "accept: application/json" \
  -F "file=@road_image.jpg"
```

The response contains:

- Prediction status.
- Image filename.
- Model name.
- Total number of detections.
- Detected damage classes.
- Confidence scores.
- Bounding-box coordinates.
- Prediction timestamp.

# 10. Prediction Process

The prediction pipeline follows these steps:

1. A user selects an image through the dashboard.
2. The image is uploaded to the FastAPI prediction endpoint.
3. The API validates the image format.
4. The model manager loads or retrieves the trained YOLO11n model.
5. The model processes the image.
6. Detected objects are extracted from the model output.
7. Each detection is assigned a damage class and confidence score.
8. Bounding-box coordinates are returned to the frontend.
9. The dashboard displays the annotated image and prediction summary.

Supported input formats:

- JPG.
- JPEG.
- PNG.

# 11. Model Retraining Pipeline

The retraining functionality allows the system to incorporate newly collected and annotated road images.

The pipeline consists of the following stages:

## 11.1 Data Upload

Users upload new road images and their corresponding annotations.

## 11.2 Data Storage

Uploaded files are saved in an organized storage structure and registered in the dataset manifest or database.

## 11.3 Data Validation and Preprocessing

The preprocessing stage:

- Checks supported image formats.
- Verifies annotation files.
- Checks class identifiers.
- Validates bounding-box coordinates.
- Detects missing or corrupted files.
- Converts annotations into the required YOLO format.
- Organizes valid samples for training.

## 11.4 Model Retraining

The retraining worker initializes a new training experiment using the previously trained custom YOLO11n model as pretrained weights.

The training process uses the prepared dataset and selected training configuration.

## 11.5 Model Evaluation and Promotion

The newly trained model is evaluated before deployment.

The new checkpoint is promoted only when it satisfies the project's evaluation requirements.

The existing production model remains available if the new model fails evaluation.

**Retraining implementation details and measured results:** [INSERT FINAL VERIFIED DETAILS]

# 12. Streamlit Dashboard

The frontend provides an interactive interface for using and monitoring the system.

The final dashboard includes:

### Dashboard Overview
- API health status.
- Model availability.
- Model information.
- Dataset insights.
- Model performance summaries.

### Single Image Detection
- Image upload.
- Prediction execution.
- Annotated image visualization.
- Damage category identification.
- Confidence scores.
- Bounding-box coordinates.

### Bulk Image Processing
- Multiple image uploads.
- Batch inference.
- Individual prediction results.
- Successful and failed request summaries.

### Model Performance
- Precision and recall.
- F1-score.
- mAP@50.
- mAP@50–95.
- Per-class performance.
- Training and validation loss visualizations.

### Model Retraining
- New dataset upload.
- Data validation.
- Retraining initiation.
- Training progress.
- Evaluation results.
- Model promotion status.

# 13. Dockerization and Deployment

Docker is used to package the application and its dependencies into reproducible environments.

Docker Compose coordinates the application services.

The final deployment contains:

- FastAPI inference service.
- Streamlit dashboard.
- Retraining worker.
- Persistent storage for incoming data and model artifacts.

## Running with Docker Compose

Build and start the services:

```bash
docker compose up --build
```

Stop the services:

```bash
docker compose down
```

**Deployment configuration:** [INSERT FINAL DETAILS]

**Live dashboard:** [INSERT DEPLOYED DASHBOARD URL]

**Live API:** [INSERT DEPLOYED API URL]

**API documentation:** [INSERT DEPLOYED API DOCS URL]

# 14. Performance and Load Testing

Locust is used to simulate concurrent users interacting with the prediction API.

The purpose is to evaluate system performance under different workloads and container configurations.

The performance evaluation considers:

- Average response time.
- Median response time.
- 95th-percentile response time.
- Requests per second.
- Failure rate.
- CPU utilization.
- Memory utilization.

The system is tested using different numbers of Docker containers to examine how additional service instances affect throughput and latency.

## Load Testing Results

| Containers | Concurrent Users | Requests/Second | Average Latency | P95 Latency | Failure Rate |
|---|---:|---:|---:|---:|---:|
| 1 | [INSERT] | [INSERT] | [INSERT] | [INSERT] | [INSERT] |
| 2 | [INSERT] | [INSERT] | [INSERT] | [INSERT] | [INSERT] |
| 3 | [INSERT] | [INSERT] | [INSERT] | [INSERT] | [INSERT] |

Final results should be based on actual Locust experiments.

# 15. Installation and Usage

## Prerequisites

- Python 3.12.
- Git.
- Docker and Docker Compose.
- Access to the trained YOLO model weights.
- Sufficient system resources for model inference.

## Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Barabara_zetu.git

cd Barabara_zetu
```

## Install Dependencies

```bash
python3.12 -m venv .venv

source .venv/bin/activate

pip install -r requirements.txt
```

## Configure Model Weights

Place the trained model checkpoint in:

```text
models/best.pt
```

Alternatively, configure the model location using the environment variable:

```bash
export YOLO_MODEL_PATH=models/best.pt
```

## Start the Backend

```bash
uvicorn api.main:app --reload
```

## Start the Dashboard

Open a second terminal:

```bash
streamlit run dashboard/app.py
```

The dashboard will normally be available at:

```text
http://localhost:8501
```

# 16. Limitations

The project has several limitations that should be considered when interpreting its results.

1. **Dataset imbalance:** The four road damage classes are not equally represented, particularly D10.
2. **Detection performance:** The baseline model demonstrates room for improvement in precision and recall.
3. **Dataset coverage:** The model was developed using the India subset of RDD2022, so its performance in other geographical environments requires further evaluation.
4. **Image quality:** Detection performance may vary depending on image resolution, lighting, road conditions and camera angle.
5. **Generalization:** Performance on unseen road types and environmental conditions requires additional testing.
6. **Deployment resources:** Object detection and retraining require computational resources that may differ between local and cloud environments.

The system is intended as a road inspection support tool and should not be treated as a replacement for professional infrastructure assessment.

# 17. Future Improvements

Potential future improvements include:

- Expanding the training dataset with additional geographical regions.
- Improving representation of underrepresented damage classes.
- Evaluating larger YOLO architectures.
- Improving data augmentation and hyperparameter optimization.
- Introducing automated model monitoring.
- Adding dataset versioning and model version tracking.
- Implementing scheduled and condition-triggered retraining.
- Integrating geolocation information for road damage mapping.
- Developing a mobile-friendly road inspection interface.

# 18. Reproducibility and Project Artifacts

The project submission includes the following artifacts:

| Artifact | Location |
|---|---|
| Training notebook | `notebooks/road_damage_training.ipynb` |
| Best trained model | `models/best.pt` |
| Training outputs | `outputs/training/` |
| Tuning results | `outputs/tuning/` |
| Evaluation outputs | `outputs/evaluation/` |
| API implementation | `api/main.py` |
| Prediction implementation | `src/prediction.py` |
| Retraining implementation | `src/retraining.py` |
| Dashboard | `dashboard/app.py` |
| Load testing script | `locustfile.py` |

Large model files and datasets should be provided through the designated Google Drive submission folder or another approved artifact-storage location rather than committed directly to GitHub.

# 19. Demonstration Video

A demonstration video is provided to show the complete system workflow.

The demonstration covers:

1. Introduction to the project and system architecture.
2. Opening the deployed dashboard.
3. Uploading a road image.
4. Running road damage detection.
5. Viewing the predicted classes, confidence scores and bounding boxes.
6. Uploading additional annotated training data.
7. Demonstrating data validation and preprocessing.
8. Triggering and monitoring model retraining.
9. Evaluating the newly trained model.
10. Demonstrating the deployed API and system monitoring.

**Video demonstration:** (https://drive.google.com/drive/folders/1dh-DpiEX66uQnSWpe2ZYYJzqhO5Z6kta?usp=drive_link)

# 20. Contributors

**Project:** Barabara Zetu AI

**Institution:** African Leadership University

**Developer:** [INSERT CONTRIBUTOR DETAILS]

# 21. Acknowledgements and References

The project acknowledges the creators of the Road Damage Detection 2022 dataset and the developers of the open-source technologies used in the implementation.

Key references:

- RDD2022 dataset: https://figshare.com/articles/dataset/RDD2022/21431547
- Ultralytics documentation: https://docs.ultralytics.com/
- FastAPI documentation: https://fastapi.tiangolo.com/
- Streamlit documentation: https://docs.streamlit.io/
- PyTorch documentation: https://pytorch.org/docs/
- Docker documentation: https://docs.docker.com/
- Locust documentation: https://docs.locust.io/

---

**Barabara Zetu AI — Applying Computer Vision to Road Infrastructure Monitoring.**
TOM@MacBook-Pro Barabara_zetu % 

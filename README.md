# Traffic & Vehicle Object Detection — Deployment Pipeline

A YOLOv8-based object detection system for traffic/CCTV imagery, deployed via ONNX export and served through a FastAPI endpoint and hosted in AWS server.

## Demo

Live URL: http://13.62.189.78:8000/docs

https://github.com/user-attachments/assets/44106f12-9f05-4930-a999-e86ad0a6077c


## EVALUATION

- **Model**: YOLOv8, exported to ONNX for lightweight, framework-independent inference
- **Classes (11)**: pickup_truck, car, articulated_truck, bus, motorized_vehicle, work_van, single_unit_truck, pedestrian, bicycle, non-motorized_vehicle, motorcyclE
- **Metrics**: Accuracy, Precision, Recall, Average-Precision, mAP50, mAP50-95, F1 Curve, Confusion_Matrix

<img width="3000" height="2250" alt="confusion_matrix_normalized" src="https://github.com/user-attachments/assets/5da4e9c9-0cb8-46bd-a202-fa7c0699dcd5" />
<img width="2400" height="1200" alt="results" src="https://github.com/user-attachments/assets/3f3502a9-272a-481b-843f-e07f8fa2b109" />
<img width="2250" height="1500" alt="BoxF1_curve" src="https://github.com/user-attachments/assets/f876941f-69b0-47c0-bd76-8f4cb14b9f12" />


The current model was trained on a class-imbalanced, low-resolution CCTV traffic dataset, which produces two measurable effects:

- **Classification confidence** is strong for well-represented classes (e.g., cars at 0.94 confidence in testing) but weak for underrepresented ones
  **Bounding box localization** is imprecise due to inconsistent annotation quality in the source data
  **Confidence Threshold Cut-off** is chosen from the F1 Curve, where the blue line indicating a chosen threshold between 0.2 to 0.4 where the model's performance is good across classes

  ## Architecture

```mermaid
flowchart TD
  A[Browser] --> B[Security group: port 8000]
  subgraph AWS[AWS eu-north-1]
    B --> E
    subgraph EC2[EC2 t3.micro]
      subgraph D[Docker container]
        E[uvicorn] --> F[FastAPI /predict] --> G[ONNX Runtime]
      end
    end
  end
```

```mermaid
flowchart LR
  M[Your Mac] -->|git push main| G[GitHub] --> A[GitHub Actions] --> X[EC2]
```

  
3. **Benchmark externally** — compare against a public dataset like BDD100K or MIO-TCD to isolate whether performance gaps stem from data quality or model architecture.

These are data-centric improvements — the deployment pipeline (ONNX export, FastAPI serving, containerization) is independent of model quality and would carry over unchanged to an improved model.

## Deployment Pipeline

- [x] Rung 3 — Containerization (Docker)
- [x] Rung 4 — Cloud deployment
- [ ] Rung 5 — Skipped (domain + HTTPS not needed for this stage)
- [x] Rung 6 — CI/CD (automated build + deploy on push via GitHub Actions)
- [x] Rung 7 — Load testing + documentation polish

## Tech Stack

- YOLOv8 (Ultralytics)
- ONNX Runtime
- FastAPI
- OpenCV (NMS)
- NumPy, Pillow

## Load Testing Results

Load tested the live `/predict` endpoint (AWS EC2, t3.micro) using Locust at increasing concurrency levels:

| Concurrent Users | Median (ms) | p95 (ms) | RPS | Failures |
|---|---|---|---|---|
| 10 | 380 | 700 | 5.4 | 0 |
| 20 | 1100 | 1500 | 7.6 | 0 |
| 50 | 5000 | 5800 | 7.2 | 0 |

**Finding:** Throughput plateaus around 7-8 RPS regardless of concurrent load, while latency scales sharply past 20 users. This points to single-worker, CPU-bound inference on a t3.micro as the bottleneck — the server queues requests rather than processing them in parallel. Zero failures at every load level, so the system degrades gracefully (slower) rather than crashing under load.

**Next step to improve throughput:** run multiple uvicorn workers, or move to a larger instance type with more CPU.

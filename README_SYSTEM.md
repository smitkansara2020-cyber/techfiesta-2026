# Crop Disease & Pest Early Warning System

An intelligent, multimodal crop monitoring and early warning system designed for growers and field scouts. Rather than waiting for visible disease symptoms to appear, this system combines continuous in-field sensor time-series (soil moisture, leaf wetness, temperature, humidity) with canopy cameras and domain-adapted AI to predict disease risk **3 to 7 days before symptoms become visible**.

---

## 🎯 Target Pilot
- **Crop:** Tomato (*Solanum lycopersicum*)
- **Target Disease:** Early Blight (*Alternaria solani*) — caused by prolonged leaf wetness & warm incubation temps.
- **Target Pest:** Whitefly (*Bemisia tabaci*) — monitored via canopy object counting.

---

## 🏗️ Architecture & AI Capabilities

1. **Environmental Time-Series Forecasting:**
   - **Tom-Cast DSV Rule Baseline:** Computes cumulative Disease Severity Values from temperature and hours of leaf wetness.
   - **Karpathy-Inspired PyTorch Transformer:** A custom sequence self-attention model attending across chronological sensor observations with causal masking.

2. **Computer Vision Stack:**
   - **Leaf Symptom Classifier:** Transfer learning with MobileNetV3 backbone extracting 576-dim penultimate embeddings.
   - **Whitefly Pest Detector:** Color-saliency and morphological speck analysis providing 2D bounding boxes and pest counts.
   - **Quality Gate:** Automated Laplacian variance sharpness and exposure checks that reject blurred or degraded captures.

3. **Multimodal Fusion & Farm Personalization:**
   - **Cross-Projection Fusion Network:** Jointly fuses visual embeddings with sensor sequence representations.
   - **Diurnal Baseline Learner:** Learns 24-hour microclimatic distributions per zone to identify soil waterlogging and abnormal dew retention.
   - **Farm-Specific Calibrator:** Platt scaling adapting model predictions using local verified scout outcomes.

4. **Grounded Grower Assistant (RAG + Agentic Tools):**
   - Hybrid BM25 keyword + semantic search over university extension scouting guides.
   - Grounded explanations detailing exact sensor telemetry, visual findings, and cited literature.

5. **Interactive Web Dashboard & Scout Logging:**
   - Real-time priority-ranked zone alerts.
   - Live sensor trend graphs (Chart.js) and canopy photo viewer.
   - Closed-loop feedback interface where scouts record inspection outcomes (Confirmed / Clean / Other) to trigger live model calibration.

---

## 🚀 Quickstart & Usage

### 1. Run Verification Test Suites
```powershell
$env:PYTHONPATH="."
python tests/test_phases_1_and_2.py
python tests/test_phases_3_and_4.py
```

### 2. Run Full Pilot Simulation & Evaluation
```powershell
$env:PYTHONPATH="."
python src/orchestrator.py
```

### 3. Launch the Interactive Web Dashboard
```powershell
python -m uvicorn src.dashboard:app --host 127.0.0.1 --port 8000
```
Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** in your browser to inspect the live dashboard.

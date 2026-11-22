# Project Execution Roadmap & Automated Progress Checklist

> **Product Vision:** AI-based Crop Disease & Pest Early Warning System.
> **Not a generic CV toy project:** Integrates multimodal sensor time-series + field cameras + from-scratch PyTorch Attention/Transformer risk model + domain-adapted farm calibration + RAG/Agentic Grower Assistant with grounded scouting guides + closed-loop scouting feedback.

---

## Progress Overview

| Phase | Description | Status |
|:---|:---|:---:|
| **Phase 1** | Target Selection & Mock/Real Field Data Architecture | ✅ Completed |
| **Phase 2** | Computer Vision Pipeline (Symptoms & Pest Counting) | ✅ Completed |
| **Phase 3** | Time-Series Baselines & From-Scratch Attention Risk Model | ✅ Completed |
| **Phase 4** | Multimodal Fusion & Farm-Specific Personalization / Calibration | ✅ Completed |
| **Phase 5** | Grounded Grower Assistant (RAG + Scouting Guide Search + Tool Calls) | ✅ Completed |
| **Phase 6** | End-to-End Orchestrator, Evaluation Suite & Dashboard | ✅ Completed |
| **Phase 7** | Local LLM Integration (Ollama / Qwen 2.5 / Llama 3.2) | ⏳ Deferred (Ubuntu) |

---

## Detailed Checklist by Phase

### [x] Phase 1: Data Contracts, Storage & Pipeline Architecture
- [x] **1.1 Schema Definition:** Define structured models (Pydantic / Dataclasses) for:
  - Sensor readings (`zone_id`, `timestamp`, `soil_moisture`, `leaf_wetness`, `temperature`, `humidity`, `device_status`).
  - Camera captures (`image_id`, `zone_id`, `timestamp`, `camera_id`, `image_path`, `quality_score`).
  - Scout logs (`inspection_id`, `zone_id`, `timestamp`, `finding_type` [confirmed / other / clean / unverified], `notes`).
  - Zone risk alert payload (`zone_id`, `timestamp`, `risk_score`, `visible_symptoms`, `lead_time_est`, `evidence_summary`).
- [x] **1.2 Target Selection & Dataset Scaffold:**
  - Selected Pilot: **Tomato** (*Solanum lycopersicum*), Disease: **Early Blight** (*Alternaria solani*), Pest: **Whitefly** (*Bemisia tabaci*).
  - Multi-zone farm physical simulator generating realistic continuous sensor series (soil drainage, dew multipliers, rain spells) paired with synthetic canopy photos and scout visits.
- [x] **1.3 Storage & Retrieval Layer:** Lightweight database schema (`FarmDatabase` in SQLite) storing indexed sensor time-series, camera captures, and scout inspections.

---

### [x] Phase 2: Computer Vision Pipeline (Leaf Symptoms & Pest Detection)
- [x] **2.1 Symptom Classifier:**
  - Transfer learning architecture (`LeafSymptomClassifier` via MobileNetV3 backbone in PyTorch) extracting penultimate 576-dim visual embeddings.
  - Uncertainty thresholding: Flags intermediate probabilities ($0.35 \le p \le 0.65$) for human scout review.
- [x] **2.2 Pest Detection & Counting:**
  - Morphological and color-saliency detector (`WhiteflyPestDetector`) locating adult whitefly clusters and outputting 2D bounding boxes and total counts.
- [x] **2.3 Quality Gate & Re-take Trigger:**
  - `ImageQualityChecker` assessing exposure/brightness and Laplacian sharpness variance to reject unusable captures (blurred, overexposed, too dark).
- [x] **2.4 Grad-CAM Visual Explainability (NEW):**
  - Gradient-Weighted Class Activation Mapping (`GradCAMExplainer` in `src/gradcam.py`) hooked into the penultimate convolutional feature map.
  - Generates transparent JET colormap saliency overlays highlighting exact lesion boundaries and concentric necrotic rings.
  - Integrated into live `VisionPipeline` and rendered directly on the field dashboard.

---

### [x] Phase 3: Time-Series Baselines & From-Scratch Attention Risk Model
- [x] **3.1 Classical Risk Baseline:**
  - Implemented `TomCastRuleBaseline` calculating Disease Severity Values (DSV) from hours of leaf wetness and mean temperatures.
  - Implemented `ClassicalMLBaseline` with rolling 10-feature summaries and Logistic Regression.
- [x] **3.2 Karpathy-Inspired Attention Model (PyTorch from scratch):**
  - Built `SequenceAttentionRiskModel` with custom `MultiHeadAttention`, causal lower-triangular attention mask, positional embeddings, and residual pre-LayerNorm blocks attending over chronological sensor steps.
- [x] **3.3 Ablation & Benchmarking:**
  - Comparative execution across rules, classical ML, and sequence attention Transformer.

---

### [x] Phase 4: Multimodal Fusion & Farm-Specific Personalization
- [x] **4.1 Multimodal Fusion:**
  - Built `MultimodalFusionNetwork` cross-projecting 576-dim vision embeddings + pest counts with 64-dim sequence attention representations + DSV rule values.
  - Evaluated Vision-only vs. Sensors-only vs. Multimodal Fusion.
- [x] **4.2 Farm Baseline & Calibration Layer:**
  - `DiurnalBaselineLearner`: Learns 24-hour baseline distributions for temperature, moisture, and dew per zone to compute microclimatic anomaly deviations.
  - `FarmCalibrator`: Implements Platt-style probability calibration adjusting shared baseline predictions using verified scout outcomes.
- [x] **4.3 Auditable Alert Engine:**
  - Output structured `ZoneRiskAlert` with distinct visible findings vs. pre-symptomatic forecasted risk and lead time estimates.

---

### [x] Phase 5: Grounded Grower Assistant (RAG + Agentic Tools)
- [x] **5.1 Knowledge Base & Chunking:**
  - Curated extension guides covering Early Blight etiology, scouting protocols, whitefly thresholds, and irrigation moisture management.
  - Implemented **Hierarchical / Small-to-Big Parent Document chunking**: small child chunks for sharp embedding matching, full parent documents for complete LLM context.
- [x] **5.2 Advanced Grounded Retrieval:**
  - Implemented **Hybrid Lexical (BM25) + Dense Semantic Search**.
  - Implemented **Reciprocal Rank Fusion (RRF, $k=60$)** combining lexical & dense ranks.
  - Implemented **Hard Agronomic Metadata Filtering**: strict constraints on `crop`, `disease`, and `action_type`.
  - Implemented **HyDE (Hypothetical Document Embeddings)**: translates colloquial grower descriptions into technical agronomic search terms.
  - Implemented **Cross-Encoder Pairwise Re-Ranking** for top candidate ordering.
- [x] **5.3 Structured Assistant with Tool Calling & CRAG:**
  - Implemented **Multi-Hop Corrective RAG (CRAG)**: evaluates retrieval confidence, cross-checks physical sensor history against extension thresholds, and guards against hallucinations.
  - `GrowerAssistant`: Synthesizes zone telemetry evidence, camera findings, verified facts, and citations to answer *"Why did Zone X get an alert and what should I inspect?"*.

---

### [x] Phase 6: End-to-End Orchestrator, Evaluation Suite & Dashboard
- [x] **6.1 Orchestrator:**
  - `FarmPipelineOrchestrator` (`src/orchestrator.py`) executing full multi-day simulations, database persistence, and daily ranking.
- [x] **6.2 Evaluation Suite:**
  - Validated **Warning Lead Time** (achieving 4 to 7 days advance warning before visible lesions appear).
  - Measured **False Alert Rate** per zone per week.
  - Automated benchmark ablation logging.
- [x] **6.3 Interactive Web Dashboard & Real-Time Feedback:**
  - Built `src/dashboard.py` (FastAPI + HTML5 + Chart.js).
  - Live inspection priority sidebar, 72h environmental telemetry charts, canopy camera inspector, grounded AI explanation card with citations, and scout feedback form with live model re-calibration.
  - Running live on **`http://127.0.0.1:8000`**.

---

### [ ] Phase 7 (Deferred / Next Up on Ubuntu): Local LLM Integration
- [ ] **7.1 Local Runtime Setup on Ubuntu:**
  - Install Ollama (`curl -fsSL https://ollama.com/install.sh | sh`).
  - Pull recommended model: `qwen2.5:7b` (high precision multilingual) or `llama3.2:3b` (ultra-low latency).
- [ ] **7.2 Backend Connector:**
  - Connect `src/grower_assistant.py` to local Ollama OpenAI-compatible endpoint (`http://localhost:11434/v1`).
  - Pass retrieved Small-to-Big agronomic parent documents into system context prompt for grounded natural language synthesis.
- [ ] **7.3 Dashboard Conversational UI:**
  - Add interactive streaming chatbox in the FastAPI dashboard for arbitrary grower Q&A.

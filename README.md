# AI-Based Crop Disease & Pest Early Warning

**Status:** Proposed product and AI implementation roadmap.

## Short project description

> We want to build a crop monitoring system that tells growers which part of their farm to inspect first and why. A remotely controlled camera captures crop images, and field sensors record conditions over time. Computer vision flags visible disease symptoms and detects or counts target pests. A risk model starts with a shared baseline and adapts to each farm's soil, irrigation, local sensor history, and verified scouting outcomes. It uses that context to prioritize inspections, potentially before symptoms are visible. Growers can see the evidence behind each alert and record what they find in the field.

## Product vision

The product should fit into a grower's existing scouting routine. The dashboard ranks zones, shows the latest image and sensor readings, and explains why a zone was flagged. A scout can request a fresh image, visit the zone, and record the outcome. The long-term goal is a product growers will pay for because it improves how they spend scouting time and helps them catch costly problems sooner.

Start the field pilot with one crop, one disease, and one visible pest, selected with a grower who can provide repeated field access. Choose sensors after selecting the target disease. A calibrated soil-moisture probe estimates conditions in the root zone. If the disease risk model requires leaf wetness and air temperature, capture those measurements separately.

## How the system works

| Component | Planned behavior |
|---|---|
| Field sensors | Log measurements with units, timestamps, zone IDs, and device status. Track missing and stale readings. |
| Camera | Support scheduled and on-demand capture. Associate each image with its zone, capture time, and camera ID. Request a retake if the crop is too far away or the image is unusable. |
| Vision model | Classify visible symptoms for the target disease. Use object detection on consistent trap or crop images when individual pests need to be located or counted. Send uncertain cases for review. |
| Early-warning model | Use data available at alert time to rank zones by inspection priority. Display visible findings and estimated future risk as distinct fields. |
| Scout feedback | Record whether the target was confirmed, a different issue was found, nothing was observed, or the scout could not verify the alert. Include routine inspections of unalerted zones. |
| Grower assistant | Explain alerts using actual farm records and cited passages from approved scouting guides. |

## How the model learns each farm

Soil type, drainage, irrigation, temperature, and moisture can vary across farms and even between zones on the same farm. A zone's local history provides context for its readings. The disease-specific risk model and scout observations provide evidence about whether those conditions actually precede a problem.

| Stage | What the system learns or uses |
|---|---|
| Farm setup | Record the crop, growing season, zone boundaries, soil type if known, irrigation schedule, and sensor placement. Calibrate probes for the intended measurements. Start with a crop-specific rule or a shared model trained on comparable farms. |
| Local baseline | Learn each zone's normal temperature and moisture ranges by time of day and around irrigation events. Use recent trends and deviations as features alongside the absolute readings. During onboarding, learn baselines from sensor data while collecting verified outcomes. |
| Farm-specific training | Once the farm has enough dated inspections, including both confirmed cases and checks where scouts found nothing, use that farm's records to fit a small local model or calibrate the shared model's scores. Train one adaptation per farm using data across its zones first. Add zone-specific models only if enough local outcomes support them. |
| Season and equipment changes | Track changes in crop, irrigation, or sensor placement. Compare recent measurements with historical ranges and check whether predictions still hold before promoting an updated local model. |
| Deployment and fallback | Compare the candidate with the shared baseline on later inspections from the same farm. Keep the shared model or risk rule when local data is sparse or a candidate performs worse. Record the farm, model version, and evidence used for each alert so updates can be audited and rolled back. |

**Example:** Two zones can report similar soil moisture and have different drainage patterns and wetness histories. The system uses each zone's history to interpret the reading, then evaluates risk using the inputs relevant to the target disease. Repeated verified inspections teach the model whether those patterns are associated with future findings on that farm.

**Validation:** Replay each alert using only the data available at its timestamp. Compare the shared and personalized versions on the same later inspections, at a similar false-alert rate. Report verified cases caught, missed cases, and warning lead time by farm. Keep each farm's records and model settings scoped to authorized users. Use pilot data for cross-farm training only when the grower has agreed to that use.

## AI concepts and where we plan to use them

| AI concept | Where it fits | Why it belongs there |
|---|---|---|
| Foundation models, transfer learning, and fine-tuning | **Vision.** Start with a pretrained image model and adapt it using labeled photos from the target crop and camera setup. | Reuse learned visual features while adapting to field lighting, backgrounds, and growth stages. |
| Computer vision, classification, and object detection | **Image analysis.** Classify leaf symptoms and locate or count individual pests where the images support it. | Give growers an observable finding with a photo they can review. |
| Training vs. inference | **Model lifecycle.** Train on labeled historical data and run inference on new images or sensor readings. | Track which model version produced each result and measure performance on unseen examples. |
| Time-series features and forecasting | **Early warning.** Summarize timestamped readings and predict a defined outcome, such as a first scout-confirmed case within a chosen time window. | Capture trends and duration that single readings miss. |
| Multimodal learning and data fusion | **Zone ranking.** Combine vision scores, pest counts, and environmental features from the same zone and time window. | Test whether the combination produces earlier or more useful alerts than any one input. |
| Farm-specific training, domain adaptation, and calibration | **Personalization.** Learn local sensor baselines, then adapt the model using verified farm outcomes as they accumulate. | Account for differences across soils, irrigation practices, growing conditions, and seasons. |
| Transformers and attention | **Advanced forecasting experiment.** Build a small time-series Transformer in PyTorch that attends to earlier sensor measurements. | Test whether learning relationships across time improves on a published risk rule and a straightforward ML baseline. |
| Embeddings and vector space | **Retrieval.** Embed guide passages for semantic search and optionally embed field images to retrieve similar verified examples. | Help the assistant find relevant guidance and give scouts comparable cases to review. |
| LLMs, prompt engineering, and context engineering | **Grower assistant.** Supply the model with the current alert, matching zone records, and retrieved guide excerpts. | Explain the evidence and suggest what to inspect in a way a grower can act on. |
| Tokenization and context windows | **LLM input.** Keep retrieved passages and farm history within a sensible input budget. | Prioritize the latest relevant evidence and control response cost and latency. |
| Structured outputs | **Alert generation and assistant responses.** Define fields for zone, timestamp, target, evidence, inspection prompt, and verification state. | Make outputs predictable for dashboards, notifications, and evaluations. |
| RAG, chunking, vector databases, and indexing | **Guide search.** Split approved documents into passages with source information. Start with a small searchable collection and add a vector database or indexes such as HNSW or IVF if scale justifies them. | Ground answers in approved sources and make the relevant passages easy to retrieve and cite. |
| Hybrid search and re-ranking | **Retrieval upgrades.** Combine exact keyword matches with semantic search and re-score top results when needed. | Improve retrieval for exact crop or pest names and for questions phrased differently from the guide. |
| Tool calling, workflows, agent memory, and MCP | **Assistant integration.** Let the assistant read zone history or request a fresh photo through authorized APIs. Store farm history in the database. Consider MCP if multiple clients need the same tools. | Connect answers to current data and approved actions. Use an ordinary workflow for routine alerting. |
| Agents, multi-agent systems, and agentic evals | **Optional workflows.** Consider a tool-using assistant when a task genuinely needs several steps. Evaluate whether it selected the right tool and finished the task. | Add orchestration when it improves an identifiable scouting workflow. |
| Evaluations, guardrails, security, observability, and MLOps / LLMOps | **Field operation.** Track false alerts, missed cases, warning lead time, sensor freshness, model versions, and tool calls. Validate access to zone records and camera controls. | Show how the system performs in practice and make failures traceable. |
| Quantization, compression, routing, caching, and cost optimization | **Deployment.** Evaluate smaller models for farm hardware, route uncertain images to a stronger model where practical, and cache repeat work. | Control inference cost and latency while checking the effect on field accuracy. |
| Scaling laws, diffusion, and post-training with RLHF or reinforcement learning | **Future research topics.** Revisit them if a concrete product problem and an evaluation support the investment. | Focus initial experiments on collecting reliable observations and measuring scouting outcomes. |

## Karpathy-inspired model built from scratch

Karpathy's [Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY) explains attention using next-character prediction. Our proposed experiment uses the same attention concept with numerical field observations. Each input step represents one interval in a zone's sensor history. The model reads observations available at the moment of the alert and estimates the risk of a scout confirming the target issue during the chosen forecast window.

Start with a crop-specific rule and a logistic regression model. Compare those baselines with the Transformer on later dates and, when enough data is available, on a held-out farm. For multimodal fusion, compare **camera only**, **sensor history only**, and **camera plus sensor history** on the same observations. The main question is whether the combined system catches more verified cases or gives more lead time at the same false-alert rate.

## First RAG feature

**Grower question:** “Why did Zone 3 get an alert, and what should I inspect?”

1. Read the actual alert and the relevant sensor history by zone ID from the farm database.
2. Retrieve a relevant passage from one approved scouting guide.
3. Generate a short answer that links to the guide and identifies the actual evidence behind the alert.
4. Test it on a small set of questions, including questions the guide cannot answer. Add retrieval complexity when the tests show where it helps.

## Pilot and commercial validation

| Milestone | Evidence to collect |
|---|---|
| Instrument the pilot | Timestamped images, sensor readings, device uptime, and scouting records from alerted and unalerted zones. |
| Validate farm personalization | Compare the personalized model with the shared baseline on later inspections from the same farm. Track results by farm and season. |
| Validate early warning | Confirmed cases caught, missed cases, false alerts per zone per week, and median warning lead time. Show the number of observed cases behind the results. |
| Verify that it helps growers | Compare against routine scouting and record whether alerts changed inspection priorities, shortened scouting time, or surfaced issues earlier. |
| Test willingness to pay | Track installation, connectivity, inference, and support costs. Use paid pilots or renewals to test whether growers value the product at the proposed price. |

The AI engineer owns the vision model, forecasting baselines, multimodal experiment, and evaluation. A feature should graduate from prototype to field use when its performance supports the intended scouting decision.

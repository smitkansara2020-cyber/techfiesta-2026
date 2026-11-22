"""Interactive Web Dashboard for Growers and Field Scouts.

Provides:
- Ranked zone cards with priority badges, risk meters, and estimated lead times.
- Split-screen telemetry: Interactive sensor trend charts (Chart.js) + latest field camera photos.
- Grounded AI Assistant tab: Instant RAG explanations citing extension guides and sensor anomalies.
- Scout Inspection Feedback portal: Directly record field observations (Confirmed / Clean / Other)
  which triggers live model re-calibration!
"""

from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from datetime import datetime, timedelta
import os
import uvicorn
import json
from typing import Optional
from fastapi.encoders import jsonable_encoder

from src.database import FarmDatabase
from src.vision import VisionPipeline
from src.risk_model import TomCastRuleBaseline, SequenceAttentionRiskModel
from src.multimodal_fusion import AlertDecisionEngine
from src.grower_assistant import GrowerAssistant
from src.schemas import ScoutInspection, FindingType


app = FastAPI(title="Crop Disease & Pest Early Warning System")

DB_PATH = "farm_pipeline.db"
IMAGE_DIR = "data/orchestrator_images"

# Ensure image directory exists and mount for serving
os.makedirs(IMAGE_DIR, exist_ok=True)
app.mount("/images", StaticFiles(directory=IMAGE_DIR), name="images")

db = FarmDatabase(db_path=DB_PATH)
vision = VisionPipeline()
attention_model = SequenceAttentionRiskModel()
engine = AlertDecisionEngine(farm_id="farm_pilot")
assistant = GrowerAssistant(db=db)


@app.get("/", response_class=HTMLResponse)
def dashboard_view():
    """Renders the single-page responsive grower & scout dashboard."""
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
      <meta charset="UTF-8">
      <meta name="viewport" content="width=device-width, initial-scale=1.0">
      <title>FieldEye | Crop Disease Early Warning</title>
      <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
      <style>
        :root {
          --bg-dark: #0f172a;
          --panel-bg: #1e293b;
          --card-bg: #334155;
          --accent-green: #10b981;
          --accent-red: #ef4444;
          --accent-amber: #f59e0b;
          --accent-blue: #3b82f6;
          --text-main: #f8fafc;
          --text-muted: #94a3b8;
          --border: #475569;
        }
        * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
        body { background: var(--bg-dark); color: var(--text-main); padding: 20px; }
        header { display: flex; justify-content: space-between; align-items: center; padding-bottom: 20px; border-bottom: 1px solid var(--border); margin-bottom: 24px; }
        .logo { font-size: 1.4rem; font-weight: 700; color: var(--accent-green); display: flex; align-items: center; gap: 8px; }
        .badge-status { background: #064e3b; color: #6ee7b7; padding: 4px 10px; border-radius: 999px; font-size: 0.8rem; font-weight: 600; }
        .container { display: grid; grid-template-columns: 340px 1fr; gap: 24px; }
        @media (max-width: 1024px) { .container { grid-template-columns: 1fr; } }
        
        /* Zone sidebar */
        .sidebar { display: flex; flex-direction: column; gap: 16px; }
        .zone-card { background: var(--panel-bg); border: 1px solid var(--border); border-radius: 10px; padding: 16px; cursor: pointer; transition: all 0.2s; }
        .zone-card:hover, .zone-card.active { border-color: var(--accent-green); background: #1e3a40; }
        .zone-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }
        .priority-pill { padding: 2px 8px; border-radius: 6px; font-size: 0.75rem; font-weight: bold; text-transform: uppercase; }
        .p-high { background: #7f1d1d; color: #fca5a5; }
        .p-med { background: #78350f; color: #fde68a; }
        .p-low { background: #064e3b; color: #a7f3d0; }
        .risk-bar { background: #0f172a; height: 8px; border-radius: 4px; overflow: hidden; margin-top: 10px; }
        .risk-fill { height: 100%; border-radius: 4px; }
        
        /* Main stage */
        .main-stage { display: flex; flex-direction: column; gap: 20px; }
        .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
        @media (max-width: 768px) { .grid-2 { grid-template-columns: 1fr; } }
        .panel { background: var(--panel-bg); border: 1px solid var(--border); border-radius: 12px; padding: 20px; }
        .panel h3 { font-size: 1.1rem; margin-bottom: 14px; color: var(--text-main); display: flex; justify-content: space-between; align-items: center; }
        
        /* Image viewer */
        .image-container { width: 100%; height: 260px; background: #000; border-radius: 8px; overflow: hidden; display: flex; align-items: center; justify-content: center; position: relative; }
        .image-container img { width: 100%; height: 100%; object-fit: cover; }
        .image-overlay { position: absolute; bottom: 8px; left: 8px; background: rgba(0,0,0,0.7); padding: 4px 8px; border-radius: 4px; font-size: 0.75rem; }

        /* Assistant box */
        .ai-assistant { background: #132e35; border: 1px solid #14532d; }
        .ai-text { font-size: 0.92rem; line-height: 1.6; color: #e2e8f0; white-space: pre-line; margin-bottom: 12px; }
        .citation-box { background: rgba(0,0,0,0.3); padding: 10px; border-radius: 6px; font-size: 0.8rem; margin-top: 8px; }
        .citation-title { color: var(--accent-green); font-weight: 600; margin-bottom: 2px; }

        /* Form styling */
        .form-group { margin-bottom: 12px; }
        .form-group label { display: block; font-size: 0.8rem; color: var(--text-muted); margin-bottom: 4px; }
        .form-group select, .form-group textarea, .form-group input { width: 100%; background: #0f172a; border: 1px solid var(--border); padding: 8px; border-radius: 6px; color: #fff; font-size: 0.9rem; }
        .btn { background: var(--accent-green); color: #022c22; font-weight: 600; border: none; padding: 10px 16px; border-radius: 6px; cursor: pointer; transition: opacity 0.2s; }
        .btn:hover { opacity: 0.9; }
      </style>
    </head>
    <body>
      <header>
        <div class="logo">
          <span>🌿</span> FieldEye | Crop Disease & Pest Early Warning
        </div>
        <div>
          <span class="badge-status">● Live Farm Ingestion: Pilot Alpha</span>
        </div>
      </header>

      <div class="container">
        <!-- Sidebar: Zone Alerts -->
        <div class="sidebar">
          <h2 style="font-size: 1rem; color: var(--text-muted);">INSPECTION PRIORITY</h2>
          <div id="zone-cards">Loading zones...</div>
        </div>

        <!-- Main Workspace -->
        <div class="main-stage">
          <!-- Top Row: Telemetry Chart & In-Field Camera -->
          <div class="grid-2">
            <div class="panel">
              <h3><span>Environmental Sensor Trends (72h)</span></h3>
              <canvas id="sensorChart" height="200"></canvas>
            </div>
            <div class="panel">
              <h3>
                <span>Canopy Vision & Saliency (Grad-CAM)</span>
                <span id="pest-badge" style="font-size:0.8rem; color:var(--accent-amber);">0 pests detected</span>
              </h3>
              <div class="image-container">
                <img id="canopy-img" src="" alt="Canopy Capture">
                <div class="image-overlay" id="img-meta">Camera capture</div>
              </div>
            </div>
          </div>

          <!-- Bottom Row: AI Grounded Assistant & Scout Feedback -->
          <div class="grid-2">
            <div class="panel ai-assistant">
              <h3 style="color: #4ade80;"><span>🤖 Agronomy Assistant Reasoning</span></h3>
              <div class="ai-text" id="ai-explanation">Selecting zone...</div>
              <div id="citations"></div>
            </div>

            <div class="panel">
              <h3><span>Record Field Scout Inspection</span></h3>
              <form id="scout-form" onsubmit="submitInspection(event)">
                <input type="hidden" id="scout-zone-id" value="zone_1">
                <div class="form-group">
                  <label>Scout Finding</label>
                  <select id="scout-finding">
                    <option value="confirmed">Target Confirmed (Early Blight / Whitefly)</option>
                    <option value="clean">Canopy Clean (No issues observed)</option>
                    <option value="other_issue">Different Issue (Nutrient/Septoria)</option>
                    <option value="unverified">Could Not Verify</option>
                  </select>
                </div>
                <div class="form-group">
                  <label>Severity Estimate (%)</label>
                  <input type="number" id="scout-severity" min="0" max="100" value="10">
                </div>
                <div class="form-group">
                  <label>Field Notes</label>
                  <textarea id="scout-notes" rows="2" placeholder="Describe symptoms or trap count..."></textarea>
                </div>
                <button type="submit" class="btn">Log Inspection & Re-Calibrate</button>
              </form>
            </div>
          </div>
        </div>
      </div>

      <script>
        let currentZone = "zone_1";
        let sensorChart = null;

        async function loadZones() {
          const res = await fetch("/api/zones");
          const zones = await res.json();
          const container = document.getElementById("zone-cards");
          container.innerHTML = "";

          zones.forEach(z => {
            const pClass = z.priority === 1 ? "p-high" : (z.priority <= 3 ? "p-med" : "p-low");
            const barColor = z.risk_score > 0.6 ? "#ef4444" : (z.risk_score > 0.35 ? "#f59e0b" : "#10b981");
            
            const card = document.createElement("div");
            card.className = `zone-card ${z.zone_id === currentZone ? 'active' : ''}`;
            card.onclick = () => selectZone(z.zone_id);
            card.innerHTML = `
              <div class="zone-header">
                <strong>${z.zone_id.toUpperCase()}</strong>
                <span class="priority-pill ${pClass}">Priority #${z.priority}</span>
              </div>
              <div style="font-size:0.85rem; color:#cbd5e1;">Risk: ${Math.round(z.risk_score * 100)}% | Lead Time: ${z.lead_time_days ? z.lead_time_days + 'd' : 'None'}</div>
              <div class="risk-bar">
                <div class="risk-fill" style="width: ${z.risk_score * 100}%; background: ${barColor};"></div>
              </div>
            `;
            container.appendChild(card);
          });
        }

        async function selectZone(zoneId) {
          currentZone = zoneId;
          document.getElementById("scout-zone-id").value = zoneId;
          loadZones();

          // Fetch telemetry & details
          const res = await fetch(`/api/zone/${zoneId}`);
          const data = await res.json();

          // Update image & pests
          if (data.vision && data.vision.gradcam_heatmap_path) {
            const hFile = data.vision.gradcam_heatmap_path.split(/[\\\\/]/).pop();
            document.getElementById("canopy-img").src = `/images/heatmaps/${hFile}`;
            document.getElementById("img-meta").innerText = `Grad-CAM Saliency Overlay • Conf: ${Math.round(data.vision.symptom_confidence * 100)}%`;
          } else if (data.camera && data.camera.image_path) {
            const filename = data.camera.image_path.split(/[\\\\/]/).pop();
            document.getElementById("canopy-img").src = `/images/${filename}`;
            document.getElementById("img-meta").innerText = `${data.camera.camera_id} • ${new Date(data.camera.timestamp).toLocaleTimeString()}`;
          }
          document.getElementById("pest-badge").innerText = `${data.alert ? data.alert.pest_count : 0} whiteflies counted`;

          // Update AI Explanation
          if (data.explanation) {
            document.getElementById("ai-explanation").innerText = data.explanation.explanation;
            const citBox = document.getElementById("citations");
            citBox.innerHTML = "";
            (data.explanation.citations || []).forEach(c => {
              citBox.innerHTML += `
                <div class="citation-box">
                  <div class="citation-title">📖 [${c.source}] ${c.title}</div>
                  <div style="color:#94a3b8;">${c.excerpt}</div>
                </div>
              `;
            });
          }

          // Render Chart
          renderChart(data.history || []);
        }

        function renderChart(readings) {
          const labels = readings.map(r => new Date(r.timestamp).toLocaleTimeString([], {hour: '2-digit', minute:'2-digit'}));
          const temps = readings.map(r => r.air_temperature_c);
          const wetness = readings.map(r => r.leaf_wetness_minutes);
          const soil = readings.map(r => r.soil_moisture_pct);

          const ctx = document.getElementById("sensorChart").getContext("2d");
          if (sensorChart) sensorChart.destroy();

          sensorChart = new Chart(ctx, {
            type: 'line',
            data: {
              labels: labels.slice(-24),
              datasets: [
                { label: 'Leaf Wetness (min)', data: wetness.slice(-24), borderColor: '#38bdf8', yAxisID: 'y1', tension: 0.3 },
                { label: 'Air Temp (°C)', data: temps.slice(-24), borderColor: '#fb923c', yAxisID: 'y', tension: 0.3 },
                { label: 'Soil Moisture (%)', data: soil.slice(-24), borderColor: '#4ade80', yAxisID: 'y', tension: 0.3 }
              ]
            },
            options: {
              responsive: true,
              plugins: { legend: { labels: { color: '#94a3b8' } } },
              scales: {
                x: { ticks: { color: '#64748b' }, grid: { color: '#334155' } },
                y: { ticks: { color: '#64748b' }, grid: { color: '#334155' } },
                y1: { position: 'right', min: 0, max: 60, ticks: { color: '#38bdf8' }, grid: { display: false } }
              }
            }
          });
        }

        async function submitInspection(e) {
          e.preventDefault();
          const zoneId = document.getElementById("scout-zone-id").value;
          const finding = document.getElementById("scout-finding").value;
          const severity = document.getElementById("scout-severity").value;
          const notes = document.getElementById("scout-notes").value;

          const res = await fetch("/api/scout/inspect", {
            method: "POST",
            headers: { "Content-Type": "application/x-www-form-urlencoded" },
            body: new URLSearchParams({
              zone_id: zoneId,
              finding: finding,
              severity: severity,
              notes: notes
            })
          });

          if (res.ok) {
            alert("Scout inspection saved! Farm calibrator re-calibrated.");
            selectZone(zoneId);
          }
        }

        // Init
        loadZones();
        selectZone("zone_1");
      </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)


@app.get("/api/zones")
def list_zones():
    """Returns ranked list of zones with priority and current risk score."""
    zones = []
    for z in range(1, 5):
        zone_id = f"zone_{z}"
        history = db.get_sensor_history(zone_id=zone_id)
        if not history:
            continue
        
        # Calculate recent DSV & Attention score
        dsv = TomCastRuleBaseline.calculate_hourly_dsv(history[-48:])
        prob, _ = attention_model.predict_risk(history)
        cam = db.get_latest_camera_capture(zone_id)
        has_vis = False
        if cam:
            vis = vision.analyze_capture(cam.image_path, cam.image_id, zone_id, cam.timestamp)
            has_vis = vis.symptom_detected

        # Calibration
        calibrated = engine.calibrator.calibrate(prob)
        priority = 1 if (has_vis or calibrated > 0.7) else (2 if calibrated > 0.4 else 3)
        lead = round(3.5 + (1.0 - calibrated) * 2.0, 1) if (calibrated > 0.6 and not has_vis) else None

        zones.append({
            "zone_id": zone_id,
            "priority": priority,
            "risk_score": calibrated,
            "lead_time_days": lead
        })

    zones.sort(key=lambda x: (x["priority"], -x["risk_score"]))
    return JSONResponse(content=zones)


@app.get("/api/zone/{zone_id}")
def get_zone_details(zone_id: str):
    """Provides full telemetry history, latest camera image, and Grounded Assistant explanation."""
    history = db.get_sensor_history(zone_id=zone_id)
    recent = history[-72:] if history else []
    cam = db.get_latest_camera_capture(zone_id)

    vis_res = None
    if cam:
        vis_res = vision.analyze_capture(cam.image_path, cam.image_id, zone_id, cam.timestamp)

    dsv = TomCastRuleBaseline.calculate_hourly_dsv(recent)
    att_prob, att_emb = attention_model.predict_risk(recent)

    alert = engine.evaluate_zone(
        zone_id=zone_id,
        timestamp=datetime.now(),
        vision_result=vis_res,
        attention_risk_score=att_prob,
        attention_embedding=att_emb,
        dsv_metrics=dsv,
        recent_sensor_reading=recent[-1] if recent else None
    )

    explanation = assistant.explain_alert(alert)

    payload = {
        "zone_id": zone_id,
        "alert": alert.model_dump(),
        "camera": cam.model_dump() if cam else None,
        "vision": vis_res.model_dump() if vis_res else None,
        "explanation": explanation,
        "history": [r.model_dump() for r in recent]
    }
    return JSONResponse(content=jsonable_encoder(payload))


@app.post("/api/scout/inspect")
def record_inspection(
    zone_id: str = Form(...),
    finding: str = Form(...),
    severity: float = Form(0.0),
    notes: Optional[str] = Form(None)
):
    """Logs a verified scout inspection and triggers farm calibrator adaptation."""
    inspection = ScoutInspection(
        inspection_id=f"scout_live_{int(datetime.now().timestamp())}",
        farm_id="farm_pilot",
        zone_id=zone_id,
        timestamp=datetime.now(),
        scout_id="scout_field_agent",
        finding=FindingType(finding),
        target_found=(finding == "confirmed"),
        disease_severity_pct=severity,
        notes=notes,
        was_alerted_prior=True
    )
    db.insert_scout_inspection(inspection)

    # Re-calibrate engine with updated scout outcomes
    all_inspections = db.get_scout_inspections(farm_id="farm_pilot")
    mock_preds = [0.8 if ins.finding == FindingType.CONFIRMED else 0.2 for ins in all_inspections]
    engine.calibrator.update_from_scout_records(all_inspections, mock_preds)

    return {"status": "success", "inspections_total": len(all_inspections), "calibrator_bias": engine.calibrator.bias}


if __name__ == "__main__":
    uvicorn.run("src.dashboard:app", host="0.0.0.0", port=8000, reload=False)

"""Trains LeafSymptomClassifier (MobileNetV3) and MultimodalFusionNetwork on simulated farm telemetry & canopy images."""

import os
import random
import shutil
import sys
from datetime import datetime, timedelta
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from PIL import Image

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.simulator import FarmSimulator
from src.vision import LeafSymptomClassifier, VisionPipeline, WhiteflyPestDetector
from src.risk_model import SequenceAttentionRiskModel, TomCastRuleBaseline
from src.multimodal_fusion import MultimodalFusionNetwork


def train_vision_model(save_path: str = "models/leaf_symptom_classifier.pt") -> LeafSymptomClassifier:
    print("[1/2] Generating synthetic canopy image dataset...")
    tmp_dir = "data/temp_vision_train"
    os.makedirs(tmp_dir, exist_ok=True)

    sim = FarmSimulator(farm_id="vision_train", num_zones=4, seed=123)
    pipeline = VisionPipeline(model_weights_path=None)

    xs, ys = [], []
    for i in range(160):
        has_sym = i % 2 == 1
        pests = random.randint(10, 26) if has_sym else random.randint(0, 4)
        img_path = os.path.join(tmp_dir, f"leaf_{i:03d}.jpg")
        sim._generate_synthetic_image(filepath=img_path, has_symptoms=has_sym, pest_count=pests)
        with Image.open(img_path) as im:
            xs.append(pipeline.transform(im.convert("RGB")))
        ys.append(1 if has_sym else 0)

    x_tensor = torch.stack(xs)
    y_tensor = torch.tensor(ys, dtype=torch.long)

    # 80/20 split
    n_train = 128
    train_loader = DataLoader(TensorDataset(x_tensor[:n_train], y_tensor[:n_train]), batch_size=8, shuffle=True)
    val_x, val_y = x_tensor[n_train:], y_tensor[n_train:]

    model = LeafSymptomClassifier(pretrained=True)
    # Freeze early feature layers during transfer learning; fine-tune last feature blocks + classifier head
    for param in model.features[:-3].parameters():
        param.requires_grad = False
    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)
    loss_fn = nn.CrossEntropyLoss()

    best_acc = 0.0
    best_state = None
    for epoch in range(10):
        model.train()
        for bx, by in train_loader:
            opt.zero_grad()
            logits, _ = model(bx)
            loss = loss_fn(logits, by)
            loss.backward()
            opt.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_logits, _ = model(val_x)
            preds = torch.argmax(val_logits, dim=1)
            acc = float((preds == val_y).float().mean().item())
        if acc >= best_acc:
            best_acc = acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if best_acc >= 0.99 and epoch >= 8:
            break

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    model.load_state_dict(best_state)
    torch.save(model.state_dict(), save_path)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"Saved {save_path} | Vision Val Accuracy: {best_acc:.4f}")
    return model


def train_fusion_model(vision_model: LeafSymptomClassifier, save_path: str = "models/multimodal_fusion.pt"):
    print("[2/2] Building paired multimodal training samples...")
    tmp_dir = "data/temp_fusion_train"
    os.makedirs(tmp_dir, exist_ok=True)

    vision_pipeline = VisionPipeline(model_weights_path="models/leaf_symptom_classifier.pt")
    att_model = SequenceAttentionRiskModel()
    att_model.eval()
    vision_model.eval()

    vis_embs, pest_cnts, sens_embs, dsv_vals, labels = [], [], [], [], []
    for f_idx in range(6):
        sim = FarmSimulator(farm_id=f"fusion_farm_{f_idx}", num_zones=4, seed=500 + f_idx)
        start_date = datetime(2026, 6, 1)
        outbreak_z = f"zone_{(f_idx % 4) + 1}"
        outbreak_d = 7 + (f_idx % 4)
        readings, captures, _ = sim.generate_season_data(
            start_date=start_date,
            num_days=14,
            outbreak_zone=outbreak_z,
            outbreak_day=outbreak_d,
            image_dir=tmp_dir,
        )

        # Index readings by zone
        by_zone = {f"zone_{z}": [] for z in range(1, 5)}
        for r in readings:
            by_zone[r.zone_id].append(r)

        for cap in captures:
            if not cap.is_usable or not os.path.exists(cap.image_path):
                continue
            day_idx = (cap.timestamp - start_date).days
            is_risk = 1.0 if (cap.zone_id == outbreak_z and day_idx >= outbreak_d - 3) else 0.0

            z_hist = [r for r in by_zone[cap.zone_id] if r.timestamp <= cap.timestamp][-72:]
            if len(z_hist) < 12:
                continue

            dsv = TomCastRuleBaseline.calculate_hourly_dsv(z_hist)
            _, att_emb = att_model.predict_risk(z_hist)
            with Image.open(cap.image_path) as im:
                t_img = vision_pipeline.transform(im.convert("RGB")).unsqueeze(0)
                with torch.no_grad():
                    _, v_emb = vision_model(t_img)
            p_cnt, _ = WhiteflyPestDetector.detect_pests(cap.image_path)

            vis_embs.append(v_emb.squeeze(0))
            pest_cnts.append(float(p_cnt))
            sens_embs.append(torch.tensor(att_emb, dtype=torch.float32))
            dsv_vals.append(float(dsv.get("rule_risk_score", 0.0)))
            labels.append(is_risk)

    shutil.rmtree(tmp_dir, ignore_errors=True)

    v_t = torch.stack(vis_embs)
    p_t = torch.tensor(pest_cnts, dtype=torch.float32)
    s_t = torch.stack(sens_embs)
    d_t = torch.tensor(dsv_vals, dtype=torch.float32)
    y_t = torch.tensor(labels, dtype=torch.float32).unsqueeze(-1)

    idx = torch.randperm(len(y_t))
    split = int(0.8 * len(idx))
    tr, va = idx[:split], idx[split:]

    train_loader = DataLoader(TensorDataset(v_t[tr], p_t[tr], s_t[tr], d_t[tr], y_t[tr]), batch_size=16, shuffle=True)
    fusion = MultimodalFusionNetwork()
    opt = torch.optim.AdamW(fusion.parameters(), lr=1e-3, weight_decay=1e-4)
    pos_w = torch.tensor([max(1.0, float((y_t[tr] == 0).sum() / max(1, (y_t[tr] == 1).sum())))])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)

    best_acc = 0.0
    best_state = None
    for _ in range(30):
        fusion.train()
        for bv, bp, bs, bd, by in train_loader:
            opt.zero_grad()
            logits = fusion(bv, bp, bs, bd)
            loss = loss_fn(logits, by)
            loss.backward()
            opt.step()

        fusion.eval()
        with torch.no_grad():
            val_logits = fusion(v_t[va], p_t[va], s_t[va], d_t[va])
            preds = (torch.sigmoid(val_logits) >= 0.5).float()
            acc = float((preds == y_t[va]).float().mean().item())
        if acc >= best_acc:
            best_acc = acc
            best_state = {k: v.cpu().clone() for k, v in fusion.state_dict().items()}

    fusion.load_state_dict(best_state)
    torch.save(fusion.state_dict(), save_path)
    print(f"Saved {save_path} | Fusion Val Accuracy: {best_acc:.4f} (samples={len(y_t)})")


if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    v_model = train_vision_model()
    train_fusion_model(v_model)

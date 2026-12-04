"""Generates OpenAI & Gemini Supervised Fine-Tuning (SFT) JSONL datasets from the agronomy KB."""

import json
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.advanced_rag import HIERARCHICAL_KNOWLEDGE_BASE


SYSTEM_PROMPT = (
    "You are FieldEye's agronomy assistant for tomato Early Blight and Whitefly monitoring. "
    "Answer concisely using ONLY facts in <live_telemetry> and <retrieved_context>, "
    "distinguish leaf wetness minutes from cumulative DSV units, and cite the source title."
)


def build_examples():
    examples = []
    scenarios = [
        ("zone_1", "temp_c=23.5, wet_hours_72h=18.0, cumulative_dsv=16", "Should we start spraying for early blight?", 0),
        ("zone_2", "temp_c=24.0, wet_hours_72h=12.0, cumulative_dsv=9", "How do I distinguish early blight lesions during scouting?", 1),
        ("zone_3", "temp_c=26.5, wet_hours_72h=6.0, cumulative_dsv=3", "What is the whitefly action threshold and sampling method?", 2),
        ("zone_4", "temp_c=21.0, soil_moisture_pct=48.0, cumulative_dsv=11", "How should I adjust irrigation to slow early blight?", 3),
    ]
    for zone_id, telemetry, question, kb_idx in scenarios:
        doc = HIERARCHICAL_KNOWLEDGE_BASE[kb_idx]
        child_txt = doc["children"][0]["text"]
        user_msg = (
            f"<live_telemetry>\nzone_id={zone_id}, {telemetry}\n</live_telemetry>\n"
            f"<retrieved_context source=\"{doc['source']}\">\n{doc['full_text']}\n</retrieved_context>\n"
            f"<user_query>\n{question}\n</user_query>"
        )
        assistant_msg = f"Based on {doc['source']} ({doc['title']}): {child_txt}"
        examples.append((user_msg, assistant_msg))
    return examples


def main():
    out_dir = "data/finetune"
    os.makedirs(out_dir, exist_ok=True)
    examples = build_examples()

    openai_path = os.path.join(out_dir, "openai_agronomy_sft.jsonl")
    gemini_path = os.path.join(out_dir, "gemini_agronomy_sft.jsonl")

    with open(openai_path, "w", encoding="utf-8") as fo, open(gemini_path, "w", encoding="utf-8") as fg:
        for user_msg, assistant_msg in examples:
            fo.write(json.dumps({
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": assistant_msg},
                ]
            }) + "\n")
            fg.write(json.dumps({
                "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                "contents": [
                    {"role": "user", "parts": [{"text": user_msg}]},
                    {"role": "model", "parts": [{"text": assistant_msg}]},
                ],
            }) + "\n")

    print(f"Wrote {len(examples)} SFT examples -> {openai_path} and {gemini_path}")


if __name__ == "__main__":
    main()

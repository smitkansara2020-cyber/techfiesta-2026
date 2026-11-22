"""Integration and benchmark tests for Tier 1 & Tier 2 Advanced RAG Pipeline."""

from src.advanced_rag import AdvancedAgronomyRAG
from src.database import FarmDatabase
from src.grower_assistant import GrowerAssistant
from src.schemas import ZoneRiskAlert
from datetime import datetime


def test_metadata_filtering():
    rag = AdvancedAgronomyRAG()
    # Filter for early_blight
    results = rag.search_hybrid_rrf(
        query="spraying protocol threshold",
        filter_crop="tomato",
        filter_disease="early_blight",
        top_k=2,
        use_hyde=False
    )
    assert len(results) > 0
    for r in results:
        assert r["crop"] == "tomato"
        assert r["disease"] in ("early_blight", "environmental_management")


def test_parent_document_retrieval():
    rag = AdvancedAgronomyRAG()
    # Query matching specific child chunk
    results = rag.search_hybrid_rrf(
        query="Chlorothalonil Copper Hydroxide dosage",
        filter_crop="tomato",
        top_k=1,
        use_hyde=False
    )
    assert len(results) == 1
    top = results[0]
    # Child chunk was matched
    assert "Chlorothalonil" in top["child_chunk_matched"]
    # Parent document is returned with full context (including Tom-Cast DSV and timing)
    assert "Tom-Cast" in top["full_parent_context"]
    assert len(top["full_parent_context"]) > len(top["child_chunk_matched"])


def test_hyde_query_expansion():
    rag = AdvancedAgronomyRAG()
    # Colloquial grower input
    colloquial_query = "leaves have dark concentric circles and tiny yellow margins"
    hypothesis = rag.generate_hypothetical_hypothesis(
        query=colloquial_query,
        context_metadata={"crop": "tomato", "disease": "early_blight"}
    )
    assert "Alternaria solani" in hypothesis
    assert "Early Blight" in hypothesis


def test_multi_hop_crag_evaluator():
    rag = AdvancedAgronomyRAG()
    results = rag.search_hybrid_rrf(
        query="Early blight Tom-Cast DSV threshold",
        filter_crop="tomato",
        filter_disease="early_blight",
        top_k=2,
        use_hyde=True
    )
    crag_res = rag.corrective_evaluator(
        query="Early blight Tom-Cast DSV threshold",
        retrieved_results=results,
        live_sensor_data={"wet_hours": 18, "cumulative_dsv": 4, "soil_moisture_pct": 34.5}
    )
    assert crag_res["confidence_grade"] in ("HIGH_CONFIDENCE", "CORRECTED_FALLBACK")
    assert len(crag_res["verified_sensor_facts"]) > 0
    assert "18 hours" in crag_res["verified_sensor_facts"][0]


def test_grower_assistant_integration():
    db = FarmDatabase("farm_pipeline.db")
    assistant = GrowerAssistant(db=db)

    alert = ZoneRiskAlert(
        alert_id="test_alert_01",
        farm_id="farm_pilot",
        zone_id="zone_1",
        timestamp=datetime.now(),
        risk_score=0.82,
        inspection_priority=1,
        visible_symptoms_present=False,
        pest_count=12,
        estimated_lead_time_days=4.5,
        evidence_summary={"cumulative_dsv": 3, "wet_hours": 16, "soil_anomaly_pct": 2.1},
        suggested_action="Pre-symptomatic alert: High incubation conditions. Inspect lower canopy."
    )

    explanation = assistant.explain_alert(alert)
    assert "Zone zone_1" in explanation["explanation"]
    assert len(explanation["citations"]) > 0
    assert "full_parent_protocol" in explanation
    assert len(explanation["full_parent_protocol"]) > 100


if __name__ == "__main__":
    print("Testing Metadata Filtering...")
    test_metadata_filtering()
    print("Metadata Filtering Passed!")

    print("Testing Parent-Document (Small-to-Big) Retrieval...")
    test_parent_document_retrieval()
    print("Parent-Document Retrieval Passed!")

    print("Testing HyDE Query Expansion...")
    test_hyde_query_expansion()
    print("HyDE Query Expansion Passed!")

    print("Testing Multi-Hop CRAG Evaluator...")
    test_multi_hop_crag_evaluator()
    print("Multi-Hop CRAG Passed!")

    print("Testing Grower Assistant Integration...")
    test_grower_assistant_integration()
    print("Grower Assistant Integration Passed!")

    print("\nALL ADVANCED RAG TESTS PASSED SUCCESSFULLY!")

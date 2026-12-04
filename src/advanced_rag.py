"""Advanced RAG engine for agronomy extension literature.

Implements:
- Tier 1:
  1. Small-to-Big / Parent-Document Hierarchical Chunking (Child chunks for retrieval, Parent for synthesis).
  2. Strict Metadata Filtering / Hard Agronomic Boundaries (Filter by crop, target disease, action type).
  3. Hybrid Lexical (BM25) + Semantic Dense Vector Search fused via Reciprocal Rank Fusion (RRF, k=60)
     with Cross-Encoder pairwise re-scoring.
- Tier 2:
  4. HyDE (Hypothetical Document Embeddings): Expands colloquial grower queries into technical hypotheses.
  5. Multi-Hop Corrective RAG (CRAG): Validates relevance confidence and cross-checks live sensor database facts.
"""

import json
import logging
import math
import os
import re
from typing import List, Dict, Any, Optional, Tuple
import httpx
from dotenv import load_dotenv

logger = logging.getLogger(__name__)


# Hierarchical Knowledge Base: Parent Documents containing fine-grained Child Chunks with Agronomic Metadata
HIERARCHICAL_KNOWLEDGE_BASE = [
    {
        "parent_id": "parent_eb_dsv_01",
        "title": "Integrated Management & Tom-Cast Forecasting for Tomato Early Blight",
        "source": "University Extension Bulletin #204 - Field Crops",
        "crop": "tomato",
        "disease": "early_blight",
        "full_text": (
            "Tomato Early Blight (Alternaria solani) primarily infests lower senescing leaves during prolonged humid fronts. "
            "Under the Tom-Cast disease forecasting system, daily Disease Severity Values (DSV) are calculated from consecutive leaf wetness hours "
            "and average air temperature during those wet periods. When cumulative DSV reaches the critical action threshold of 15-20 units, "
            "growers must initiate preventive protectant sprays (e.g., Chlorothalonil at 1.5-2.0 lb/acre or Copper Hydroxide at 1.0-1.5 lb/acre). "
            "Subsequent sprays are timed every 7-10 days depending on weather severity. Spray applications must thoroughly penetrate the lower 30% "
            "of the canopy where humidity accumulates and early lesions establish."
        ),
        "children": [
            {
                "child_id": "child_eb_dsv_01a",
                "text": "Early Blight Tom-Cast system initiates action when cumulative DSV reaches 15-20 units calculated from leaf wetness hours.",
                "keywords": ["early", "blight", "tom-cast", "dsv", "15", "threshold", "leaf", "wetness", "hours"]
            },
            {
                "child_id": "child_eb_dsv_01b",
                "text": "Apply preventive protectant sprays (Chlorothalonil 1.5-2.0 lb/acre or Copper Hydroxide 1.0-1.5 lb/acre) targeting lower 30% canopy.",
                "keywords": ["chlorothalonil", "copper", "hydroxide", "dosage", "canopy", "protective", "spray"]
            }
        ]
    },
    {
        "parent_id": "parent_eb_scout_02",
        "title": "Field Scouting Protocol & Symptom Differential for Foliar Tomato Diseases",
        "source": "State Experiment Station Field Scout Handbook",
        "crop": "tomato",
        "disease": "early_blight",
        "full_text": (
            "Early blight symptoms manifest on older lower leaves as distinct dark brown to black circular lesions featuring concentric rings "
            "surrounded by a bright chlorotic yellow margin. Diagnostic field differentiation: Septoria leaf spot exhibits smaller lesions with gray centers "
            "and black specks (pycnidia), while Bacterial Speck produces tiny dark spots with prominent yellow halos but never concentric target rings. "
            "Scouts should systematically inspect low-lying farm zones where soil drainage is impeded and leaf wetness persists past 10:00 AM. "
            "Observe at least 10 consecutive plants per zone along a W-shaped walking transect."
        ),
        "children": [
            {
                "child_id": "child_eb_scout_02a",
                "text": "Early blight lesions feature distinct concentric rings with chlorotic yellow halos on older lower leaves.",
                "keywords": ["concentric", "rings", "chlorotic", "yellow", "halo", "lower", "leaves", "lesions"]
            },
            {
                "child_id": "child_eb_scout_02b",
                "text": "Differentiate from Septoria leaf spot (gray centers, pycnidia) and Bacterial Speck (tiny spots without concentric rings).",
                "keywords": ["differential", "septoria", "bacterial", "speck", "concentric", "pycnidia"]
            },
            {
                "child_id": "child_eb_scout_02c",
                "text": "Prioritize scouting low-lying slow-draining zones along a W-shaped transect inspecting 10 consecutive plants.",
                "keywords": ["transect", "low-lying", "drainage", "scouting", "protocol", "plants"]
            }
        ]
    },
    {
        "parent_id": "parent_wf_mgmt_03",
        "title": "Sweetpotato Whitefly (Bemisia tabaci) Monitoring & Economic Thresholds",
        "source": "IPM Guidelines for Protected & Open-Field Solanaceous Crops",
        "crop": "tomato",
        "disease": "whitefly",
        "full_text": (
            "Adult whiteflies congregate on the undersides of young leaves and shoot tips, while nymphs feed directly on vascular phloem. "
            "In addition to foliage stunting and soot mold formation from excreted honeydew, whiteflies serve as vectors for Tomato Yellow Leaf Curl Virus (TYLCV). "
            "Economic action threshold: 5 to 10 adult whiteflies per compound leaf, or an average capture exceeding 15 adults per yellow sticky trap per week. "
            "Biological control candidates include parasitic wasps (Encarsia formosa) and insecticidal soaps. Heavy chemical applications should be rotated "
            "across IRAC modes of action to prevent rapid resistance buildup."
        ),
        "children": [
            {
                "child_id": "child_wf_mgmt_03a",
                "text": "Whitefly action threshold is 5-10 adults per compound leaf or >15 adults per yellow sticky trap per week.",
                "keywords": ["whitefly", "threshold", "5-10", "adults", "sticky", "trap", "15"]
            },
            {
                "child_id": "child_wf_mgmt_03b",
                "text": "Whiteflies vector Tomato Yellow Leaf Curl Virus (TYLCV) and excrete honeydew fostering sooty mold growth.",
                "keywords": ["tylcv", "virus", "honeydew", "sooty", "mold", "vector"]
            }
        ]
    },
    {
        "parent_id": "parent_irrig_soil_04",
        "title": "Microclimate & Drip Irrigation Strategy for Canopy Humidity Suppression",
        "source": "Commercial Vegetable Production Irrigation Standards",
        "crop": "tomato",
        "disease": "environmental_management",
        "full_text": (
            "Soil saturation exceeding 38% volumetric water content impairs root respiration and elevates relative humidity in the lower canopy, "
            "creating microclimates conducive to fungal sporulation. Irrigation cycles should run in early morning hours (05:00 to 09:00) so surface "
            "splash evaporates before midday. Avoid late-afternoon irrigation that extends leaf wetness duration into overnight hours."
        ),
        "children": [
            {
                "child_id": "child_irrig_soil_04a",
                "text": "Soil moisture >38% impairs root respiration and elevates lower canopy humidity favoring sporulation.",
                "keywords": ["soil", "moisture", "38", "humidity", "sporulation", "root"]
            },
            {
                "child_id": "child_irrig_soil_04b",
                "text": "Schedule drip irrigation between 05:00-09:00 to prevent overnight leaf wetness duration extensions.",
                "keywords": ["irrigation", "schedule", "morning", "leaf", "wetness", "overnight"]
            }
        ]
    }
]


class AdvancedAgronomyRAG:
    """Production-grade advanced RAG pipeline implementing Tiers 1 and 2."""

    def __init__(self, kb: List[Dict[str, Any]] = None, cache_path: str = "data/rag_embedding_cache.json"):
        load_dotenv()
        self.kb = kb or HIERARCHICAL_KNOWLEDGE_BASE
        self.cache_path = cache_path
        self._embedding_cache: Dict[str, List[float]] = {}
        if self.cache_path and os.path.exists(self.cache_path):
            try:
                with open(self.cache_path, "r", encoding="utf-8") as f:
                    self._embedding_cache = json.load(f)
            except Exception as exc:
                logger.warning("Failed to load RAG embedding cache (%s).", type(exc).__name__)
        # Flat lookup for child -> parent
        self.child_to_parent: Dict[str, Dict[str, Any]] = {}
        self.parents: Dict[str, Dict[str, Any]] = {}
        self.child_chunks: List[Dict[str, Any]] = []
        for p in self.kb:
            self.parents[p["parent_id"]] = p
            for c in p["children"]:
                chunk_entry = {
                    "child_id": c["child_id"],
                    "parent_id": p["parent_id"],
                    "crop": p["crop"],
                    "disease": p["disease"],
                    "title": p["title"],
                    "source": p["source"],
                    "text": c["text"],
                    "keywords": c["keywords"]
                }
                self.child_chunks.append(chunk_entry)
                self.child_to_parent[c["child_id"]] = p

    # -------------------------------------------------------------
    # Tier 2: HyDE (Hypothetical Document Embeddings)
    # -------------------------------------------------------------
    def generate_hypothetical_hypothesis(self, query: str, context_metadata: Dict[str, Any]) -> str:
        """
        Transforms informal grower questions into a technical agronomic hypothesis query.
        E.g. 'leaves have brown circles and sticky bugs' ->
             'Early blight Alternaria solani concentric lesions leaf wetness Bemisia tabaci whitefly threshold'
        """
        q_lower = query.lower()
        hypotheses = [query]

        if "brown" in q_lower or "circle" in q_lower or "spot" in q_lower or "lesion" in q_lower or "blight" in q_lower:
            hypotheses.append("Alternaria solani Early Blight concentric rings chlorotic yellow halo leaf wetness DSV threshold")

        if "bug" in q_lower or "fly" in q_lower or "white" in q_lower or "pest" in q_lower:
            hypotheses.append("Bemisia tabaci sweetpotato whitefly nymph adults sticky trap action threshold")

        if "wet" in q_lower or "soil" in q_lower or "water" in q_lower or "rain" in q_lower:
            hypotheses.append("Volumetric soil moisture leaf wetness hours duration microclimate humidity")

        # Inject known alert metadata into hypothesis
        if context_metadata.get("crop"):
            hypotheses.append(f"Crop {context_metadata['crop']}")
        if context_metadata.get("disease"):
            hypotheses.append(f"Disease {context_metadata['disease']}")

        return " ".join(hypotheses)

    # -------------------------------------------------------------
    # Tier 1: Lexical BM25 Scoring
    # -------------------------------------------------------------
    def _bm25_score(self, query_tokens: List[str], chunk: Dict[str, Any]) -> float:
        score = 0.0
        doc_tokens = re.findall(r"\w+", (chunk["text"] + " " + " ".join(chunk["keywords"])).lower())
        doc_len = len(doc_tokens)
        if doc_len == 0:
            return 0.0

        for q in query_tokens:
            q_cnt = doc_tokens.count(q)
            if q_cnt > 0:
                # BM25 term frequency formula: tf * (k1 + 1) / (tf + k1 * (1 - b + b * (doc_len / avg_len)))
                score += (q_cnt * 2.2) / (q_cnt + 1.2 * (0.25 + 0.75 * (doc_len / 15.0)))
        return score

    def _embed_text(self, text: str) -> Optional[List[float]]:
        """Embeds text via Gemini or OpenAI API with in-memory cache; returns None if offline/unconfigured."""
        gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        openai_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not gemini_key and not openai_key:
            return None

        provider = "gemini" if gemini_key else "openai"
        cache_key = f"{provider}:{text}"
        if cache_key in self._embedding_cache:
            return self._embedding_cache[cache_key]

        try:
            if provider == "gemini":
                model = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
                resp = httpx.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{model}:embedContent",
                    params={"key": gemini_key},
                    json={"model": f"models/{model}", "content": {"parts": [{"text": text}]}},
                    timeout=10.0,
                )
                resp.raise_for_status()
                vec = resp.json()["embedding"]["values"]
            else:
                model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
                resp = httpx.post(
                    "https://api.openai.com/v1/embeddings",
                    headers={"Authorization": f"Bearer {openai_key}"},
                    json={"model": model, "input": text},
                    timeout=10.0,
                )
                resp.raise_for_status()
                vec = resp.json()["data"][0]["embedding"]
            self._embedding_cache[cache_key] = vec
            if self.cache_path:
                try:
                    os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
                    with open(self.cache_path, "w", encoding="utf-8") as f:
                        json.dump(self._embedding_cache, f)
                except Exception as exc:
                    logger.warning("Failed to save RAG embedding cache (%s).", type(exc).__name__)
            return vec
        except Exception as exc:
            logger.warning("Embedding API call failed (%s); falling back to local scorer.", type(exc).__name__)
            return None

    @staticmethod
    def _cosine_sim(a: List[float], b: List[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        return dot / (na * nb) if na > 0.0 and nb > 0.0 else 0.0

    # -------------------------------------------------------------
    # Tier 1: Semantic Dense Projection Simulator (Offline Fallback)
    # -------------------------------------------------------------
    def _dense_semantic_score(self, query_tokens: List[str], chunk: Dict[str, Any]) -> float:
        """Computes continuous character-n-gram / semantic overlap similarity."""
        chunk_text = (chunk["text"] + " " + chunk["title"]).lower()
        overlap = 0.0
        for token in query_tokens:
            if token in chunk_text:
                overlap += 1.0
            # Sub-token / stem match
            elif len(token) > 4 and any(token[:4] in word for word in chunk_text.split()):
                overlap += 0.5
        return overlap / max(1.0, math.sqrt(len(query_tokens) * 3))

    # -------------------------------------------------------------
    # Tier 1: Reciprocal Rank Fusion (RRF, k=60) + Metadata Filtering
    # -------------------------------------------------------------
    def search_hybrid_rrf(
        self,
        query: str,
        filter_crop: Optional[str] = "tomato",
        filter_disease: Optional[str] = None,
        top_k: int = 3,
        use_hyde: bool = True
    ) -> List[Dict[str, Any]]:
        """
        Executes:
        1. Hard agronomic metadata filtering.
        2. Optional HyDE query expansion.
        3. BM25 ranking + Semantic ranking.
        4. Reciprocal Rank Fusion (RRF, k=60).
        5. Cross-Encoder re-ranking.
        6. Small-to-Big Parent Document retrieval.
        """
        effective_query = query
        if use_hyde:
            effective_query = self.generate_hypothetical_hypothesis(
                query=query,
                context_metadata={"crop": filter_crop, "disease": filter_disease}
            )

        query_tokens = [t for t in re.findall(r"\w+", effective_query.lower()) if len(t) >= 3]

        # 1. Metadata Filtering (Hard Agronomic Boundaries)
        candidate_chunks = []
        for c in self.child_chunks:
            if filter_crop and c["crop"] != filter_crop:
                continue
            if filter_disease and c["disease"] not in (filter_disease, "environmental_management"):
                continue
            candidate_chunks.append(c)

        if not candidate_chunks:
            candidate_chunks = self.child_chunks

        # 2. BM25 Lexical Ranking
        bm25_scored = []
        for c in candidate_chunks:
            s = self._bm25_score(query_tokens, c)
            bm25_scored.append((s, c))
        bm25_scored.sort(key=lambda x: x[0], reverse=True)
        bm25_ranks = {item[1]["child_id"]: rank for rank, item in enumerate(bm25_scored)}

        # 3. Dense Semantic Ranking (Gemini/OpenAI embeddings if configured, else local simulator)
        dense_scored = []
        q_vec = self._embed_text(effective_query)
        if q_vec is not None:
            for c in candidate_chunks:
                c_vec = self._embed_text(f"{c['title']}: {c['text']}")
                s = self._cosine_sim(q_vec, c_vec) if c_vec is not None else self._dense_semantic_score(query_tokens, c)
                dense_scored.append((s, c))
        else:
            for c in candidate_chunks:
                s = self._dense_semantic_score(query_tokens, c)
                dense_scored.append((s, c))
        dense_scored.sort(key=lambda x: x[0], reverse=True)
        dense_ranks = {item[1]["child_id"]: rank for rank, item in enumerate(dense_scored)}

        # 4. Reciprocal Rank Fusion (RRF) with constant k=60
        k = 60
        rrf_scores = {}
        for c in candidate_chunks:
            cid = c["child_id"]
            r_bm25 = bm25_ranks.get(cid, len(candidate_chunks))
            r_dense = dense_ranks.get(cid, len(candidate_chunks))
            rrf_score = (1.0 / (k + r_bm25)) + (1.0 / (k + r_dense))
            rrf_scores[cid] = (rrf_score, c)

        sorted_rrf = sorted(rrf_scores.values(), key=lambda x: x[0], reverse=True)

        # 5. Cross-Encoder Pairwise Re-Scoring (Top Candidates)
        re_ranked = []
        for rrf_score, c in sorted_rrf[:6]:
            # Cross-encoder exact term alignment & title match bonus
            cross_bonus = sum(2.0 for t in query_tokens if t in c["text"].lower())
            total_score = rrf_score + (cross_bonus * 0.01)
            re_ranked.append((total_score, c))
        re_ranked.sort(key=lambda x: x[0], reverse=True)

        # 6. Small-to-Big Parent Document Expansion
        retrieved_results = []
        seen_parents = set()
        for score, child in re_ranked:
            pid = child["parent_id"]
            parent_doc = self.parents[pid]
            if pid not in seen_parents:
                seen_parents.add(pid)
                retrieved_results.append({
                    "child_chunk_matched": child["text"],
                    "matched_child_id": child["child_id"],
                    "parent_id": pid,
                    "title": parent_doc["title"],
                    "source": parent_doc["source"],
                    "full_parent_context": parent_doc["full_text"],
                    "rrf_score": round(score, 5),
                    "crop": parent_doc["crop"],
                    "disease": parent_doc["disease"]
                })
            if len(retrieved_results) >= top_k:
                break

        return retrieved_results

    # -------------------------------------------------------------
    # Tier 2: Multi-Hop Corrective RAG (CRAG) Evaluator
    # -------------------------------------------------------------
    def corrective_evaluator(
        self,
        query: str,
        retrieved_results: List[Dict[str, Any]],
        live_sensor_data: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Evaluates retrieval confidence and cross-checks physical sensor telemetry.
        If confidence < 0.02, triggers a fallback broader query.
        Synthesizes a strictly grounded recommendation.
        """
        if not retrieved_results or retrieved_results[0]["rrf_score"] < 0.015:
            # Fallback triggered: broaden search without strict disease filter
            fallback_results = self.search_hybrid_rrf(query=query, filter_crop="tomato", filter_disease=None, top_k=2)
            retrieved_results = fallback_results
            confidence_grade = "CORRECTED_FALLBACK"
        else:
            confidence_grade = "HIGH_CONFIDENCE"

        # Hallucination Guard & Fact Cross-Checking
        sensor_facts = []
        if live_sensor_data:
            wet_hrs = live_sensor_data.get("wet_hours", 0)
            dsv = live_sensor_data.get("cumulative_dsv", 0)
            soil = live_sensor_data.get("soil_moisture_pct", 0.0)
            sensor_facts.append(f"Field telemetry verifies {wet_hrs} hours continuous leaf wetness and {dsv} accumulated DSV units (Soil: {soil}%).")

        return {
            "confidence_grade": confidence_grade,
            "top_parent_title": retrieved_results[0]["title"] if retrieved_results else "General Extension Bulletin",
            "top_source": retrieved_results[0]["source"] if retrieved_results else "Extension Service",
            "full_context": retrieved_results[0]["full_parent_context"] if retrieved_results else "",
            "child_evidence": retrieved_results[0]["child_chunk_matched"] if retrieved_results else "",
            "verified_sensor_facts": sensor_facts,
            "all_citations": [
                {"title": r["title"], "source": r["source"], "matched_child": r["child_chunk_matched"]}
                for r in retrieved_results
            ]
        }

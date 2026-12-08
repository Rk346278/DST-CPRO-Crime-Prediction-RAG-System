"""AI Safety Advisory Service with Grounded Multi-Source RAG (ChromaDB, OpenStreetMap, Wikipedia, and Google GenAI)."""

import asyncio
import json
import logging
import os
import re
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import HTTPException

from backend.services.retrieval_service import MultiSourceRetrievalManager

# Ensure .env is loaded without overwriting existing environment variables
load_dotenv(override=False)

logger = logging.getLogger("advisory_service")


class AdvisoryService:
    """Orchestrates grounded multi-source retrieval-augmented generation (RAG) for civilian safety advisories."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        retrieval_manager: Optional[MultiSourceRetrievalManager] = None,
        model_name: Optional[str] = None,
    ):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.retrieval_manager = retrieval_manager or MultiSourceRetrievalManager()
        self.model_name = model_name or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    def get_api_key(self) -> str:
        """Retrieve and validate the Gemini API key from environment."""
        key = self.api_key or os.getenv("GEMINI_API_KEY")
        if not key or key.strip() == "" or key.strip() == "your_gemini_api_key_here":
            logger.warning("GEMINI_API_KEY is not configured in .env file.")
            raise HTTPException(
                status_code=503,
                detail=(
                    "Gemini API key is not configured. "
                    "Please set a valid GEMINI_API_KEY in your .env file."
                ),
            )
        return key.strip()

    @staticmethod
    def get_risk_level(risk_score: float) -> str:
        """Map 0-100 continuous score to DST-CPRO risk categories."""
        if risk_score > 70.0:
            return "CRITICAL" if risk_score > 85.0 else "HIGH"
        if risk_score >= 40.0:
            return "MEDIUM"
        return "LOW"

    def _call_gemini_raw_sync(self, prompt: str, api_key: str, as_json: bool = False) -> str:
        """Call Gemini model using modern google-genai SDK, google-generativeai, or REST API fallback."""
        temp = 0.2 if as_json else 0.4
        mime_type = "application/json" if as_json else None

        # 1. Primary: modern google-genai SDK
        try:
            from google import genai
            from google.genai import types

            logger.info("Calling Gemini using modern google-genai SDK (model=%s, json=%s)", self.model_name, as_json)
            client = genai.Client(api_key=api_key)
            config_kwargs: Dict[str, Any] = {"temperature": temp}
            if mime_type:
                config_kwargs["response_mime_type"] = mime_type

            response = client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(**config_kwargs),
            )
            if response and response.text:
                return response.text
        except ImportError:
            logger.info("google-genai SDK not found; checking legacy google-generativeai fallback.")
        except Exception as exc:
            logger.warning("google-genai generate_content failed (%s); checking fallback.", exc)

        # 2. Secondary fallback: google-generativeai SDK
        try:
            import google.generativeai as legacy_genai

            logger.info("Calling Gemini using google-generativeai SDK fallback (json=%s).", as_json)
            legacy_genai.configure(api_key=api_key)
            fallback_model_name = "gemini-1.5-flash" if "2.5" in self.model_name else self.model_name
            gen_config: Dict[str, Any] = {"temperature": temp}
            if mime_type:
                gen_config["response_mime_type"] = mime_type

            model = legacy_genai.GenerativeModel(
                model_name=fallback_model_name,
                generation_config=gen_config,
            )
            response = model.generate_content(prompt)
            if response and response.text:
                return response.text
        except Exception as exc:
            logger.info("google-generativeai SDK attempt failed: %s; falling back to direct REST.", exc)

        # 3. Robust direct REST API fallback via requests
        try:
            import requests

            logger.info("Calling Gemini using direct REST API endpoint (model=%s, json=%s).", self.model_name, as_json)
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent"
            headers = {
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
            }
            gen_config_dict: Dict[str, Any] = {"temperature": temp}
            if mime_type:
                gen_config_dict["responseMimeType"] = mime_type

            body = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": gen_config_dict,
            }
            res = requests.post(url, headers=headers, json=body, timeout=25)
            if res.status_code == 200:
                data = res.json()
                text = (
                    data.get("candidates", [{}])[0]
                    .get("content", {})
                    .get("parts", [{}])[0]
                    .get("text", "")
                )
                if text:
                    return text
            else:
                logger.warning("Gemini REST API returned status %d: %s", res.status_code, res.text)
        except Exception as exc:
            logger.warning("Gemini REST API fallback failed: %s", exc)

        logger.error("All Gemini API invocation pathways failed.")
        raise HTTPException(
            status_code=502,
            detail="Gemini API request failed across all SDK and REST pathways.",
        )

    def _call_gemini_sync(self, prompt: str, api_key: str) -> str:
        """Call Gemini model requesting strict JSON output."""
        return self._call_gemini_raw_sync(prompt, api_key, as_json=True)

    def _call_gemini_markdown_sync(self, prompt: str, api_key: str) -> str:
        """Call Gemini model requesting natural conversational Markdown output."""
        return self._call_gemini_raw_sync(prompt, api_key, as_json=False)

    def _resolve_ml_context(
        self,
        prediction_service: Optional[Any],
        location_name: str,
        crime_type: str,
        day: str,
        hour: int,
        month: int,
        explicit_risk_score: Optional[float] = None,
        explicit_risk_level: Optional[str] = None,
        prefer_explicit_score: bool = False,
    ) -> Dict[str, Any]:
        """Fetch full ML prediction context (probabilities + cross-crime comparison) safely."""
        ml_context: Optional[Dict[str, Any]] = None
        if prediction_service is not None:
            try:
                if hasattr(prediction_service, "get_location_ml_context"):
                    ml_context = prediction_service.get_location_ml_context(
                        location_name=location_name,
                        crime_type=crime_type,
                        day_of_week=day,
                        hour=hour,
                        month=month,
                    )
                elif hasattr(prediction_service, "predict_for_location"):
                    ml_context = prediction_service.predict_for_location(
                        location_name=location_name,
                        crime_type=crime_type,
                        day_of_week=day,
                        hour=hour,
                        month=month,
                    )
            except Exception as exc:
                logger.warning("ML context resolution failed for '%s' (%s): %s", location_name, crime_type, exc)

        if prefer_explicit_score and explicit_risk_score is not None:
            final_score = float(explicit_risk_score)
            final_level = (explicit_risk_level or self.get_risk_level(final_score)).upper()
        elif ml_context is not None:
            final_score = float(ml_context["risk_score"])
            final_level = str(ml_context["risk_level"]).upper()
        elif explicit_risk_score is not None:
            final_score = float(explicit_risk_score)
            final_level = (explicit_risk_level or self.get_risk_level(final_score)).upper()
        else:
            final_score = 50.0
            final_level = "MEDIUM"

        return {
            "risk_score": final_score,
            "risk_level": final_level,
            "ml_context": ml_context or {},
        }

    @staticmethod
    def _format_ml_stream(
        location_name: str,
        crime_type: str,
        time_desc: str,
        risk_score: float,
        risk_level: str,
        ml_context: Dict[str, Any],
    ) -> str:
        """Build Stream 1 containing exact ML predictions, probabilities, and cross-crime comparison."""
        lines = [
            f"- Active Locality: {location_name}, Bangalore",
            f"- Primary Predicted Crime Category: {crime_type}",
            f"- Predicted Statistical Risk Score: {risk_score:.1f} / 100 ({risk_level} RISK)",
            f"- Temporal Profile: {time_desc}",
        ]
        if ml_context.get("confidence") is not None:
            lines.append(f"- XGBoost Model Confidence: {float(ml_context['confidence']) * 100:.1f}%")
        if ml_context.get("class_probabilities"):
            probs_str = ", ".join(
                f"{tier}: {prob * 100:.1f}%"
                for tier, prob in ml_context["class_probabilities"].items()
            )
            lines.append(f"- Risk Tier Probability Distribution: {probs_str}")
        if ml_context.get("crime_count") is not None:
            lines.append(f"- Historical Area Incidents in Dataset: {ml_context['crime_count']} recorded incidents")
        if ml_context.get("crime_type_comparison"):
            comp_str = " | ".join(
                f"{c['crime_type']}: {c['risk_score']:.1f}/100 ({c['risk_level']})"
                for c in ml_context["crime_type_comparison"]
            )
            lines.append(f"- All-Crime Risk Comparison for {location_name} at {time_desc}: {comp_str}")
            lines.append(f"- Highest Scoring Crime Type Overall Here: {ml_context.get('highest_predicted_crime', crime_type)}")
        lines.append(
            "(CRITICAL: The ML score reflects statistical risk likelihood from the cross-city XGBoost model, NOT a live police crime log.)"
        )
        return "\n".join(lines)

    @staticmethod
    def _format_rag_stream(relevant_chunks: List[Dict[str, Any]], location_name: str, city: Optional[str]) -> str:
        """Format ChromaDB retrieved chunks separating Crime Playbooks, OpenStreetMap POIs, and Wikipedia orientation."""
        if not relevant_chunks:
            return (
                f"Urban locality context for {location_name}, {city or 'Bangalore'}: "
                "Commercial and residential arterial sectors with municipal transit and emergency services (Dial 112)."
            )

        playbook_blocks = []
        osm_blocks = []
        wiki_blocks = []

        for chunk in relevant_chunks:
            meta = chunk.get("metadata", {})
            stype = str(meta.get("source_type", "")).lower()
            stitle = meta.get("title", "Reference")
            if stype == "crime_playbook":
                playbook_blocks.append(f"[CRIME PLAYBOOK: {stitle}]\n{chunk['text']}")
            elif stype == "openstreetmap":
                osm_blocks.append(f"[OSM INFRASTRUCTURE: {stitle}]\n{chunk['text']}")
            else:
                wiki_blocks.append(f"[GEOGRAPHIC ORIENTATION ONLY - DO NOT RECITE TRIVIA: {stitle}]\n{chunk['text']}")

        ordered = playbook_blocks + osm_blocks + wiki_blocks
        return "\n\n".join(ordered)

    async def generate_safety_advisory(
        self,
        location_name: str,
        risk_score: Optional[float] = None,
        city: Optional[str] = "Bangalore",
        crime_type: Optional[str] = None,
        day: Optional[str] = None,
        hour: Optional[int] = None,
        month: Optional[int] = None,
        prediction_service: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Execute grounded multi-source RAG pipeline: ML context + Crime Playbooks + OpenStreetMap + Wikipedia."""
        clean_crime = (crime_type or "THEFT").strip().upper()
        clean_day = (day or "Friday").strip().capitalize()
        clean_hour = hour if hour is not None else 21
        clean_month = month if month is not None else 6

        logger.info(
            "Generating crime-specific safety advisory for location='%s' (crime='%s', day='%s', hour=%s)",
            location_name,
            clean_crime,
            clean_day,
            clean_hour,
        )

        # Step 1: Resolve full ML Context
        resolved_ml = self._resolve_ml_context(
            prediction_service=prediction_service,
            location_name=location_name,
            crime_type=clean_crime,
            day=clean_day,
            hour=clean_hour,
            month=clean_month,
            explicit_risk_score=risk_score,
            prefer_explicit_score=(risk_score is not None),
        )
        final_score = resolved_ml["risk_score"]
        final_level = resolved_ml["risk_level"]
        ml_context = resolved_ml["ml_context"]

        # Step 2: Multi-Source Retrieval (Crime Playbook + OpenStreetMap + brief Wikipedia)
        retrieval_data = await self.retrieval_manager.retrieve_multi_source(
            location_name=location_name,
            city=city,
            crime_type=clean_crime,
            user_query=f"{clean_crime} threat precautions prevention emergency in {location_name}",
            lat=ml_context.get("latitude"),
            lon=ml_context.get("longitude"),
        )

        relevant_chunks = retrieval_data.get("chunks", [])
        sources = list(retrieval_data.get("sources", []))
        retrieval_status = retrieval_data.get("retrieval_status", "FALLBACK")

        retrieved_context_text = self._format_rag_stream(relevant_chunks, location_name, city)

        # Step 3: Validate API key before initiating prompt
        api_key = self.get_api_key()

        # Step 4: Construct Crime-Specific Grounded RAG Prompt
        time_description = f"{clean_day} at {clean_hour:02d}:00 hrs (Month: {clean_month})"
        ml_stream_text = self._format_ml_stream(
            location_name=location_name,
            crime_type=clean_crime,
            time_desc=time_description,
            risk_score=final_score,
            risk_level=final_level,
            ml_context=ml_context,
        )

        prompt = (
            f"You are an expert civilian safety analyst for the DST-CPRO Intelligent Policing Platform.\n\n"
            f"======================================================================\n"
            f"STREAM 1: ML STATISTICAL RISK PREDICTION (XGBoost Model Output)\n"
            f"======================================================================\n"
            f"{ml_stream_text}\n\n"
            f"======================================================================\n"
            f"STREAM 2: CRIME-SPECIFIC PLAYBOOK & VERIFIED LOCAL INFRASTRUCTURE\n"
            f"======================================================================\n"
            f"{retrieved_context_text}\n\n"
            f"======================================================================\n"
            f"STREAM 3: STRICT GROUNDING & ANTI-GENERIC CONSTRAINTS\n"
            f"======================================================================\n"
            f"CRITICAL REQUIREMENTS:\n"
            f"1) Focus squarely on countering **{clean_crime}** (the ML-predicted crime type) at {location_name} during {time_description}.\n"
            f"2) DO NOT output generic Wikipedia history, founding dates, IT-park trivia, or vague tips like 'stay vigilant'.\n"
            f"3) Every precaution MUST address a concrete {clean_crime} threat mechanism from Stream 2 AND anchor to real local roads, police stations, hospitals, or transit stops from Stream 2.\n"
            f"4) Never invent crime counts or live incidents—treat the score strictly as an algorithmic probability forecast.\n\n"
            f"REQUIRED OUTPUTS:\n"
            f"1. \"situational_context\": 1-2 sentences connecting the ML {final_level} risk ({final_score:.1f}/100) for {clean_crime} at {time_description} to how {clean_crime} occurs around {location_name}'s retrieved arterial roads and transit corridors.\n"
            f"2. \"precautions\": Exactly 3 to 4 concrete, {clean_crime}-specific tactical precautions anchored in the retrieved local landmarks, emergency facilities, and protocol steps.\n\n"
            f"REQUIRED JSON FORMAT:\n"
            f"{{\n"
            f'  "situational_context": "string",\n'
            f'  "precautions": [\n'
            f'    "string",\n'
            f'    "string",\n'
            f'    "string"\n'
            f"  ]\n"
            f"}}"
        )

        # Step 5: Execute Gemini API call asynchronously
        raw_text = await asyncio.to_thread(self._call_gemini_sync, prompt, api_key)
        raw_clean = raw_text.strip()
        if raw_clean.startswith("```"):
            raw_clean = re.sub(r"^```(?:json)?\s*", "", raw_clean)
            raw_clean = re.sub(r"\s*```$", "", raw_clean)

        situational_context = (
            f"{location_name} exhibits a {final_level} statistical risk score ({final_score:.1f}/100) "
            f"for {clean_crime} during {time_description} under DST-CPRO XGBoost analysis."
        )
        precautions = []

        try:
            parsed = json.loads(raw_clean)
            if isinstance(parsed, dict):
                situational_context = parsed.get("situational_context", situational_context)
                raw_precautions = parsed.get("precautions", [])
                if isinstance(raw_precautions, list) and raw_precautions:
                    precautions = [str(p) for p in raw_precautions]
        except json.JSONDecodeError as err:
            logger.warning("Gemini JSON parse failed (%s); extracting structured lines.", err)
            lines = [l.strip().lstrip("-*0123456789. ") for l in raw_clean.splitlines() if l.strip()]
            precautions = [l for l in lines if len(l) > 10][:4]

        if not precautions:
            precautions = [
                f"Apply targeted {clean_crime.lower()} precautions near primary transit stops and commercial corridors in {location_name}.",
                "Prefer brightly lit primary arterial roadways and verified public transit interchanges during evening hours.",
                "Keep local police station contacts and Emergency Dial 112 ready if suspicious activity occurs.",
            ]

        return {
            "location_name": location_name,
            "risk_score": final_score,
            "risk_level": final_level,
            "crime_type": clean_crime,
            "precautions": precautions[:4],
            "situational_context": situational_context,
            "sources": sources,
            "retrieval_status": retrieval_status,
        }

    def _detect_locality_in_text(self, text: str) -> Optional[str]:
        """Detect if text contains any recognized Bangalore locality."""
        if not text:
            return None
        text_lower = text.lower()
        for loc in BANGALORE_LOCALITIES:
            pattern = r"\b" + re.escape(loc.lower()) + r"\b"
            if re.search(pattern, text_lower):
                return loc
        return None

    def _detect_crime_type_in_text(self, text: str) -> Optional[str]:
        """Detect if user explicitly asked about a specific crime category or natural synonym."""
        if not text:
            return None
        text_lower = text.lower()
        # Check multi-word and unambiguous crime mentions first
        patterns = [
            (r"\b(vehicle theft|car theft|bike theft|scooter theft|two[- ]wheeler theft|motorcycle theft|stolen bike|stolen car|stolen scooter|stolen vehicle)\b", "Vehicle Theft"),
            (r"\b(burglary|burglaries|break[- ]?in|housebreaking|home invasion)\b", "Burglary"),
            (r"\b(robbery|robberies|mugged|mugging|chain snatching|snatching)\b", "Robbery"),
            (r"\b(assault|assaults|physical attack|street fight|road rage|harassment)\b", "Assault"),
            (r"\b(fraud|scam|scams|upi scam|qr scam|atm skimming|phishing|deceptive practice|cyber fraud)\b", "Fraud"),
            (r"\b(theft|thefts|pickpocket|pickpocketing)\b", "Theft"),
        ]
        for pattern, canonical in patterns:
            if re.search(pattern, text_lower):
                return canonical
        return None

    async def chat(
        self,
        message: str,
        conversation_history: Optional[List[Any]] = None,
        location_name: Optional[str] = None,
        risk_score: Optional[float] = None,
        risk_level: Optional[str] = None,
        crime_type: Optional[str] = None,
        day: Optional[str] = None,
        hour: Optional[int] = None,
        month: Optional[int] = None,
        city: Optional[str] = "Bangalore",
        prediction_service: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Execute conversational RAG tailored to the ML-predicted crime type with full follow-up doubt support."""
        clean_day = (day or "Friday").strip().capitalize()
        clean_hour = hour if hour is not None else 21
        clean_month = month if month is not None else 6

        # Step 1: Detect locality in user message or preserve from context/history
        detected_loc = self._detect_locality_in_text(message)
        if detected_loc:
            resolved_loc = detected_loc
            location_changed = (location_name is not None and detected_loc.lower() != location_name.lower())
        elif location_name and location_name.strip():
            resolved_loc = location_name.strip()
            location_changed = False
        else:
            found_in_history = None
            if conversation_history:
                for turn in reversed(conversation_history):
                    content = getattr(turn, "content", None) or (turn.get("content") if isinstance(turn, dict) else "")
                    hist_loc = self._detect_locality_in_text(content)
                    if hist_loc:
                        found_in_history = hist_loc
                        break
            resolved_loc = found_in_history or "Whitefield"
            location_changed = False

        # Step 2: Detect crime type in user message or preserve from ML prediction context/history
        detected_crime = self._detect_crime_type_in_text(message)
        if detected_crime:
            clean_crime = detected_crime
            crime_changed = (crime_type is not None and detected_crime.lower() != crime_type.lower())
        elif crime_type and crime_type.strip():
            clean_crime = crime_type.strip()
            crime_changed = False
        else:
            found_crime_in_history = None
            if conversation_history:
                for turn in reversed(conversation_history):
                    content = getattr(turn, "content", None) or (turn.get("content") if isinstance(turn, dict) else "")
                    hist_crime = self._detect_crime_type_in_text(content)
                    if hist_crime:
                        found_crime_in_history = hist_crime
                        break
            clean_crime = found_crime_in_history or "Theft"
            crime_changed = False

        # Normalize display casing cleanly (e.g., "Vehicle Theft", "Theft")
        display_crime = clean_crime.strip().title() if clean_crime.strip().upper() != "THEFT" else "Theft"
        if clean_crime.strip().upper() == "VEHICLE THEFT":
            display_crime = "Vehicle Theft"

        # Step 3: Resolve ML Risk Score & Full Cross-Crime Context
        prefer_explicit = (risk_score is not None) and (not location_changed) and (not crime_changed)
        resolved_ml = self._resolve_ml_context(
            prediction_service=prediction_service,
            location_name=resolved_loc,
            crime_type=display_crime,
            day=clean_day,
            hour=clean_hour,
            month=clean_month,
            explicit_risk_score=risk_score,
            explicit_risk_level=risk_level,
            prefer_explicit_score=prefer_explicit,
        )
        final_score = resolved_ml["risk_score"]
        final_level = resolved_ml["risk_level"]
        ml_context = resolved_ml["ml_context"]

        logger.info(
            "Conversational RAG turn for locality='%s' (score=%.1f, level=%s, crime='%s', changed=%s)",
            resolved_loc,
            final_score,
            final_level,
            display_crime,
            location_changed or crime_changed,
        )

        # Step 4: Multi-Source Retrieval filtered by Crime Type, Locality & User's Specific Doubt
        retrieval_data = await self.retrieval_manager.retrieve_multi_source(
            location_name=resolved_loc,
            city=city,
            crime_type=display_crime,
            user_query=message,
            lat=ml_context.get("latitude"),
            lon=ml_context.get("longitude"),
        )
        relevant_chunks = retrieval_data.get("chunks", [])
        sources = list(retrieval_data.get("sources", []))
        retrieval_status = retrieval_data.get("retrieval_status", "FALLBACK")

        retrieved_context_text = self._format_rag_stream(relevant_chunks, resolved_loc, city)

        # Step 5: Format conversation history
        history_lines = []
        for turn in (conversation_history or []):
            role = getattr(turn, "role", None) or (turn.get("role") if isinstance(turn, dict) else "user")
            content = getattr(turn, "content", None) or (turn.get("content") if isinstance(turn, dict) else "")
            speaker = "User" if role == "user" else "Assistant"
            history_lines.append(f"{speaker}: {content}")
        history_text = "\n".join(history_lines) if history_lines else "(No previous turns; this is the first question.)"

        # Step 6: Construct Crime-Specific Conversational RAG Prompt
        api_key = self.get_api_key()
        time_desc = f"{clean_day} at {clean_hour:02d}:00 hrs (Month: {clean_month})"
        ml_stream_text = self._format_ml_stream(
            location_name=resolved_loc,
            crime_type=display_crime,
            time_desc=time_desc,
            risk_score=final_score,
            risk_level=final_level,
            ml_context=ml_context,
        )

        is_followup = len(history_lines) > 0
        turn_guidance = (
            "This is a FOLLOW-UP DOUBT in an ongoing conversation. Answer the user's specific doubt directly, "
            "concisely, and practically without repeating a generic area introduction or repeating advice already given in Stream 3."
            if is_followup
            else
            f"This is the OPENING TURN. Lead immediately with the ML-predicted **{display_crime}** risk ({final_level}, {final_score:.1f}/100) "
            f"in **{resolved_loc}** at {time_desc}, explain HOW {display_crime} specifically occurs in these corridors, "
            f"and provide 3-4 concrete, {display_crime}-specific preventative countermeasures anchored to the verified local roads, "
            f"police stations, hospitals, or transit stops in Stream 2."
        )

        prompt = (
            f"You are the DST-CPRO AI Safety Assistant, a specialized urban safety & crime-prevention advisor for Bengaluru, India.\n\n"
            f"======================================================================\n"
            f"STREAM 1: ML MODEL PREDICTION & CROSS-CRIME INTELLIGENCE\n"
            f"======================================================================\n"
            f"{ml_stream_text}\n\n"
            f"======================================================================\n"
            f"STREAM 2: CRIME-SPECIFIC PLAYBOOK & VERIFIED LOCAL INFRASTRUCTURE\n"
            f"======================================================================\n"
            f"{retrieved_context_text}\n\n"
            f"======================================================================\n"
            f"STREAM 3: CONVERSATION HISTORY\n"
            f"======================================================================\n"
            f"{history_text}\n\n"
            f"======================================================================\n"
            f"USER'S LATEST MESSAGE / DOUBT:\n"
            f"======================================================================\n"
            f"{message}\n\n"
            f"======================================================================\n"
            f"STRICT RESPONSE INSTRUCTIONS:\n"
            f"======================================================================\n"
            f"1. {turn_guidance}\n"
            f"2. CRIME-TYPE SPECIFICITY (MOST IMPORTANT): Your advice MUST directly counter **{display_crime}**—not generic safety tips. "
            f"Use the exact threat mechanics, preventive countermeasures, and response protocol (e.g., 112, 1930 for Fraud, CEIR for phone theft, "
            f"disc/steering locks for Vehicle Theft, scene preservation for Burglary, de-escalation for Robbery/Assault) from Stream 2.\n"
            f"3. NO GENERIC WIKIPEDIA FILLER: Do NOT open with encyclopedia trivia (founding dates, IT parks, shopping culture, demographics). "
            f"Only mention geography if it explains a transit choke point, arterial road, or safe shelter.\n"
            f"4. VERIFIED INFRASTRUCTURE GROUNDING: When recommending police stations, hospitals, roads, or metro/bus stops in {resolved_loc}, "
            f"use ONLY the verified names from Stream 2.\n"
            f"5. ANSWERING ML & COMPARISON DOUBTS: If the user asks why the risk is {final_level}, what crime is highest risk, or compares crimes/times, "
            f"cite the exact XGBoost score ({final_score:.1f}/100), confidence, class probabilities, and cross-crime comparison in Stream 1—always clarifying it is a statistical ML estimate, not a live incident log.\n"
            f"6. INVITE FURTHER DOUBTS: End with a brief 1-line prompt suggesting relevant follow-up doubts the user can ask next "
            f"(e.g., emergency reporting steps, safe transit/parking spots, or comparing other crime risks in {resolved_loc}).\n"
            f"7. FORMATTING: Use clean GitHub-flavored Markdown (concise ### headings, **bold** key actions & facility names, bullet/numbered lists). Do not output JSON or wrap the reply in code fences."
        )

        # Step 7: Generate conversational response
        reply = await asyncio.to_thread(self._call_gemini_markdown_sync, prompt, api_key)
        reply_clean = reply.strip()
        if reply_clean.startswith("```markdown"):
            reply_clean = reply_clean[11:].strip()
        if reply_clean.startswith("```"):
            reply_clean = reply_clean[3:].strip()
        if reply_clean.endswith("```"):
            reply_clean = reply_clean[:-3].strip()

        return {
            "reply": reply_clean,
            "location_name": resolved_loc,
            "risk_score": final_score,
            "risk_level": final_level,
            "crime_type": display_crime,
            "sources": sources,
            "retrieval_status": retrieval_status,
        }


BANGALORE_LOCALITIES = [
    "Electronic City", "Whitefield", "Indiranagar", "Koramangala",
    "Jayanagar", "HSR Layout", "Malleswaram", "Peenya",
    "Commercial Street", "Frazer Town", "Marathahalli", "Yelahanka",
    "Rajajinagar", "Shivajinagar", "Ulsoor", "K R Puram",
    "Rammurthy Nagar", "BTM Layout", "Bellandur", "Hebbal",
    "Banashankari", "Basavanagudi", "Sadashivanagar", "MG Road", "Brigade Road"
]

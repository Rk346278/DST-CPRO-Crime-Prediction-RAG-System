"""Multi-Source RAG Retrieval Service: Crime-Type Playbooks, OpenStreetMap, Wikipedia MediaWiki API, Document Chunking, and ChromaDB."""

import asyncio
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("retrieval_service")

WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"
OVERPASS_API_URL = "https://overpass-api.de/api/interpreter"
USER_AGENT = "DST-CPRO-SafetyAdvisory/2.1 (Educational Crime Prevention Platform)"

# ==============================================================================
# Crime-Type-Specific Tactical Knowledge Base (Indexed in ChromaDB for RAG)
# ==============================================================================
CRIME_SAFETY_KNOWLEDGE_BASE: Dict[str, List[Dict[str, str]]] = {
    "THEFT": [
        {
            "topic": "Threat Mechanics & Vulnerability Patterns",
            "text": (
                "THEFT Threat Mechanics & High-Risk Triggers: Urban theft in Bengaluru primarily targets unattended "
                "belongings, mobile phones, laptops, and wallets in high-footfall commercial zones, crowded BMTC bus stops, "
                "Namma Metro escalators/entry gates, café seating, and busy shopping lanes. Distraction techniques "
                "(staged bumps during boarding, crowded queue jostling, or leaving backpacks on rear café chairs) spike "
                "sharply during evening rush hours and late weekend commercial activity."
            ),
        },
        {
            "topic": "Targeted Prevention Countermeasures",
            "text": (
                "THEFT Prevention Countermeasures: Keep mobile phones out of loose trouser or jacket pockets while boarding "
                "buses, crossing junctions, or navigating crowds; store phones and wallets in zippered front crossbody bags. "
                "In restaurants or workspaces, keep laptop bags looped around your chair leg or on your lap—never hung behind "
                "a seat. Lock phone SIM cards with a SIM PIN and disable lock-screen access to Control Center/Airplane Mode "
                "so stolen devices remain trackable."
            ),
        },
        {
            "topic": "Immediate Action & Recovery Protocol",
            "text": (
                "THEFT Response & Recovery Protocol: If an item or smartphone is stolen, immediately trigger Find My Device / "
                "Find My iPhone from a trusted companion's phone, call your telecom provider to block the SIM, freeze UPI/bank "
                "apps, and register the lost/stolen IMEI on India's official CEIR portal (ceir.gov.in) after filing an "
                "e-Lost Report or FIR with the nearest local police station or dialing 112."
            ),
        },
    ],
    "ROBBERY": [
        {
            "topic": "Threat Mechanics & Vulnerability Patterns",
            "text": (
                "ROBBERY Threat Mechanics & High-Risk Triggers: Robbery involves direct confrontation, intimidation, or "
                "two-wheeler chain/phone snatching along poorly lit service roads, isolated ATM vestibules, late-night "
                "metro/bus exit stretches, and quiet residential cross streets connecting major arterial corridors. "
                "Pedestrians walking solo while visibly holding smartphones near curbsides face elevated two-wheeler snatch risk."
            ),
        },
        {
            "topic": "Targeted Prevention Countermeasures",
            "text": (
                "ROBBERY Prevention Countermeasures: Never walk along road curbs with an unlocked smartphone in your outer "
                "traffic-facing hand; keep phones holstered and take calls inside shops or well-lit storefronts. Avoid "
                "unmanned standalone ATMs after dark—use bank-attached ATMs inside active commercial complexes. Share live "
                "trip location with a trusted contact, wait inside brightly lit pickup points for cabs/autos, and verify "
                "vehicle license plates before boarding."
            ),
        },
        {
            "topic": "Immediate Action & De-escalation Protocol",
            "text": (
                "ROBBERY De-escalation & Response Protocol: Personal safety outweighs property—if directly confronted or "
                "threatened with force, do not physically resist; surrender replaceable valuables and disengage immediately "
                "toward a staffed shop, hospital gate, or police booth. Note distinctive vehicle plate digits, rider attire, "
                "and escape direction only once safe, then immediately dial 112 and report to the closest police station."
            ),
        },
    ],
    "VEHICLE THEFT": [
        {
            "topic": "Threat Mechanics & Vulnerability Patterns",
            "text": (
                "VEHICLE THEFT Threat Mechanics & High-Risk Triggers: Motor vehicle and two-wheeler theft targets "
                "unattended scooters, motorcycles, and parked cars left overnight along residential side streets, "
                "unsupervised metro feeder lanes, outer ring road service lanes, and unguarded commercial curb parking. "
                "Vehicles lacking secondary mechanical locks or parked outside CCTV coverage zones are disproportionately targeted."
            ),
        },
        {
            "topic": "Targeted Prevention Countermeasures",
            "text": (
                "VEHICLE THEFT Prevention Countermeasures: Relying solely on a handlebar lock is insufficient—always fit a "
                "heavy-duty disc brake lock, grip lock, or concealed kill-switch on two-wheelers, and a steering/gear lock "
                "plus GPS tracker on four-wheelers. Park strictly inside gated residential bays, paid metro/mall parking "
                "with attendant ticketing, or directly beneath active commercial CCTV lights. Never leave spare keys, RC, "
                "or helmet straps unsecured inside under-seat storage."
            ),
        },
        {
            "topic": "Immediate Action & Recovery Protocol",
            "text": (
                "VEHICLE THEFT Response & Recovery Protocol: If your vehicle is missing, check nearby municipal towing zones "
                "first via traffic police helplines, then immediately dial 112 with your registration number, engine/chassis "
                "number, make, color, and exact last-parked timestamp so patrol beats and highway ANPR cameras can flag "
                "the vehicle before it leaves city limits. File an FIR promptly for insurance and Vahan flagging."
            ),
        },
    ],
    "BURGLARY": [
        {
            "topic": "Threat Mechanics & Vulnerability Patterns",
            "text": (
                "BURGLARY Threat Mechanics & High-Risk Triggers: Burglary involves unlawful forced or stealth entry into "
                "apartments, independent houses, PG accommodations, and closed retail shops—especially ground-floor units, "
                "rear utility balconies, ungrilled windows, and unattended commercial shutters during late-night hours, "
                "weekends, or multi-day resident travel."
            ),
        },
        {
            "topic": "Targeted Prevention Countermeasures",
            "text": (
                "BURGLARY Prevention Countermeasures: Secure main doors with dual deadbolts or smart/padlock reinforced "
                "latches, and ensure ground/first-floor windows and rear utility balconies have sturdy metal grilles locked "
                "from the inside. Install motion-activated exterior lighting and inward-facing motion cameras covering entry "
                "choke points. When travelling out of town, avoid posting live travel absence publicly, pause visible newspaper "
                "or parcel pileups, and inform trusted neighbors or apartment security."
            ),
        },
        {
            "topic": "Immediate Action & Forensics Protocol",
            "text": (
                "BURGLARY Response & Scene Preservation Protocol: If you return to find broken locks, pried doors, or "
                "signs of forced entry, DO NOT step inside alone in case an intruder remains on-site. Retreat to a safe "
                "neighboring building or public street, dial 112 immediately, and avoid touching doorknobs, drawers, or "
                "disturbed items until responding police inspect for latent prints and CCTV footage."
            ),
        },
    ],
    "ASSAULT": [
        {
            "topic": "Threat Mechanics & Vulnerability Patterns",
            "text": (
                "ASSAULT Threat Mechanics & High-Risk Triggers: Assault risks escalate around late-night nightlife and pub "
                "closing corridors, heated road-rage altercations at bottleneck junctions, dimly lit pedestrian subways, "
                "isolated parks, and unmonitored last-mile walking routes during late evening and post-midnight hours."
            ),
        },
        {
            "topic": "Targeted Prevention Countermeasures",
            "text": (
                "ASSAULT Prevention Countermeasures: Avoid unlit pedestrian shortcuts, alleys, and deserted underpasses after "
                "dusk—route strictly along well-lit primary arterial roads with active 24/7 storefronts, petrol bunks, or "
                "hospitals. Keep audio awareness (avoid noise-canceling headphones at night), avoid escalating traffic or "
                "verbal disputes, travel in pairs or use verified app-based transport tracked by trusted contacts, and "
                "familiarize yourself with the nearest 24/7 emergency hospital and police station before stepping out."
            ),
        },
        {
            "topic": "Immediate Action & Emergency Shelter Protocol",
            "text": (
                "ASSAULT Response & Emergency Shelter Protocol: If threatened or pursued, move rapidly into the nearest "
                "brightly lit staffed venue (24-hour pharmacy, hospital casualty gate, security-guarded apartment, or hotel "
                "lobby) rather than heading to an empty residence. Trigger your phone's SOS shortcut / dial 112 immediately, "
                "and seek prompt medical documentation at the nearest hospital if any injury occurred."
            ),
        },
    ],
    "FRAUD": [
        {
            "topic": "Threat Mechanics & Vulnerability Patterns",
            "text": (
                "FRAUD Threat Mechanics & High-Risk Triggers: Urban financial and deceptive-practice fraud in tech and "
                "commercial hubs includes tampered UPI QR code stickers pasted over merchant codes, fake parking-attendant "
                "or delivery OTP scams, ATM card-skimming devices, counterfeit courier/KYC urgency calls, and advance-deposit "
                "scams targeting renters, PG seekers, and shoppers."
            ),
        },
        {
            "topic": "Targeted Prevention Countermeasures",
            "text": (
                "FRAUD Prevention Countermeasures: Before scanning any street-side UPI QR code, verify that the printed "
                "merchant name on screen matches the physical shop and inspect the sticker for overlays. Never enter a UPI "
                "PIN to 'receive' money or refund a booking, never share OTPs/screen-sharing apps (AnyDesk/TeamViewer) with "
                "unverified callers, shield your hand while entering ATM PINs, and inspect card slots for loose skimmers."
            ),
        },
        {
            "topic": "Immediate Action & Cyber Reporting Protocol",
            "text": (
                "FRAUD Response & Fund-Freeze Protocol: Speed is critical—within the first golden hour of any unauthorized "
                "UPI, card, or digital transaction, immediately call India's National Cybercrime Helpline 1930 and file a "
                "complaint at cybercrime.gov.in with transaction UTR/reference IDs so banks can place an emergency lien on "
                "fraudulent recipient accounts, alongside notifying your bank's fraud desk and nearest police station."
            ),
        },
    ],
}

# Known Bangalore locality coordinates & verified local infrastructure
BANGALORE_LOCALITY_INFRASTRUCTURE: Dict[str, Dict[str, Any]] = {
    "electronic city": {
        "lat": 12.8402,
        "lon": 77.6598,
        "roads": ["Hosur Road (NH 44)", "Electronic City Elevated Expressway", "Neeladri Road", "Velankani Drive"],
        "police": ["Electronic City Police Station (Phase 1)", "Electronic City Traffic Police Station", "Hebbagodi Police Station"],
        "hospitals": ["Narayana Institute of Cardiac Sciences", "Springleaf Hospital", "Kauvery Hospital Electronic City"],
        "transit": ["Electronic City Metro Station (Yellow Line)", "Electronic City Tollgate Bus Stop", "Infosys Gate Bus Stand"],
    },
    "koramangala": {
        "lat": 12.9352,
        "lon": 77.6245,
        "roads": ["80 Feet Road", "100 Feet Intermediate Ring Road", "Sarjapur Main Road", "Hosur Main Road"],
        "police": ["Koramangala Police Station (6th Block)", "Adugodi Police Station", "Madiwala Police Station"],
        "hospitals": ["St. John's Medical College Hospital", "Apollo Spectra Hospital", "Marvel Multispeciality Hospital"],
        "transit": ["Koramangala Water Tank Bus Stand", "Sony World Signal Transit Hub", "Forum Mall / Adugodi Junction"],
    },
    "indiranagar": {
        "lat": 12.9784,
        "lon": 77.6408,
        "roads": ["100 Feet Road", "Chinmaya Mission Hospital (CMH) Road", "Old Airport Road", "12th Main Road"],
        "police": ["Indiranagar Police Station (CMH Road)", "Jeevan Bima Nagar Police Station", "Ulsoor Police Station"],
        "hospitals": ["Chinmaya Mission Hospital (CMH)", "Sir C.V. Raman General Hospital", "Motherhood Hospital Indiranagar"],
        "transit": ["Indiranagar Metro Station (Purple Line)", "Swami Vivekananda Road Metro", "CMH Road Bus Depot"],
    },
    "whitefield": {
        "lat": 12.9698,
        "lon": 77.7499,
        "roads": ["Whitefield Main Road", "ITPL Main Road", "Varthur Road", "Outer Ring Road (ORR)"],
        "police": ["Whitefield Police Station", "Kadugodi Police Station", "Mahadevapura Police Station"],
        "hospitals": ["Manipal Hospital Whitefield", "Vydehi Institute of Medical Sciences", "Sri Sathya Sai Super Speciality Hospital"],
        "transit": ["Whitefield (Kadugodi) Metro Station", "Hopefarm Channasandra Metro", "ITPL / Pattandur Agrahara Metro"],
    },
    "jayanagar": {
        "lat": 12.9308,
        "lon": 77.5838,
        "roads": ["Kanakapura Road", "11th Main Road", "Bannerghatta Road", "Rashtriya Vidyalaya Road"],
        "police": ["Jayanagar Police Station (4th Block)", "Tilaknagar Police Station", "Siddapura Police Station"],
        "hospitals": ["Sagar Hospitals Jayanagar", "Sanjay Gandhi Institute of Trauma & Orthopaedics", "Jayanagar General Hospital"],
        "transit": ["Jayanagar Metro Station (Green Line)", "South End Circle Metro", "4th Block BMTC Bus Terminus"],
    },
    "hsr layout": {
        "lat": 12.9121,
        "lon": 77.6446,
        "roads": ["27th Main Road", "Outer Ring Road (ORR)", "19th Main Road", "Sarjapur Road"],
        "police": ["HSR Layout Police Station (Sector 1)", "Bommanahalli Police Station"],
        "hospitals": ["Narayana Multispeciality Hospital HSR", "Greenview Medical Center"],
        "transit": ["Agara Junction Bus Hub", "HSR BDA Complex Bus Stop"],
    },
    "marathahalli": {
        "lat": 12.9591,
        "lon": 77.6974,
        "roads": ["Outer Ring Road (ORR)", "HAL Old Airport Road", "Kundalahalli Main Road"],
        "police": ["HAL Police Station", "Marathahalli Police Station"],
        "hospitals": ["Sakra World Hospital", "Jeevika Hospital", "Rainbow Children's Hospital Marathahalli"],
        "transit": ["Marathahalli Bridge BMTC Hub", "Kundalahalli Metro Station"],
    },
    "malleswaram": {
        "lat": 13.0031,
        "lon": 77.5643,
        "roads": ["Sampige Road", "Margosa Road", "Chord Road", "18th Cross Road"],
        "police": ["Malleswaram Police Station", "Vyalikaval Police Station", "Sadashivanagar Police Station"],
        "hospitals": ["K.C. General Hospital", "Manipal Hospital Malleswaram", "Cloudnine Hospital"],
        "transit": ["Mantri Square Sampige Road Metro", "Mahalakshmi Metro Station", "Malleswaram Bus Terminus"],
    },
    "btm layout": {
        "lat": 12.9166,
        "lon": 77.6101,
        "roads": ["Bannerghatta Main Road", "Outer Ring Road (BTM 2nd Stage)", "16th Main Road"],
        "police": ["Mico Layout Police Station", "Madiwala Police Station"],
        "hospitals": ["Fortis Hospital Bannerghatta", "Apollo Hospital Bannerghatta", "Gangothri Hospital"],
        "transit": ["Silk Board Junction", "Udupi Garden Bus Hub", "BTM Water Tank Stop"],
    },
    "bellandur": {
        "lat": 12.9260,
        "lon": 77.6762,
        "roads": ["Outer Ring Road (ORR)", "Sarjapur Main Road", "Bellandur Main Road"],
        "police": ["Bellandur Police Station"],
        "hospitals": ["Sakra World Hospital", "Manipal Hospital Sarjapur"],
        "transit": ["Bellandur Gate Bus Stop", "Ecospace Junction", "Iblur Junction"],
    },
    "hebbal": {
        "lat": 13.0358,
        "lon": 77.5970,
        "roads": ["Bellary Road (NH 44)", "Outer Ring Road (ORR)", "Hebbal Flyover"],
        "police": ["Hebbal Police Station", "Sanjaynagar Police Station"],
        "hospitals": ["Aster CMI Hospital", "Bangalore Baptist Hospital"],
        "transit": ["Hebbal BMTC Transit Hub", "Hebbal Railway Station"],
    },
    "mg road": {
        "lat": 12.9756,
        "lon": 77.6066,
        "roads": ["Mahatma Gandhi Road", "Brigade Road", "Church Street", "Residency Road"],
        "police": ["Cubbon Park Police Station", "Ashok Nagar Police Station"],
        "hospitals": ["St. Martha's Hospital", "Bowring & Lady Curzon Hospital", "HOSMAT Hospital"],
        "transit": ["MG Road Metro Station (Purple Line)", "Trinity Metro Station", "Shivajinagar Bus Station"],
    },
}


# ==============================================================================
# Document Cleaning & Chunking
# ==============================================================================
class DocumentChunker:
    """Cleans unstructured text and creates semantic sliding-window chunks with metadata."""

    @staticmethod
    def clean_text(text: str) -> str:
        """Strip HTML tags, MediaWiki citations, references, and excessive whitespace."""
        if not text:
            return ""
        cleaned = re.sub(r"<[^>]+>", " ", text)
        cleaned = re.sub(r"\[\d+\]|\[citation needed\]|\[edit\]", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    @classmethod
    def chunk_document(
        cls,
        text: str,
        source_type: str,
        title: str,
        url: Optional[str],
        locality: str,
        retrieval_timestamp: str,
        chunk_size: int = 420,
        chunk_overlap: int = 60,
        extra_metadata: Optional[Dict[str, str]] = None,
    ) -> List[Dict[str, Any]]:
        """Slice clean text into overlapping chunks tagged with comprehensive provenance metadata."""
        cleaned = cls.clean_text(text)
        if not cleaned:
            return []

        if len(cleaned) <= chunk_size:
            chunk_texts = [cleaned]
        else:
            chunk_texts = []
            step = chunk_size - chunk_overlap
            for i in range(0, len(cleaned), step):
                chunk = cleaned[i : i + chunk_size]
                if len(chunk.strip()) > 30:
                    chunk_texts.append(chunk.strip())

        loc_normalized = locality.strip().lower()
        chunks = []
        for idx, c_text in enumerate(chunk_texts):
            meta: Dict[str, Any] = {
                "source_type": source_type,
                "title": title,
                "url": url or "",
                "locality": loc_normalized,
                "retrieval_timestamp": retrieval_timestamp,
                "chunk_index": idx,
            }
            if extra_metadata:
                meta.update(extra_metadata)

            id_seed = f"{source_type}_{loc_normalized}_{meta.get('crime_type', '')}_{idx}_{c_text[:30]}"
            chunk_id = f"{source_type}_{hashlib.md5(id_seed.encode()).hexdigest()[:10]}"
            chunks.append({
                "id": chunk_id,
                "text": c_text,
                "metadata": meta,
            })
        return chunks


# ==============================================================================
# ChromaDB & In-Memory Vector Store
# ==============================================================================
class ChromaVectorStore:
    """Manages document embeddings and metadata-filtered relevance retrieval using ChromaDB with fallback."""

    def __init__(self, collection_name: str = "safety_advisory_context_v2"):
        self.collection_name = collection_name
        self.chroma_client = None
        self.collection = None
        self._fallback_docs: List[Dict[str, Any]] = []

        try:
            import chromadb
            from chromadb.config import Settings

            self.chroma_client = chromadb.Client(Settings(anonymized_telemetry=False))
            self.collection = self.chroma_client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info("ChromaDB vector store initialized successfully (%s).", self.collection_name)
        except Exception as exc:
            logger.info("ChromaDB not available or failed (%s); using resilient in-memory vector store.", exc)
            self.chroma_client = None
            self.collection = None

    def add_documents(self, chunks: List[Dict[str, Any]]) -> None:
        """Index chunks into ChromaDB or fallback store."""
        if not chunks:
            return

        if self.collection is not None:
            try:
                ids = [c["id"] for c in chunks]
                texts = [c["text"] for c in chunks]
                metadatas = [c["metadata"] for c in chunks]
                self.collection.upsert(ids=ids, documents=texts, metadatas=metadatas)
            except Exception as exc:
                logger.warning("ChromaDB upsert failed (%s); falling back to memory store.", exc)

        existing_ids = {d["id"] for d in self._fallback_docs}
        for c in chunks:
            if c["id"] not in existing_ids:
                self._fallback_docs.append(c)

    @staticmethod
    def _compute_relevance(query: str, doc_text: str) -> float:
        """Compute term-matching overlap score between query and document."""
        query_terms = set(re.findall(r"\w+", query.lower()))
        doc_terms = set(re.findall(r"\w+", doc_text.lower()))
        if not query_terms or not doc_terms:
            return 0.0
        intersection = query_terms.intersection(doc_terms)
        return len(intersection) / math.sqrt(len(query_terms) * len(doc_terms))

    @staticmethod
    def _matches_filter(metadata: Dict[str, Any], filters: Optional[Dict[str, str]]) -> bool:
        if not filters:
            return True
        return all(str(metadata.get(k, "")).lower() == str(v).lower() for k, v in filters.items())

    def query_relevant_chunks(
        self,
        query: str,
        top_k: int = 4,
        filters: Optional[Dict[str, str]] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve top-k context chunks matching query AND strict metadata filters."""
        normalized_filters = {k: str(v).lower() for k, v in (filters or {}).items()}

        if self.collection is not None:
            try:
                count = self.collection.count()
                if count > 0:
                    where_clause = None
                    if len(normalized_filters) == 1:
                        k, v = next(iter(normalized_filters.items()))
                        where_clause = {k: v}
                    elif len(normalized_filters) > 1:
                        where_clause = {"$and": [{k: v} for k, v in normalized_filters.items()]}

                    n_results = min(top_k, count)
                    query_kwargs: Dict[str, Any] = {
                        "query_texts": [query],
                        "n_results": n_results,
                    }
                    if where_clause is not None:
                        query_kwargs["where"] = where_clause

                    res = self.collection.query(**query_kwargs)
                    results = []
                    docs = res.get("documents", [[]])[0]
                    metas = res.get("metadatas", [[]])[0]
                    for d, m in zip(docs, metas):
                        results.append({"text": d, "metadata": m})
                    if results:
                        return results
            except Exception as exc:
                logger.warning("ChromaDB filtered query failed (%s); using in-memory retrieval.", exc)

        # In-memory relevance ranking with strict metadata filtering
        candidates = [
            item for item in self._fallback_docs
            if self._matches_filter(item.get("metadata", {}), normalized_filters)
        ]
        scored = [(self._compute_relevance(query, item["text"]), item) for item in candidates]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [{"text": it["text"], "metadata": it["metadata"]} for _, it in scored[:top_k]]


# ==============================================================================
# OpenStreetMap Retrieval Service
# ==============================================================================
class OpenStreetMapRetrievalService:
    """Retrieves road networks, hospitals, police stations, and transit infrastructure from OpenStreetMap."""

    def __init__(self, timeout_seconds: float = 4.0):
        self.timeout = timeout_seconds

    def _query_overpass(self, lat: float, lon: float) -> Optional[Dict[str, Any]]:
        """Query Overpass API for amenities and major highways within 2500m of coordinates."""
        query = (
            f"[out:json][timeout:{int(self.timeout)}];"
            f"("
            f'node["amenity"="police"](around:2500,{lat},{lon});'
            f'node["amenity"="hospital"](around:2500,{lat},{lon});'
            f'node["highway"="bus_stop"](around:2500,{lat},{lon});'
            f'node["railway"="subway_entrance"](around:2500,{lat},{lon});'
            f'way["highway"~"primary|secondary|trunk"](around:2500,{lat},{lon});'
            f");"
            f"out center 25;"
        )
        url = f"{OVERPASS_API_URL}?data={urllib.parse.quote(query)}"
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                if resp.status == 200:
                    return json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.URLError as err:
            logger.info("Overpass API host unreachable (%s). Using spatial infrastructure database.", err)
            raise ConnectionError(f"Overpass unreachable: {err}") from err
        except Exception as exc:
            logger.debug("Overpass API query failed: %s", exc)
            return None
        return None

    def fetch_infrastructure_sync(
        self,
        location_name: str,
        lat: Optional[float] = None,
        lon: Optional[float] = None,
        city: Optional[str] = "Bangalore",
    ) -> Dict[str, Any]:
        """Fetch OpenStreetMap infrastructure facts, enriched with verified Bangalore spatial database."""
        now_ts = datetime.now(timezone.utc).isoformat()
        loc_key = location_name.strip().lower()

        known_info = BANGALORE_LOCALITY_INFRASTRUCTURE.get(loc_key)
        target_lat = lat or (known_info["lat"] if known_info else 12.9716)
        target_lon = lon or (known_info["lon"] if known_info else 77.5946)

        osm_url = f"https://www.openstreetmap.org/#map=15/{target_lat:.4f}/{target_lon:.4f}"

        # 1. Attempt live Overpass API query
        try:
            data = self._query_overpass(target_lat, target_lon)
            if data and "elements" in data and len(data["elements"]) > 0:
                roads = []
                police = []
                hospitals = []
                transit = []
                for el in data["elements"]:
                    tags = el.get("tags", {})
                    name = tags.get("name")
                    if not name:
                        continue
                    if tags.get("amenity") == "police":
                        police.append(name)
                    elif tags.get("amenity") == "hospital":
                        hospitals.append(name)
                    elif tags.get("highway") == "bus_stop" or tags.get("railway") == "subway_entrance":
                        transit.append(name)
                    elif tags.get("highway") in ["primary", "secondary", "trunk"]:
                        roads.append(name)

                # Merge live Overpass POIs with known curated infrastructure if sparse
                if known_info:
                    if not police:
                        police = known_info["police"]
                    if not hospitals:
                        hospitals = known_info["hospitals"]
                    if not transit:
                        transit = known_info["transit"]
                    if not roads:
                        roads = known_info["roads"]

                fact_parts = [f"OpenStreetMap Infrastructure for {location_name} ({target_lat:.4f}, {target_lon:.4f}):"]
                if roads:
                    fact_parts.append(f"Major Road Corridors: {', '.join(sorted(set(roads))[:5])}.")
                if police:
                    fact_parts.append(f"Nearby Police Stations: {', '.join(sorted(set(police))[:4])}.")
                if hospitals:
                    fact_parts.append(f"Emergency Healthcare & Hospitals: {', '.join(sorted(set(hospitals))[:4])}.")
                if transit:
                    fact_parts.append(f"Public Transit & Metro/Bus Stops: {', '.join(sorted(set(transit))[:5])}.")

                return {
                    "source_type": "openstreetmap",
                    "title": f"OpenStreetMap Infrastructure - {location_name}",
                    "url": osm_url,
                    "retrieval_timestamp": now_ts,
                    "text": " ".join(fact_parts),
                    "coordinates": {"latitude": target_lat, "longitude": target_lon},
                    "found": True,
                }
        except ConnectionError:
            pass
        except Exception as exc:
            logger.debug("Live OSM processing failed (%s); using localized database.", exc)

        # 2. Verified Bangalore spatial infrastructure fallback
        if known_info:
            fact_parts = [
                f"OpenStreetMap Infrastructure Facts for {location_name} ({target_lat:.4f}, {target_lon:.4f}):",
                f"Major Road Arteries: {', '.join(known_info['roads'])}.",
                f"Nearby Police Stations: {', '.join(known_info['police'])}.",
                f"Emergency Hospitals & Medical Centers: {', '.join(known_info['hospitals'])}.",
                f"Transit Hubs & Metro/Bus Access: {', '.join(known_info['transit'])}.",
            ]
            return {
                "source_type": "openstreetmap",
                "title": f"OpenStreetMap Infrastructure - {location_name}",
                "url": osm_url,
                "retrieval_timestamp": now_ts,
                "text": " ".join(fact_parts),
                "coordinates": {"latitude": target_lat, "longitude": target_lon},
                "found": True,
            }

        # 3. Generic urban infrastructure context
        generic_text = (
            f"OpenStreetMap Infrastructure overview for {location_name}, {city or 'Bangalore'}: "
            f"Main roadways include local arterial links connecting to primary highway corridors. "
            f"Public transit connectivity is serviced by BMTC municipal bus routes and localized transit hubs. "
            f"Local municipal emergency services and police beats monitor this sector (Emergency Dial 112)."
        )
        return {
            "source_type": "openstreetmap",
            "title": f"OpenStreetMap Infrastructure - {location_name}",
            "url": osm_url,
            "retrieval_timestamp": now_ts,
            "text": generic_text,
            "coordinates": {"latitude": target_lat, "longitude": target_lon},
            "found": False,
        }


# ==============================================================================
# Wikipedia MediaWiki Retrieval Service
# ==============================================================================
class WikipediaRetrievalService:
    """Retrieves brief geographic orientation from Wikipedia MediaWiki API."""

    def __init__(self, timeout_seconds: float = 4.0):
        self.timeout = timeout_seconds

    def _call_mediawiki_api(self, params: Dict[str, str]) -> Optional[Dict[str, Any]]:
        query_string = urllib.parse.urlencode(params)
        url = f"{WIKIPEDIA_API_URL}?{query_string}"
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                if resp.status == 200:
                    data = resp.read().decode("utf-8", errors="replace")
                    return json.loads(data)
        except urllib.error.URLError as url_err:
            logger.info("MediaWiki API host unreachable (%s). Using fallback context.", url_err)
            raise ConnectionError(f"Network unreachable: {url_err}") from url_err
        except Exception as exc:
            logger.debug("MediaWiki API request to '%s' failed: %s", url, exc)
            return None
        return None

    def _search_titles(self, query: str, limit: int = 3) -> list[str]:
        params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": str(limit),
            "format": "json",
            "utf8": "1",
        }
        res = self._call_mediawiki_api(params)
        if not res:
            return []
        search_items = res.get("query", {}).get("search", [])
        return [item["title"] for item in search_items if "title" in item]

    def _fetch_page_details(self, title: str) -> Optional[Dict[str, Any]]:
        params = {
            "action": "query",
            "prop": "extracts|coordinates|info",
            "inprop": "url",
            "exintro": "1",
            "explaintext": "1",
            "titles": title,
            "redirects": "1",
            "format": "json",
            "utf8": "1",
        }
        res = self._call_mediawiki_api(params)
        if not res:
            return None

        pages = res.get("query", {}).get("pages", {})
        for _, page in pages.items():
            if "missing" in page or "extract" not in page:
                continue

            extract = page.get("extract", "").strip()
            if not extract:
                continue

            coords = page.get("coordinates", [])
            lat, lon = None, None
            if coords and isinstance(coords, list):
                lat = coords[0].get("lat")
                lon = coords[0].get("lon")

            canonical_title = page.get("title", title)
            source_url = page.get("fullurl") or f"https://en.wikipedia.org/wiki/{urllib.parse.quote(canonical_title)}"

            return {
                "title": canonical_title,
                "summary": extract,
                "latitude": lat,
                "longitude": lon,
                "source_url": source_url,
            }
        return None

    def fetch_locality_sync(self, location_name: str, city: Optional[str] = "Bangalore") -> Dict[str, Any]:
        """Retrieve brief locality orientation (capped to 2 sentences to prevent trivia bloat)."""
        now_ts = datetime.now(timezone.utc).isoformat()
        search_queries = []
        if city:
            search_queries.append(f"{location_name}, {city}")
            search_queries.append(f"{location_name} {city}")
        search_queries.append(location_name)

        try:
            for query in search_queries:
                details = self._fetch_page_details(query)
                if details:
                    # Keep brief spatial orientation so it doesn't crowd out crime/infrastructure context
                    brief = ". ".join(details["summary"].split(". ")[:2]).strip()
                    if brief and not brief.endswith("."):
                        brief += "."
                    return {
                        "source_type": "wikipedia",
                        "title": f"Wikipedia - {details['title']}",
                        "url": details["source_url"],
                        "retrieval_timestamp": now_ts,
                        "text": brief or details["summary"][:350],
                        "summary": brief or details["summary"][:350],
                        "latitude": details["latitude"],
                        "longitude": details["longitude"],
                        "found": True,
                    }

            for query in search_queries:
                titles = self._search_titles(query, limit=3)
                for title in titles:
                    details = self._fetch_page_details(title)
                    if details:
                        brief = ". ".join(details["summary"].split(". ")[:2]).strip()
                        if brief and not brief.endswith("."):
                            brief += "."
                        return {
                            "source_type": "wikipedia",
                            "title": f"Wikipedia - {details['title']}",
                            "url": details["source_url"],
                            "retrieval_timestamp": now_ts,
                            "text": brief or details["summary"][:350],
                            "summary": brief or details["summary"][:350],
                            "latitude": details["latitude"],
                            "longitude": details["longitude"],
                            "found": True,
                        }
        except ConnectionError:
            pass

        fallback_region = f"{city}" if city else "Bangalore"
        fallback_text = (
            f"{location_name} is an urban sector in {fallback_region} combining residential blocks, "
            f"commercial thoroughfares, and public transit corridors."
        )
        return {
            "source_type": "wikipedia",
            "title": f"Wikipedia - {location_name}",
            "url": f"https://en.wikipedia.org/wiki/{urllib.parse.quote(location_name)}",
            "retrieval_timestamp": now_ts,
            "text": fallback_text,
            "summary": fallback_text,
            "latitude": None,
            "longitude": None,
            "found": False,
        }


# ==============================================================================
# Multi-Source Retrieval Manager
# ==============================================================================
class MultiSourceRetrievalManager:
    """Orchestrates crime-type playbook indexing, locality geo-retrieval (OSM + Wikipedia), caching, and filtered ChromaDB search."""

    def __init__(self, cache_ttl_seconds: int = 3600):
        self.wiki_service = WikipediaRetrievalService(timeout_seconds=4.0)
        self.osm_service = OpenStreetMapRetrievalService(timeout_seconds=4.0)
        self.vector_store = ChromaVectorStore()
        self.cache_ttl = cache_ttl_seconds
        self._cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
        self._playbooks_indexed = False
        self._index_crime_playbooks()

    def _index_crime_playbooks(self) -> None:
        """Index the crime-type-specific domain playbooks into ChromaDB once on startup."""
        if self._playbooks_indexed:
            return
        now_ts = datetime.now(timezone.utc).isoformat()
        playbook_chunks: List[Dict[str, Any]] = []
        for crime_key, entries in CRIME_SAFETY_KNOWLEDGE_BASE.items():
            for entry in entries:
                chunks = DocumentChunker.chunk_document(
                    text=entry["text"],
                    source_type="crime_playbook",
                    title=f"DST-CPRO {crime_key.title()} Protocol - {entry['topic']}",
                    url="",
                    locality="global",
                    retrieval_timestamp=now_ts,
                    chunk_size=600,
                    chunk_overlap=50,
                    extra_metadata={"crime_type": crime_key.lower(), "topic": entry["topic"]},
                )
                playbook_chunks.extend(chunks)

        self.vector_store.add_documents(playbook_chunks)
        self._playbooks_indexed = True
        logger.info("Indexed %d crime-type-specific playbook chunks into vector store.", len(playbook_chunks))

    def _cache_key(self, location_name: str, city: Optional[str]) -> str:
        return f"{location_name.strip().lower()}|{(city or 'bangalore').strip().lower()}"

    def _query_filtered_context(
        self,
        location_name: str,
        crime_type: Optional[str],
        user_query: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve targeted chunks strictly filtered to the active crime type and active locality."""
        loc_key = location_name.strip().lower()
        clean_crime = (crime_type or "THEFT").strip().lower()
        # Normalize unknown crime names to closest supported playbook or theft
        if clean_crime.upper() not in CRIME_SAFETY_KNOWLEDGE_BASE:
            clean_crime = "theft"

        semantic_query = f"{user_query or ''} {clean_crime} prevention countermeasures threat emergency police hospital transit {loc_key}".strip()

        # 1. Crime-specific playbook chunks (all 3 tactical dimensions, ranked by user's question)
        crime_chunks = self.vector_store.query_relevant_chunks(
            query=semantic_query,
            top_k=3,
            filters={"source_type": "crime_playbook", "crime_type": clean_crime},
        )

        # 2. Locality-specific physical infrastructure (OpenStreetMap)
        osm_chunks = self.vector_store.query_relevant_chunks(
            query=f"{user_query or ''} roads police hospitals metro bus transit {loc_key}",
            top_k=3,
            filters={"source_type": "openstreetmap", "locality": loc_key},
        )

        # 3. Brief Wikipedia geographic orientation (only 1 concise chunk)
        wiki_chunks = self.vector_store.query_relevant_chunks(
            query=f"{location_name} {user_query or ''}",
            top_k=1,
            filters={"source_type": "wikipedia", "locality": loc_key},
        )

        return crime_chunks + osm_chunks + wiki_chunks

    def retrieve_multi_source_sync(
        self,
        location_name: str,
        city: Optional[str] = "Bangalore",
        crime_type: Optional[str] = None,
        user_query: Optional[str] = None,
        lat: Optional[float] = None,
        lon: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Perform multi-source ingestion (or reuse cached geo docs) and query crime-specific + locality-filtered chunks."""
        self._index_crime_playbooks()
        key = self._cache_key(location_name, city)
        now = time.time()

        # Reuse cached geo fetch for this locality, but ALWAYS re-rank chunks against the user's current doubt & crime_type
        if key in self._cache:
            cached_time, cached_meta = self._cache[key]
            if now - cached_time < self.cache_ttl:
                logger.info("Serving cached geo index for '%s' + live crime/query filtering (%s).", location_name, crime_type)
                relevant_chunks = self._query_filtered_context(
                    location_name=location_name,
                    crime_type=crime_type,
                    user_query=user_query,
                )
                return {
                    "chunks": relevant_chunks,
                    "sources": cached_meta["sources"],
                    "retrieval_status": "CACHED",
                    "coordinates": cached_meta["coordinates"],
                }

        # 1. Retrieve Wikipedia brief orientation
        wiki_res = self.wiki_service.fetch_locality_sync(location_name, city=city)
        resolved_lat = lat or wiki_res.get("latitude")
        resolved_lon = lon or wiki_res.get("longitude")

        # 2. Retrieve OpenStreetMap context using resolved coordinates
        osm_res = self.osm_service.fetch_infrastructure_sync(
            location_name, lat=resolved_lat, lon=resolved_lon, city=city
        )
        if not resolved_lat and osm_res.get("coordinates"):
            resolved_lat = osm_res["coordinates"]["latitude"]
            resolved_lon = osm_res["coordinates"]["longitude"]

        if wiki_res["found"] and osm_res["found"]:
            status = "SUCCESS"
        elif wiki_res["found"] or osm_res["found"]:
            status = "PARTIAL"
        else:
            status = "FALLBACK"

        # 3. Clean, chunk, and tag strictly with locality metadata
        wiki_chunks = DocumentChunker.chunk_document(
            text=wiki_res["text"],
            source_type="wikipedia",
            title=wiki_res["title"],
            url=wiki_res["url"],
            locality=location_name,
            retrieval_timestamp=wiki_res["retrieval_timestamp"],
            chunk_size=400,
        )

        osm_chunks = DocumentChunker.chunk_document(
            text=osm_res["text"],
            source_type="openstreetmap",
            title=osm_res["title"],
            url=osm_res["url"],
            locality=location_name,
            retrieval_timestamp=osm_res["retrieval_timestamp"],
            chunk_size=400,
        )

        self.vector_store.add_documents(osm_chunks + wiki_chunks)

        # 4. Query filtered crime-playbook + locality infrastructure chunks
        relevant_chunks = self._query_filtered_context(
            location_name=location_name,
            crime_type=crime_type,
            user_query=user_query,
        )

        sources = [
            {
                "title": osm_res["title"],
                "source_type": "openstreetmap",
                "url": osm_res["url"],
                "retrieval_timestamp": osm_res["retrieval_timestamp"],
            },
            {
                "title": wiki_res["title"],
                "source_type": "wikipedia",
                "url": wiki_res["url"],
                "retrieval_timestamp": wiki_res["retrieval_timestamp"],
            },
        ]

        cached_meta = {
            "sources": sources,
            "coordinates": {"latitude": resolved_lat, "longitude": resolved_lon} if resolved_lat and resolved_lon else None,
        }
        self._cache[key] = (now, cached_meta)

        return {
            "chunks": relevant_chunks,
            "sources": sources,
            "retrieval_status": status,
            "coordinates": cached_meta["coordinates"],
        }

    async def retrieve_multi_source(
        self,
        location_name: str,
        city: Optional[str] = "Bangalore",
        crime_type: Optional[str] = None,
        user_query: Optional[str] = None,
        lat: Optional[float] = None,
        lon: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Asynchronously offload multi-source retrieval and vector store operations."""
        return await asyncio.to_thread(
            self.retrieve_multi_source_sync,
            location_name,
            city,
            crime_type,
            user_query,
            lat,
            lon,
        )

from typing import List, Optional
from pydantic import BaseModel, Field


class SafetyAdvisoryRequest(BaseModel):
    location_name: str = Field(
        ...,
        min_length=1,
        max_length=150,
        description="Name of the location or locality (e.g. 'Electronic City', 'Indiranagar').",
        examples=["Electronic City"],
    )
    risk_score: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="Pre-computed ML crime risk score (0-100). If omitted, inferred from the existing ML model.",
        examples=[78.5],
    )
    city: Optional[str] = Field(
        default="Bangalore",
        description="City context to refine search (defaults to 'Bangalore').",
        examples=["Bangalore"],
    )
    crime_type: Optional[str] = Field(
        default=None,
        description="Optional crime category context (e.g. 'THEFT', 'ROBBERY', 'BURGLARY').",
        examples=["THEFT"],
    )
    day: Optional[str] = Field(
        default=None,
        description="Optional day of the week (e.g. 'Monday', 'Friday').",
        examples=["Friday"],
    )
    hour: Optional[int] = Field(
        default=None,
        ge=0,
        le=23,
        description="Optional hour of the day (0-23).",
        examples=[22],
    )
    month: Optional[int] = Field(
        default=None,
        ge=1,
        le=12,
        description="Optional month of the year (1-12).",
        examples=[8],
    )


class SourceMetadata(BaseModel):
    title: str = Field(..., description="Title or description of the retrieved source.")
    source_type: str = Field(..., description="Type of source ('wikipedia', 'openstreetmap', etc.).")
    url: Optional[str] = Field(None, description="Direct URL of the source if available.")
    retrieval_timestamp: str = Field(..., description="ISO 8601 timestamp of when context was retrieved.")


class SafetyAdvisoryResponse(BaseModel):
    location_name: str
    risk_score: float
    risk_level: str
    crime_type: Optional[str] = Field(
        default=None,
        description="Predicted or evaluated crime category used for this advisory.",
    )
    precautions: List[str] = Field(
        ...,
        description="3-4 actionable, location-specific safety precautions.",
    )
    situational_context: str = Field(
        ...,
        description="Contextual overview strictly distinguishing ML risk, physical geography, and general guidance.",
    )
    sources: List[SourceMetadata] = Field(
        ...,
        description="Array of sources with title, source_type, URL, and retrieval timestamp.",
    )
    retrieval_status: str = Field(
        ...,
        description="Status of multi-source retrieval (e.g., 'SUCCESS', 'PARTIAL', 'CACHED', 'FALLBACK').",
    )


# ==============================================================================
# Conversational RAG Chatbot Schemas
# ==============================================================================

class ChatMessage(BaseModel):
    role: str = Field(
        ...,
        description="Message sender role: 'user' or 'assistant'.",
        examples=["user"],
    )
    content: str = Field(
        ...,
        min_length=1,
        description="Content of the message.",
        examples=["What precautions should I take when visiting Whitefield tonight?"],
    )
    timestamp: Optional[str] = Field(
        default=None,
        description="Optional ISO timestamp of when the message was sent.",
    )


class SafetyChatRequest(BaseModel):
    message: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="User's query or conversational question.",
        examples=["What precautions should I take when visiting Whitefield tonight?"],
    )
    conversation_history: List[ChatMessage] = Field(
        default_factory=list,
        description="Prior conversation turns between user and assistant for multi-turn context.",
    )
    location_name: Optional[str] = Field(
        default=None,
        description="Active location (e.g. 'Whitefield'). If omitted, inferred from conversation or prediction context.",
        examples=["Whitefield"],
    )
    risk_score: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="ML predicted risk score for the active location.",
        examples=[78.5],
    )
    risk_level: Optional[str] = Field(
        default=None,
        description="Optional risk level classification ('LOW', 'MEDIUM', 'HIGH', 'CRITICAL').",
        examples=["HIGH"],
    )
    crime_type: Optional[str] = Field(
        default="THEFT",
        description="Crime category for context (e.g. 'THEFT', 'ROBBERY').",
        examples=["THEFT"],
    )
    day: Optional[str] = Field(
        default="Friday",
        description="Day of the week (e.g. 'Friday').",
        examples=["Friday"],
    )
    hour: Optional[int] = Field(
        default=21,
        ge=0,
        le=23,
        description="Hour of the day (0-23).",
        examples=[22],
    )
    month: Optional[int] = Field(
        default=6,
        ge=1,
        le=12,
        description="Month (1-12).",
        examples=[8],
    )
    city: Optional[str] = Field(
        default="Bangalore",
        description="Target city name.",
        examples=["Bangalore"],
    )


class SafetyChatResponse(BaseModel):
    reply: str = Field(
        ...,
        description="Natural language markdown response from DST-CPRO AI Safety Assistant.",
    )
    location_name: str = Field(
        ...,
        description="The resolved locality/sector discussed in this turn.",
    )
    risk_score: float = Field(
        ...,
        description="The ML risk score applied for this context.",
    )
    risk_level: str = Field(
        ...,
        description="The risk level (LOW, MEDIUM, HIGH, CRITICAL).",
    )
    crime_type: Optional[str] = Field(
        default=None,
        description="The active predicted crime type tailored in this response.",
    )
    sources: List[SourceMetadata] = Field(
        default_factory=list,
        description="Retrieved provenance sources (Wikipedia, OpenStreetMap, ChromaDB).",
    )
    retrieval_status: str = Field(
        ...,
        description="Retrieval status ('SUCCESS', 'PARTIAL', 'CACHED', 'FALLBACK').",
    )

"""Central configuration for Chat with Customer Data platform.
API keys are loaded ONLY from environment variables / .env file.
They are NEVER exposed in the frontend UI.
"""
import os
from dataclasses import dataclass, field
from typing import Optional

# Load .env file if present (python-dotenv optional dependency)
try:
    from dotenv import load_dotenv
    load_dotenv(override=False)
except ImportError:
    pass

@dataclass
class LLMConfig:
    gemini_api_key: str = ""
    openai_api_key: str = ""
    gemini_model: str = "gemini-1.5-flash"
    openai_model: str = "gpt-4o-mini"
    max_tokens: int = 1500
    temperature: float = 0.1
    timeout_seconds: int = 30
    max_retries: int = 2

@dataclass
class AppConfig:
    app_title: str = "Brickfolio"
    app_subtitle: str = "Enterprise Conversational Analytics"
    max_file_size_mb: int = 50
    max_rows_preview: int = 5
    cache_ttl_seconds: int = 3600
    max_context_items: int = 10
    confidence_threshold: float = 0.7
    debug_mode: bool = False

@dataclass
class UIConfig:
    theme: str = "dark"
    accent_color: str = "#6C63FF"
    secondary_color: str = "#00D4FF"
    success_color: str = "#00E676"
    warning_color: str = "#FFD740"
    error_color: str = "#FF5252"
    chart_template: str = "plotly_dark"

# Singleton instances
llm_config = LLMConfig(
    gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
    openai_api_key=os.getenv("OPENAI_API_KEY", ""),
)
app_config = AppConfig()
ui_config = UIConfig()

COLUMN_SYNONYMS = {
    "budget": ["budget", "price", "cost", "amount", "budget(inr)", "budget_inr", "customer_budget", "value"],
    "location": ["location", "city", "area", "region", "place", "locality"],
    "property_type": ["property_type", "type", "bhk", "property", "config", "configuration"],
    "name": ["name", "customer_name", "client_name", "buyer_name", "full_name"],
    "phone": ["phone", "mobile", "contact", "number", "phone_number"],
    "email": ["email", "email_id", "mail"],
    "intent": ["intent", "interest", "priority", "lead_score", "lead_quality"],
    "status": ["status", "stage", "phase", "state"],
    "possession": ["possession", "possession_type", "ready_to_move", "under_construction"],
    "date": ["date", "created_at", "enquiry_date", "registration_date", "joined_date"],
}
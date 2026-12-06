"""
LLM Service Module for AI Research Paper Intelligence Platform.

Provides a unified, provider-agnostic interface for calling Large Language Models
(Groq, Google Gemini, and OpenAI) configured strictly via environment variables.
"""

import os
import re
import time
from typing import Any, Dict, List, Optional
import requests
import groq
from google import genai

from utils.citations import normalize_citation_formatting

from config.settings import (
    LLM_PROVIDER,
    GROQ_API_KEY,
    GEMINI_API_KEY,
    OPENAI_API_KEY,
    GROQ_MODEL,
    GEMINI_MODEL,
    OPENAI_MODEL,
)


# -----------------------------------------------------------------------------
# Custom Exceptions
# -----------------------------------------------------------------------------
class LLMError(Exception):
    """Base exception for LLM generation failures."""
    pass


class APIKeyMissingError(LLMError):
    """Raised when the required API key for the active provider is not configured."""
    pass


class ProviderNotSupportedError(LLMError):
    """Raised when an unrecognized LLM provider is requested."""
    pass


class ModelNotFoundError(LLMError):
    """Raised when the specified model ID is not found or has been deprecated."""
    pass


class AuthenticationError(LLMError):
    """Raised when provider API authentication fails."""
    pass


class RateLimitError(LLMError):
    """Raised when provider API rate limit or quota has been reached."""
    pass


# -----------------------------------------------------------------------------
# LLM Service Core Class
# -----------------------------------------------------------------------------
class LLMService:
    """
    Modular Large Language Model client supporting Groq, Gemini, and OpenAI.
    Enforces deterministic output generation (temperature=0.0) for academic fidelity.
    """

    SUPPORTED_PROVIDERS = ("groq", "gemini", "openai")

    DEFAULT_MODELS = {
        "groq": GROQ_MODEL,
        "gemini": GEMINI_MODEL,
        "openai": OPENAI_MODEL,
    }

    def __init__(
        self,
        provider: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.0,
    ):
        """
        Initialize the LLM service.

        Args:
            provider (Optional[str]): LLM provider ('groq', 'gemini', or 'openai').
                                      Defaults to config.settings.LLM_PROVIDER.
            api_key (Optional[str]): API key for provider. Defaults to .env setting.
            model (Optional[str]): Target model identifier. Defaults to provider default.
            temperature (float): Generation temperature. Default: 0.0 (strictly deterministic).
        """
        raw_provider = provider if provider is not None else LLM_PROVIDER
        self.provider = raw_provider.strip().lower()

        if self.provider not in self.SUPPORTED_PROVIDERS:
            raise ProviderNotSupportedError(
                f"Unsupported LLM provider '{self.provider}'. "
                f"Supported providers are: {', '.join(self.SUPPORTED_PROVIDERS)}."
            )

        # Resolve API key
        if api_key is not None:
            self.api_key = api_key.strip()
        else:
            if self.provider == "groq":
                self.api_key = GROQ_API_KEY.strip()
            elif self.provider == "gemini":
                self.api_key = GEMINI_API_KEY.strip()
            elif self.provider == "openai":
                self.api_key = OPENAI_API_KEY.strip()
            else:
                self.api_key = ""

        # Resolve model name
        if model is not None:
            self.model = model.strip()
        elif self.provider == "groq":
            self.model = os.getenv("GROQ_MODEL", GROQ_MODEL).strip()
        else:
            self.model = self.DEFAULT_MODELS.get(self.provider, "default-model")

        self.temperature = float(temperature)

    def is_configured(self) -> bool:
        """
        Check if the active provider has a non-empty API key set.

        Returns:
            bool: True if an API key is present.
        """
        return bool(self.api_key and not self.api_key.startswith("your_"))

    def get_provider_info(self) -> Dict[str, Any]:
        """
        Return telemetry information about the active provider and model.

        Returns:
            Dict[str, Any]: Provider name, model, configuration status, and temperature.
        """
        return {
            "provider": self.provider,
            "model": self.model,
            "configured": self.is_configured(),
            "temperature": self.temperature,
        }

    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """
        Dispatch generation to the configured LLM provider backend.

        Args:
            prompt (str): The user query and context prompt.
            system_prompt (Optional[str]): Grounding instructions for the LLM.

        Returns:
            str: Generated text response.

        Raises:
            APIKeyMissingError: If the provider is not configured.
            LLMError: If the API call fails or encounters network/quota limits.
        """
        if not self.is_configured():
            raise APIKeyMissingError(
                f"API key for provider '{self.provider.upper()}' is not configured. "
                f"Please set {self.provider.upper()}_API_KEY in your .env file."
            )

        if not prompt or not prompt.strip():
            raise LLMError("Prompt text cannot be empty or whitespace.")

        if self.provider == "groq":
            return self._generate_groq(prompt, system_prompt)
        elif self.provider == "gemini":
            return self._generate_gemini(prompt, system_prompt)
        elif self.provider == "openai":
            return self._generate_openai(prompt, system_prompt)
        else:
            raise ProviderNotSupportedError(f"Handler for provider '{self.provider}' not found.")

    def _generate_groq(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Execute text generation via Groq API client with structured error handling and short 429 retry."""
        client = groq.Groq(api_key=self.api_key)
        messages: List[Dict[str, str]] = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        max_retries = 2
        for attempt in range(max_retries + 1):
            try:
                response = client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                )
                content = response.choices[0].message.content
                if not content:
                    return ""
                cleaned = normalize_citation_formatting(content.strip())
                # Replace literal HTML line-break tags that Streamlit's safe markdown renders as raw text
                cleaned = re.sub(r"<br\s*/?>", "; ", cleaned, flags=re.IGNORECASE)
                return cleaned
            except groq.NotFoundError as exc:
                raise ModelNotFoundError(
                    f"Groq model '{self.model}' not found or deprecated. "
                    f"Please verify or update GROQ_MODEL in your environment."
                ) from exc
            except groq.AuthenticationError as exc:
                raise AuthenticationError(
                    "Groq API authentication failed. Please check your GROQ_API_KEY configuration."
                ) from exc
            except groq.RateLimitError as exc:
                msg = str(exc)
                wait_match = re.search(r"try again in (\d+(?:\.\d+)?)s", msg, re.IGNORECASE)
                if wait_match and attempt < max_retries:
                    wait_secs = float(wait_match.group(1))
                    if 0.0 < wait_secs <= 30.0:
                        time.sleep(wait_secs + 0.5)
                        continue
                raise RateLimitError(
                    "Groq API rate limit or quota exceeded. Please wait a few seconds and try again."
                ) from exc
            except groq.APIStatusError as exc:
                raise LLMError(f"Groq API returned HTTP {exc.status_code}: {exc.message}") from exc
            except groq.APIConnectionError as exc:
                raise LLMError(f"Groq API connection error: {exc}") from exc
            except Exception as exc:
                raise LLMError(f"Groq API generation failed: {exc}") from exc

    def _generate_gemini(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Execute text generation via Google GenAI SDK."""
        try:
            client = genai.Client(api_key=self.api_key)
            config: Dict[str, Any] = {}

            if system_prompt:
                config["system_instruction"] = system_prompt
            config["temperature"] = self.temperature

            response = client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=config if config else None,
            )
            return response.text.strip() if response.text else ""
        except Exception as exc:
            raise LLMError(f"Gemini API generation failed: {exc}") from exc

    def _generate_openai(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Execute text generation via OpenAI-compatible REST endpoint."""
        try:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }
            messages: List[Dict[str, str]] = []

            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})

            payload = {
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
            }

            resp = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=60,
            )

            if resp.status_code != 200:
                raise LLMError(f"OpenAI API returned status {resp.status_code}: {resp.text}")

            data = resp.json()
            content = data["choices"][0]["message"]["content"]
            return content.strip() if content else ""
        except Exception as exc:
            raise LLMError(f"OpenAI API generation failed: {exc}") from exc

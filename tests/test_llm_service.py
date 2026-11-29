"""
Unit Tests for Phase 7: LLM Service Integration.
Tests provider resolution, API key validation, telemetry, prompt validation,
and mocked text generation for Groq, Google Gemini, and OpenAI backends.
"""

import pytest
from unittest.mock import MagicMock, patch

from src.llm_service import (
    LLMService,
    LLMError,
    APIKeyMissingError,
    ProviderNotSupportedError,
    ModelNotFoundError,
    AuthenticationError,
    RateLimitError,
)


# -----------------------------------------------------------------------------
# 1. Provider Resolution & Validation Tests
# -----------------------------------------------------------------------------
def test_supported_providers_initialization():
    """Ensure service initializes correctly for all supported providers."""
    for provider in ("groq", "gemini", "openai"):
        service = LLMService(provider=provider, api_key="dummy_key_123")
        assert service.provider == provider
        assert service.api_key == "dummy_key_123"
        assert service.temperature == 0.0
        assert service.is_configured() is True


def test_provider_case_insensitivity():
    """Ensure provider name is normalized to lowercase and whitespace stripped."""
    service = LLMService(provider="  GrOq  ", api_key="dummy_key_123")
    assert service.provider == "groq"


def test_unsupported_provider_raises_error():
    """Ensure unsupported provider raises ProviderNotSupportedError."""
    with pytest.raises(ProviderNotSupportedError, match="Unsupported LLM provider"):
        LLMService(provider="unsupported_provider", api_key="dummy_key_123")


def test_custom_model_and_temperature():
    """Verify custom model identifier and temperature can be set."""
    service = LLMService(
        provider="groq",
        api_key="dummy_key_123",
        model="llama-3.1-8b-instant",
        temperature=0.2,
    )
    assert service.model == "llama-3.1-8b-instant"
    assert service.temperature == 0.2


# -----------------------------------------------------------------------------
# 2. API Key Configuration & Telemetry Tests
# -----------------------------------------------------------------------------
def test_is_configured_with_valid_key():
    """Ensure is_configured returns True for valid non-placeholder keys."""
    service = LLMService(provider="groq", api_key="gsk_actual_api_key_test")
    assert service.is_configured() is True


def test_is_configured_with_empty_or_placeholder_key():
    """Ensure is_configured returns False for empty or template placeholder keys."""
    service_empty = LLMService(provider="groq", api_key="")
    assert service_empty.is_configured() is False

    service_placeholder = LLMService(provider="gemini", api_key="your_gemini_api_key_here")
    assert service_placeholder.is_configured() is False


def test_get_provider_info_telemetry():
    """Ensure telemetry dictionary returns expected keys and values."""
    service = LLMService(provider="groq", api_key="test_key", model="openai/gpt-oss-120b")
    info = service.get_provider_info()

    assert info["provider"] == "groq"
    assert info["model"] == "openai/gpt-oss-120b"
    assert info["configured"] is True
    assert info["temperature"] == 0.0


def test_missing_api_key_raises_error_on_generate():
    """Ensure calling generate without an API key raises APIKeyMissingError."""
    service = LLMService(provider="groq", api_key="")
    with pytest.raises(APIKeyMissingError, match="API key for provider 'GROQ' is not configured"):
        service.generate(prompt="What is self-attention?")


def test_empty_prompt_raises_error():
    """Ensure empty or whitespace prompt raises LLMError."""
    service = LLMService(provider="groq", api_key="valid_key")
    with pytest.raises(LLMError, match="cannot be empty"):
        service.generate(prompt="")
    with pytest.raises(LLMError, match="cannot be empty"):
        service.generate(prompt="   \n  ")


# -----------------------------------------------------------------------------
# 3. Mocked Groq Generation Tests
# -----------------------------------------------------------------------------
@patch("groq.Groq")
def test_groq_generation_success(mock_groq_class):
    """Test successful generation using mocked Groq client."""
    mock_client = MagicMock()
    mock_groq_class.return_value = mock_client

    mock_choice = MagicMock()
    mock_choice.message.content = "  The Transformer relies on scaled dot-product attention.  "
    mock_response = MagicMock(choices=[mock_choice])
    mock_client.chat.completions.create.return_value = mock_response

    service = LLMService(provider="groq", api_key="gsk_mock_key", model="openai/gpt-oss-120b")
    result = service.generate(
        prompt="Explain attention mechanism.",
        system_prompt="Answer based only on context.",
    )

    assert result == "The Transformer relies on scaled dot-product attention."
    mock_groq_class.assert_called_once_with(api_key="gsk_mock_key")
    mock_client.chat.completions.create.assert_called_once_with(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "system", "content": "Answer based only on context."},
            {"role": "user", "content": "Explain attention mechanism."},
        ],
        temperature=0.0,
    )


@patch("groq.Groq")
def test_groq_generation_model_not_found_raises_error(mock_groq_class):
    """Test Groq NotFoundError is converted into ModelNotFoundError."""
    import groq
    mock_client = MagicMock()
    mock_groq_class.return_value = mock_client
    mock_response = MagicMock()
    mock_response.status_code = 404
    mock_client.chat.completions.create.side_effect = groq.NotFoundError(
        message="model_not_found: llama-3.3-70b-versatile",
        response=mock_response,
        body={"error": {"message": "model_not_found"}},
    )

    service = LLMService(provider="groq", api_key="gsk_mock_key", model="llama-3.3-70b-versatile")
    with pytest.raises(ModelNotFoundError, match="not found or deprecated"):
        service.generate(prompt="What is self-attention?")


@patch("groq.Groq")
def test_groq_generation_authentication_failure(mock_groq_class):
    """Test Groq AuthenticationError is converted into AuthenticationError."""
    import groq
    mock_client = MagicMock()
    mock_groq_class.return_value = mock_client
    mock_response = MagicMock()
    mock_response.status_code = 401
    mock_client.chat.completions.create.side_effect = groq.AuthenticationError(
        message="Invalid API Key",
        response=mock_response,
        body={"error": {"message": "Invalid API Key"}},
    )

    service = LLMService(provider="groq", api_key="gsk_invalid_key")
    with pytest.raises(AuthenticationError, match="authentication failed"):
        service.generate(prompt="What is self-attention?")


@patch("groq.Groq")
def test_groq_generation_rate_limit(mock_groq_class):
    """Test Groq RateLimitError is converted into RateLimitError."""
    import groq
    mock_client = MagicMock()
    mock_groq_class.return_value = mock_client
    mock_response = MagicMock()
    mock_response.status_code = 429
    mock_client.chat.completions.create.side_effect = groq.RateLimitError(
        message="Rate limit reached",
        response=mock_response,
        body={"error": {"message": "Rate limit reached"}},
    )

    service = LLMService(provider="groq", api_key="gsk_mock_key")
    with pytest.raises(RateLimitError, match="rate limit or quota exceeded"):
        service.generate(prompt="What is self-attention?")


def test_groq_default_model_and_env_override(monkeypatch):
    """Ensure GROQ_MODEL environment variable dynamically configures the default model."""
    monkeypatch.setenv("GROQ_MODEL", "custom/groq-model-v1")
    service = LLMService(provider="groq", api_key="gsk_test")
    assert service.model == "custom/groq-model-v1"


@patch("groq.Groq")
def test_groq_generation_api_failure(mock_groq_class):
    """Test Groq client exception is properly converted into LLMError."""
    mock_client = MagicMock()
    mock_groq_class.return_value = mock_client
    mock_client.chat.completions.create.side_effect = RuntimeError("Rate limit exceeded")

    service = LLMService(provider="groq", api_key="gsk_mock_key")
    with pytest.raises(LLMError, match="Groq API generation failed"):
        service.generate(prompt="What is self-attention?")


# -----------------------------------------------------------------------------
# 4. Mocked Google Gemini Generation Tests
# -----------------------------------------------------------------------------
@patch("google.genai.Client")
def test_gemini_generation_success(mock_genai_client_class):
    """Test successful generation using mocked Google GenAI client."""
    mock_client = MagicMock()
    mock_genai_client_class.return_value = mock_client

    mock_response = MagicMock()
    mock_response.text = "  Multi-head attention allows the model to jointly attend to information.  "
    mock_client.models.generate_content.return_value = mock_response

    service = LLMService(provider="gemini", api_key="mock_gemini_key", model="gemini-2.0-flash")
    result = service.generate(
        prompt="Explain multi-head attention.",
        system_prompt="Scientific assistant.",
    )

    assert result == "Multi-head attention allows the model to jointly attend to information."
    mock_genai_client_class.assert_called_once_with(api_key="mock_gemini_key")
    mock_client.models.generate_content.assert_called_once_with(
        model="gemini-2.0-flash",
        contents="Explain multi-head attention.",
        config={"system_instruction": "Scientific assistant.", "temperature": 0.0},
    )


@patch("google.genai.Client")
def test_gemini_generation_api_failure(mock_genai_client_class):
    """Test Gemini client exception is properly converted into LLMError."""
    mock_client = MagicMock()
    mock_genai_client_class.return_value = mock_client
    mock_client.models.generate_content.side_effect = Exception("Quota exhausted")

    service = LLMService(provider="gemini", api_key="mock_gemini_key")
    with pytest.raises(LLMError, match="Gemini API generation failed"):
        service.generate(prompt="What is self-attention?")


# -----------------------------------------------------------------------------
# 5. Mocked OpenAI Generation Tests
# -----------------------------------------------------------------------------
@patch("requests.post")
def test_openai_generation_success(mock_requests_post):
    """Test successful generation using mocked OpenAI REST endpoint."""
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "choices": [
            {"message": {"content": "  Positional encodings provide sequence order.  "}}
        ]
    }
    mock_requests_post.return_value = mock_response

    service = LLMService(provider="openai", api_key="sk-mock-openai-key", model="gpt-4o-mini")
    result = service.generate(
        prompt="Why are positional encodings needed?",
        system_prompt="Strict academic grounding.",
    )

    assert result == "Positional encodings provide sequence order."
    mock_requests_post.assert_called_once()
    args, kwargs = mock_requests_post.call_args
    assert args[0] == "https://api.openai.com/v1/chat/completions"
    assert kwargs["headers"]["Authorization"] == "Bearer sk-mock-openai-key"
    assert kwargs["json"]["model"] == "gpt-4o-mini"
    assert kwargs["json"]["temperature"] == 0.0
    assert len(kwargs["json"]["messages"]) == 2


@patch("requests.post")
def test_openai_generation_http_error(mock_requests_post):
    """Test OpenAI non-200 status code raises LLMError."""
    mock_response = MagicMock()
    mock_response.status_code = 401
    mock_response.text = '{"error": {"message": "Invalid API Key"}}'
    mock_requests_post.return_value = mock_response

    service = LLMService(provider="openai", api_key="invalid_key")
    with pytest.raises(LLMError, match="OpenAI API returned status 401"):
        service.generate(prompt="Explain attention mechanism.")

"""
Model Gateway Factory for ZEYN_AI.
Centralized provider abstraction allowing seamless switching between:
- NVIDIA NIM (GLM-5.3)
- Google Gemini (Gemini 2.5 Flash / OpenRouter)
- Deterministic Replay / Mock Engine
"""

import os
from typing import Optional
from dotenv import load_dotenv

from src.zeyn.gateway.base import BaseModelGateway
from src.zeyn.gateway.gemini import GeminiGateway
from src.zeyn.gateway.nvidia import NvidiaGateway
from src.zeyn.gateway.groq import GroqGateway
from src.zeyn.gateway.mistral import MistralGateway

load_dotenv()


class ModelGatewayFactory:
    """
    Factory creating ModelGateway instances based on configuration or explicit request.
    Decouples callers from specific provider SDKs.
    """

    @staticmethod
    def create_gateway(
        provider: Optional[str] = None,
        model_name: Optional[str] = None,
        api_key: Optional[str] = None,
        mock_mode: bool = False,
        **kwargs
    ) -> BaseModelGateway:
        """
        Creates and returns a configured BaseModelGateway adapter.
        """
        target_provider = (provider or os.getenv("ZEYN_MODEL_PROVIDER", "nvidia")).lower().strip()

        if target_provider in ["mistral", "mistral-ai", "codestral"]:
            return MistralGateway(
                api_key=api_key,
                model_name=model_name or os.getenv("MISTRAL_MODEL_NAME") or "codestral-latest",
                mock_mode=mock_mode,
                **kwargs
            )
        elif target_provider in ["groq", "groq-api"]:
            return GroqGateway(
                api_key=api_key,
                model_name=model_name or os.getenv("ZEYN_MODEL_NAME", "openai/gpt-oss-120b"),
                mock_mode=mock_mode,
                **kwargs
            )
        elif target_provider in ["nvidia", "glm", "glm-5.3", "nim"]:
            return NvidiaGateway(
                api_key=api_key,
                model_name=model_name or os.getenv("NVIDIA_MODEL_NAME") or os.getenv("ZEYN_MODEL_NAME", "nvidia/nemotron-3-ultra-550b-a55b"),
                mock_mode=mock_mode,
                **kwargs
            )
        elif target_provider in ["gemini", "google", "openrouter"]:
            return GeminiGateway(
                api_key=api_key,
                model_name=model_name or os.getenv("ZEYN_MODEL_NAME", "gemini-2.5-flash"),
                mock_mode=mock_mode,
                **kwargs
            )
        elif target_provider in ["mock", "replay", "deterministic"]:
            # Default to NvidiaGateway in mock mode (which implements standard replay state machine)
            return NvidiaGateway(mock_mode=True, **kwargs)
        else:
            # Fallback to nvidia gateway
            return NvidiaGateway(
                api_key=api_key,
                model_name=model_name or "z-ai/glm-5.3",
                mock_mode=mock_mode,
                **kwargs
            )


def get_gateway(
    provider: Optional[str] = None,
    mock_mode: bool = False,
    **kwargs
) -> BaseModelGateway:
    """Convenience accessor to get the configured default ModelGateway."""
    return ModelGatewayFactory.create_gateway(provider=provider, mock_mode=mock_mode, **kwargs)

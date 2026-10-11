"""
ZEYN_AI Model Gateway Package.
Provides centralized abstractions for LLM providers (NVIDIA NIM GLM-5.3, Gemini, Mock).
"""

from src.zeyn.gateway.base import BaseModelGateway, ProposedAction
from src.zeyn.gateway.gemini import GeminiGateway
from src.zeyn.gateway.nvidia import NvidiaGateway
from src.zeyn.gateway.factory import ModelGatewayFactory, get_gateway

__all__ = [
    "BaseModelGateway",
    "ProposedAction",
    "GeminiGateway",
    "NvidiaGateway",
    "ModelGatewayFactory",
    "get_gateway",
]

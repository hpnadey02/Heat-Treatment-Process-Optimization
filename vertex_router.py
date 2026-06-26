from __future__ import annotations

from typing import Any

from config import CONFIG
from credentials_manager import CREDENTIALS_MANAGER, CredentialState
from error_handler import HEALTH


class VertexAIRouter:
    def __init__(self) -> None:
        self.state: CredentialState = CREDENTIALS_MANAGER.load()

    def available(self) -> bool:
        return CONFIG.use_vertex_ai and self.state.loaded

    def generate(self, prompt: str, system: str = "", temperature: float = 0.2) -> str:
        if not self.available():
            raise RuntimeError("Vertex AI credentials are not available")
        try:
            import vertexai  # type: ignore
            from vertexai.generative_models import GenerationConfig, GenerativeModel  # type: ignore

            vertexai.init(project=self.state.project_id, location=CONFIG.google_location, credentials=self.state.credentials)
            for model_name in (CONFIG.vertex_primary_model, CONFIG.vertex_fallback_model):
                try:
                    model = GenerativeModel(model_name, system_instruction=system or None)
                    response = model.generate_content(prompt, generation_config=GenerationConfig(temperature=temperature))
                    text = getattr(response, "text", "") or ""
                    if text.strip():
                        return text.strip()
                except Exception as exc:
                    HEALTH.record("vertex_ai", "warn", f"{model_name} failed: {exc}", "Falling back to the next Gemini or LLM provider.")
            raise RuntimeError("Vertex AI models returned no text")
        except Exception as exc:
            HEALTH.error("vertex_ai", exc)
            raise

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not self.available():
            raise RuntimeError("Vertex AI credentials are not available")
        try:
            import vertexai  # type: ignore
            from vertexai.language_models import TextEmbeddingModel  # type: ignore

            vertexai.init(project=self.state.project_id, location=CONFIG.google_location, credentials=self.state.credentials)
            model = TextEmbeddingModel.from_pretrained("text-embedding-005")
            embeddings = model.get_embeddings(texts)
            return [list(item.values) for item in embeddings]
        except Exception as exc:
            HEALTH.error("vertex_embeddings", exc)
            raise


VERTEX_ROUTER = VertexAIRouter()


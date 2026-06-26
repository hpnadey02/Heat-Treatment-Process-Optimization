from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import CONFIG, secret
from error_handler import HEALTH
from retriever import RetrievalResult
from vertex_router import VERTEX_ROUTER


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    grounded: bool


class LLMRouter:
    def providers(self) -> list[str]:
        ordered: list[str] = []
        if CONFIG.use_vertex_ai and VERTEX_ROUTER.available():
            ordered.append("vertex")
        for provider in (CONFIG.llm_provider, "groq", "gemini", "huggingface_api", "local"):
            if provider not in ordered:
                ordered.append(provider)
        return ordered

    def generate(self, prompt: str, system: str = "", citations: list[dict[str, Any]] | None = None) -> LLMResponse:
        errors: list[str] = []
        for provider in self.providers():
            try:
                if provider == "vertex":
                    text = VERTEX_ROUTER.generate(prompt, system=system)
                    return LLMResponse(text, "vertex", f"{CONFIG.vertex_primary_model}/{CONFIG.vertex_fallback_model}", True)
                if provider == "groq":
                    text = self._groq(prompt, system)
                    return LLMResponse(text, "groq", CONFIG.groq_model, True)
                if provider == "gemini":
                    text = self._gemini(prompt, system)
                    return LLMResponse(text, "gemini", CONFIG.gemini_model, True)
                if provider == "huggingface_api":
                    text = self._hf(prompt, system)
                    return LLMResponse(text, "huggingface_api", CONFIG.hf_model, True)
                if provider == "local":
                    text = self._local(prompt, system)
                    return LLMResponse(text, "local", CONFIG.local_model_path, True)
            except Exception as exc:
                errors.append(f"{provider}: {exc}")
                HEALTH.record("llm_router", "warn", f"{provider} failed: {exc}", "Trying the next configured LLM provider.")
        return LLMResponse(self._deterministic_explanation(prompt, citations or [], errors), "local_fallback", "rule_based_metallurgy_reasoner", bool(citations))

    def explain_decision(self, decision: dict[str, Any], retrievals: list[RetrievalResult]) -> LLMResponse:
        citations = [
            {
                "document": item.metadata.get("document_name", ""),
                "page": item.metadata.get("page", ""),
                "chunk_id": item.chunk_id,
                "retrieval_score": round(item.score, 4),
            }
            for item in retrievals
        ]
        context = "\n\n".join(
            f"Source: {r.metadata.get('document_name')} page {r.metadata.get('page')} chunk {r.chunk_id} score {r.score:.3f}\n{r.text[:1800]}"
            for r in retrievals
        )
        prompt = (
            "Create an operator-ready heat-treatment optimization explanation.\n"
            "Explain why the schedule was chosen, expected phase transformations, risk controls, energy impact, and cite the retrieved sources.\n\n"
            f"Decision JSON:\n{decision}\n\nRetrieved metallurgy context:\n{context}"
        )
        system = "You are a metallurgical process AI. Be concise, scientific, and cite sources by document, page, chunk id, and score."
        return self.generate(prompt, system=system, citations=citations)

    def _groq(self, prompt: str, system: str) -> str:
        api_key = secret("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is empty")
        try:
            from groq import Groq  # type: ignore

            client = Groq(api_key=api_key)
            response = client.chat.completions.create(
                model=CONFIG.groq_model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                temperature=0.2,
            )
            return response.choices[0].message.content or ""
        except Exception:
            import requests  # type: ignore

            response = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={"model": CONFIG.groq_model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}], "temperature": 0.2},
                timeout=60,
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"]

    def _gemini(self, prompt: str, system: str) -> str:
        api_key = secret("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is empty")
        import google.generativeai as genai  # type: ignore

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(CONFIG.gemini_model, system_instruction=system or None)
        response = model.generate_content(prompt)
        return getattr(response, "text", "") or ""

    def _hf(self, prompt: str, system: str) -> str:
        token = secret("HF_API_TOKEN")
        if not token:
            raise RuntimeError("HF_API_TOKEN is empty")
        import requests  # type: ignore

        response = requests.post(
            f"https://api-inference.huggingface.co/models/{CONFIG.hf_model}",
            headers={"Authorization": f"Bearer {token}"},
            json={"inputs": f"{system}\n\n{prompt}", "parameters": {"max_new_tokens": 700, "temperature": 0.2}},
            timeout=90,
        )
        response.raise_for_status()
        data = response.json()
        if isinstance(data, list) and data:
            return data[0].get("generated_text", "")
        return str(data)

    def _local(self, prompt: str, system: str) -> str:
        try:
            from transformers import pipeline  # type: ignore

            generator = pipeline("text-generation", model=CONFIG.local_model_path, device_map="auto")
            output = generator(f"{system}\n\n{prompt}", max_new_tokens=700, do_sample=False)
            return output[0]["generated_text"]
        except Exception as exc:
            raise RuntimeError(f"Local model unavailable: {exc}") from exc

    def _deterministic_explanation(self, prompt: str, citations: list[dict[str, Any]], errors: list[str]) -> str:
        citation_lines = "\n".join(
            f"- {c.get('document', 'unknown')} page {c.get('page', '')}, chunk {c.get('chunk_id', '')}, score {c.get('retrieval_score', '')}"
            for c in citations[:8]
        )
        return (
            "The optimized cycle balances austenitizing temperature, soak time, and cooling severity to increase martensite/bainite formation while limiting energy and residual stress. "
            "The digital twin and hardness model should be reviewed against plant SOP limits before release. "
            "The RL policy is advisory only; operator approval is required before any process change.\n\n"
            "Metallurgy rationale: sufficient austenitizing and soak promote carbon diffusion and phase homogenization; faster cooling raises hardness through martensitic transformation; tempering controls brittleness and residual stress.\n\n"
            f"Retrieved source citations:\n{citation_lines or '- No indexed source was available; index ASM/SOP documents for grounded citations.'}\n\n"
            f"LLM provider fallback notes: {'; '.join(errors[-4:]) if errors else 'rule-based response used'}"
        )


LLM_ROUTER = LLMRouter()


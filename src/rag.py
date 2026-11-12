"""Guardrails, contexto e resposta fundamentada nas evidências."""

from __future__ import annotations

import os

import requests

from src.retrieval import SearchResult

NO_EVIDENCE = "Não encontrei avaliações suficientes na base para responder essa pergunta com segurança."


def has_sufficient_evidence(results: list[SearchResult], threshold: float = 0.08) -> bool:
    return bool(results) and results[0].score >= threshold


def build_context(results: list[SearchResult]) -> str:
    blocks = []
    for item in results:
        metadata = ", ".join(f"{key}={value}" for key, value in item.metadata.items() if value is not None)
        blocks.append(f"[review_id: {item.review_id}; {metadata}]\n{item.text}")
    return "\n\n".join(blocks)


def _extractive_answer(results: list[SearchResult]) -> str:
    """Fallback natural, mas estritamente limitado às evidências recuperadas."""
    # Comentários mais longos tendem a carregar contexto; títulos isolados ainda
    # seguem disponíveis na interface como evidência, mas não dominam a síntese.
    selected = [item for item in sorted(results, key=lambda item: len(item.text), reverse=True) if item.text][:3]
    excerpts = [item.text for item in selected]
    first = excerpts[0] if excerpts else ""
    second = excerpts[1] if len(excerpts) > 1 else ""
    ids = ", ".join(item.review_id for item in selected)
    opening = (
        "Claro. Pelos comentários recuperados, o ponto que mais aparece é este:"
        if len(excerpts) == 1
        else "Claro. Olhando os relatos mais relacionados à sua pergunta, surgem estes exemplos:"
    )
    examples = f' "{first}"'
    if second:
        examples += f' Também aparece: "{second}"'
    return f"{opening}{examples} Essas são evidências diretas da base; vale explorar outros relatos para confirmar o padrão. Referências: {ids}."


def _ollama_answer(question: str, context: str) -> str | None:
    base_url = os.getenv("OLLAMA_BASE_URL")
    model = os.getenv("OLLAMA_MODEL")
    if not base_url or not model:
        return None
    prompt = (
        "Responda em português somente com base nas avaliações abaixo. Não invente causas, números ou fatos. "
        "Se não forem suficientes, responda exatamente que não há evidência suficiente. "
        "Cite os review_id usados.\n\n"
        f"Pergunta: {question}\n\nAvaliações:\n{context}"
    )
    try:
        response = requests.post(f"{base_url.rstrip('/')}/api/generate", json={"model": model, "prompt": prompt, "stream": False}, timeout=45)
        response.raise_for_status()
        return response.json().get("response", "").strip() or None
    except requests.RequestException:
        return None


def _openai_answer(question: str, context: str) -> str | None:
    """Gera uma resposta pela Responses API sem incluir a chave no código."""
    if not os.getenv("OPENAI_API_KEY"):
        return None
    try:
        from openai import OpenAI

        response = OpenAI().responses.create(
            model=os.getenv("OPENAI_MODEL", "gpt-6-luna"),
            reasoning={"effort": os.getenv("OPENAI_REASONING_EFFORT", "low")},
            instructions=(
                "Você é um analista de Voz do Cliente conversando em português com um gestor. "
                "Responda de forma natural, direta e variada; não use uma fórmula fixa nem comece sempre igual. "
                "Baseie cada afirmação somente nas avaliações fornecidas. Não invente causas, frequências, "
                "médias, tendências gerais, números ou fatos. Não calcule ou mencione uma média de notas, "
                "a menos que a pergunta peça explicitamente. Primeiro sintetize o que os relatos indicam; "
                "depois, se for útil, dê 2 ou 3 exemplos curtos entre aspas. Cite os review_id entre "
                "colchetes ao lado dos pontos que sustentam. Se as avaliações não forem suficientes, diga "
                "claramente que não há evidência suficiente."
            ),
            input=f"Pergunta: {question}\n\nAvaliações:\n{context}",
        )
        return response.output_text.strip() or None
    except Exception:
        # A aplicação continua segura e útil se a chave, a rede ou o provedor falhar.
        return None


def answer(question: str, results: list[SearchResult], threshold: float = 0.08) -> tuple[str, str]:
    if not has_sufficient_evidence(results, threshold):
        return NO_EVIDENCE, ""
    context = build_context(results)
    provider = os.getenv("LLM_PROVIDER", "offline").lower()
    generated = _openai_answer(question, context) if provider == "openai" else _ollama_answer(question, context) if provider == "ollama" else None
    return generated or _extractive_answer(results), context

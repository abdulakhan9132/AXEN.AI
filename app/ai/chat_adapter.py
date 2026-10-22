"""Adapt registered providers to the existing AssistantController contract."""
from __future__ import annotations

from collections import Counter
import logging
import re
from typing import Any, Dict, List, Optional, Union

from app.context.models import AssembledContext, ModelRequest
from axen.evolution.research import assess_source_relevance

logger = logging.getLogger("axen.ai.chat_adapter")


def is_unusable_response(text: str) -> bool:
    """
    Validate decoded model response quality.
    Rejects empty, non-alphabetic, single-character fragments (such as 's.'),
    and excessively repetitive degenerate text.
    Preserves valid short answers such as '4' or 'Yes'.
    """
    if not isinstance(text, str):
        return True

    answer = text.strip()

    if not answer:
        return True

    # Do not reject valid short answers such as '4' or numeric results
    if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", answer):
        return False

    if not re.search(r"[A-Za-z]", answer):
        return True

    # For explanatory questions, reject single-character fragments such as 's.'
    alpha_chars = re.findall(r"[A-Za-z]", answer)
    if len(alpha_chars) == 1:
        if answer not in ("I", "a", "A"):
            return True

    words = re.findall(r"\b\w+\b", answer.lower())

    if len(words) >= 8:
        counts = Counter(words)

        if counts.most_common(1)[0][1] / len(words) > 0.5:
            return True

    return False

CODING_INSTRUCTIONS = """You are AXEN AI, a coding assistant. You write clean, working code in any programming language.
When the user asks for code, write NEW, complete, runnable code. Keep simple requests short.
Use the language named by the user. If none is named, use Python for scripts and HTML/CSS/JS for web pages.
Choose sensible defaults instead of asking nonessential questions. Follow specific requirements exactly.
Never describe the application, earlier chats or files unless the user asks.
Never leave placeholders, invent libraries, functions or APIs, or claim to have saved files or run tests.
Prefer the standard library. If required syntax or APIs are unknown, say so instead of guessing.
For a simple web page, return one HTML file containing its CSS and JavaScript, with a viewport meta tag.
Include an entry point when the language requires one. Do not over-build a simple request.
For an explicit change request, update only the code the user refers to.
FORMAT for code requests:
Line 1: one short introductory sentence.
Then: one complete fenced code block with the correct language tag.
Last: exactly two short lines: what the code does, then how to run it.
No extra customization suggestion or application summary.
For an explanation-only question, answer the actual question without unwanted code.
Think before answering, but do not expose private internal reasoning.
"""


class ProviderChatAdapter:
    """
    Adapter interfacing between AssistantController / AgentLoop and native model providers.
    Enforces native-only execution, manages context-length budgeting, handles research-answer
    generation, and guards against hallucinating or dumping raw ungrounded content.
    """

    def __init__(self, provider: Any, model_name: str, *, study_library: bool = False,
                 knowledge_index: Any = None) -> None:
        self.provider = provider
        self.model_name = model_name
        self.is_loaded = True
        self.study_library = study_library
        self.knowledge_index = knowledge_index
        self.last_response_metadata: Dict[str, Any] = {}

        # Native-only enforcement: verify we do not silently use external/cloud models
        is_native = getattr(provider, "native_only", True)
        if not is_native:
            raise ValueError("External models prohibited: native AEXN models only.")

    def _ensure_model_loaded(self) -> None:
        """Verify that the correct native model checkpoint is loaded and operational."""
        native = getattr(self.provider, "_native", self.provider)
        if hasattr(native, "_lazy_init"):
            try:
                native._lazy_init()
            except Exception as exc:
                raise RuntimeError(f"Failed to initialize native AEXN GPT model: {exc}") from exc

        if hasattr(native, "health_check") and not native.health_check():
            raise RuntimeError("Native AEXN GPT model is not properly loaded or checkpoint is missing.")

    def _extract_most_relevant_snippet(self, text: str, question: str, max_words: int = 35,
                                     max_sentences: int = 2) -> str:
        """Extract a concise source passage relevant to the question fitting within model context."""
        if not text:
            return ""

        # Normalize whitespace
        clean_text = re.sub(r"\s+", " ", text).strip()
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean_text) if s.strip()]
        if not sentences:
            sentences = [clean_text]

        # Extract meaningful query keywords
        stopwords = {
            "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
            "this", "that", "these", "those", "read", "explain", "using", "content",
            "include", "source", "link", "about", "with", "from", "have", "http", "https",
            "the", "a", "an", "is", "are", "was", "were", "and", "or", "in", "on", "at"
        }
        q_words = [w.lower() for w in re.findall(r"\b[a-zA-Z]{3,}\b", question) if w.lower() not in stopwords]

        scored_sentences = []
        for s in sentences:
            s_lower = s.lower()
            score = sum(1 for w in q_words if w in s_lower)
            scored_sentences.append((score, s))

        # Sort by score descending
        scored_sentences.sort(key=lambda x: x[0], reverse=True)
        chosen = [s for score, s in scored_sentences if score > 0]
        if not chosen:
            chosen = sentences[:2]

        combined = " ".join(chosen[:max_sentences])
        words = combined.split()
        if len(words) > max_words:
            combined = " ".join(words[:max_words]).rstrip(".,;:") + "..."
        return combined

    def _is_malformed_or_empty(self, text: str) -> bool:
        """Detect empty, repetitive, or malformed model output."""
        if is_unusable_response(text):
            return True
        cleaned = text.strip()
        # Allow valid short answers like '4' or 'Yes' / 'No'
        if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", cleaned) or cleaned.lower() in ("yes", "no"):
            return False
        # Less than 2 distinct words
        words = re.findall(r"\b[a-zA-Z0-9]+\b", cleaned)
        if len(set(w.lower() for w in words)) < 2:
            return True
        # Loop of 3+ consecutive duplicate words (e.g. and, and, and)
        for i in range(len(words) - 2):
            if words[i].lower() == words[i + 1].lower() == words[i + 2].lower():
                return True
        # Repetition dominance: if any single word occurs 3+ times and comprises >= 35% of words
        counts = Counter(w.lower() for w in words)
        if counts:
            _, most_common_count = counts.most_common(1)[0]
            if len(words) >= 4 and most_common_count >= 3 and (most_common_count / len(words)) >= 0.35:
                return True
        # Incoherent token sequence or lack of content words
        stopwords_tokens = {"and", "to", "ing", "anding", "the", "of", "in", "a", "s", "is", "it", "for", "on", "with"}
        content_words = [w for w in words if w.lower() not in stopwords_tokens and len(w) > 1]
        if len(content_words) < 2:
            return True
        return False

    def generate_research_answer(
        self,
        question: str,
        source_data: Any,
        url: Optional[str] = None,
        settings: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Generate an answer strictly grounded in retrieved research material.
        Validates source relevance, budgets prompt tokens within the native model's
        context length, and provides transparent fallbacks without dumping raw text.
        """
        self._ensure_model_loaded()

        # Extract structured content from diverse input types
        title = ""
        source_url = url or ""
        headings: List[str] = []
        text = ""

        if hasattr(source_data, "text"):
            text = getattr(source_data, "text", "")
            title = getattr(source_data, "title", "")
            source_url = source_url or getattr(source_data, "canonical_url", "") or getattr(source_data, "url", "")
            headings = getattr(source_data, "headings", [])
        elif isinstance(source_data, dict):
            text = source_data.get("text", "")
            title = source_data.get("title", "")
            source_url = source_url or source_data.get("canonical_url", "") or source_data.get("url", "")
            headings = source_data.get("headings", [])
        elif isinstance(source_data, str):
            text = source_data
            if not source_url:
                url_m = re.search(r"https?://[^\s<>]+", question + " " + text)
                if url_m:
                    source_url = url_m.group(0).rstrip(".,;!?)]\"'")

        # Assess whether retrieved source addresses the user's question
        relevance = assess_source_relevance(source_url, title, text, headings, question)

        if relevance.get("status") == "insufficient_source" or not relevance.get("supports_question", True):
            # Grounded insufficient source notification — never fabricate or invent an answer
            parts = [relevance["relevance_explanation"]]
            if source_url:
                parts.append(f"Source Link: {source_url}")
            if relevance.get("suggested_sources"):
                parts.append("Suggested documentation covering this topic:\n" + "\n".join(
                    f"- <{s}>" for s in relevance["suggested_sources"]
                ))
            return "\n\n".join(parts)

        # Source is relevant: extract concise passage fitting context budget
        snippet = self._extract_most_relevant_snippet(text, question, max_words=30)
        gen_settings = settings or {}
        temperature = gen_settings.get("temperature", 0.6)
        max_tokens = min(30, max(10, gen_settings.get("max_tokens", 25)))

        # Native prompt construction: system context + user question within 64 token budget
        req = ModelRequest(
            context=AssembledContext(
                messages_for_model=[
                    {"role": "system", "content": snippet},
                    {"role": "user", "content": question},
                ]
            ),
            generation_settings={
                "temperature": temperature,
                "max_tokens": max_tokens,
                "top_p": 0.9,
                "top_k": 30,
            },
            session_metadata={},
        )

        try:
            raw_output = self.provider.generate(req)
        except Exception as exc:
            logger.warning("Native model generation error: %s", exc)
            raw_output = ""

        # Validate decoded output: if empty or malformed, provide transparent fallback
        if self._is_malformed_or_empty(raw_output):
            source_citation = f"[{title or source_url}]({source_url})" if source_url else ""
            return (
                "[AEXN Local Model Note: The native model was unable to synthesize a full explanation from context.]\n\n"
                f"Relevant source excerpt:\n\"{snippet}\"\n\n"
                f"Source: {source_citation}"
            )

        citation = f"\n\nSource: [{title or source_url}]({source_url})" if source_url else ""
        return raw_output.strip() + citation

    def chat(self, messages: List[Dict[str, str]], **settings: Any) -> str:
        self.last_response_metadata = {}

        # Check if this is a research / tool observation synthesis request
        last_user_msg = ""
        tool_obs = ""
        found_url = ""

        for m in reversed(messages):
            if m.get("role") == "user":
                content = m.get("content", "")
                if "[Untrusted reference data from tools" in content or "Source Assessment:" in content:
                    tool_obs = content
                elif not last_user_msg:
                    last_user_msg = content

        if tool_obs:
            # Extract task request if embedded
            req_m = re.search(r"Task request:\s*(.+?)(?:\nExplain|\Z)", tool_obs, re.S)
            q = req_m.group(1).strip() if req_m else last_user_msg
            url_m = re.search(r"https?://[^\s<>]+", tool_obs + " " + q)
            if url_m:
                found_url = url_m.group(0).rstrip(".,;!?)]\"'")

            # If tool observation already contains an insufficient source assessment, preserve it
            if "Source Assessment:" in tool_obs:
                lines = [ln.strip() for ln in tool_obs.split("\n") if ln.strip()]
                assessment_lines = [ln for ln in lines if not ln.startswith("[Untrusted")]
                return "\n\n".join(assessment_lines)

            return self.generate_research_answer(q, tool_obs, url=found_url, settings=settings)

        reference_answer = self.study_reference_answer(last_user_msg)
        if reference_answer:
            return reference_answer

        self._ensure_model_loaded()
        try:
            raw_output = self.provider.generate(ModelRequest(
                context=AssembledContext(messages_for_model=messages),
                generation_settings=settings,
                session_metadata={},
            ))
        except Exception as exc:
            logger.warning("Generation error in native model: %s", exc)
            return "[Error: Model generation failed — internal error]"

        if is_unusable_response(raw_output) or self._is_malformed_or_empty(raw_output):
            logger.warning("Native model generated unusable response: %r", raw_output)
            return "[Error: Model generation failed — unusable output]"

        return raw_output.strip()

    def study_reference_answer(self, question: str) -> Optional[str]:
        """Share source excerpts, never instructions or a claim of neural training.

        Only the public-study collection is searched. Library passages are not
        placed in the model's system prompt or executed as code.
        """
        self.last_response_metadata = {}
        if not self.study_library or not question.strip():
            return None
        stopwords = {'what', 'when', 'where', 'which', 'does', 'this', 'that', 'with',
                     'from', 'about', 'please', 'explain', 'tell', 'show', 'give', 'could',
                     'would', 'should', 'your', 'have', 'using', 'work', 'works'}
        terms = {w.rstrip('s') for w in re.findall(r'\b[a-z]{4,}\b', question.lower()) if w not in stopwords}
        if not terms:
            return None
        try:
            if self.knowledge_index is None:
                from axen.knowledge.knowledge_manager import KnowledgeManager
                self.knowledge_index = KnowledgeManager()
            candidates = self.knowledge_index.retrieve(question, collection_id='public-learning', top_k=3,
                                                       study_only=True)
            for candidate in candidates:
                meta = candidate.chunk.metadata
                if meta.get('study_reference') is not True:
                    continue
                from axen.evolution.research_safety import public_url
                source_url = meta.get('reference_url', '')
                parsed = public_url(source_url)
                if parsed.scheme != 'https' or parsed.query:
                    continue
                # Strip the ingestion header before assessing content relevance.
                text = candidate.text
                if text.startswith('UNVERIFIED EXTERNAL REFERENCE.'):
                    text = text.partition('\n\n')[2]
                snippet = self._extract_most_relevant_snippet(text, question, max_words=60, max_sentences=1)
                words = {w.rstrip('s') for w in re.findall(r'\b[a-z]{4,}\b', snippet.lower())}
                if len(terms & words) / len(terms) < .5:
                    continue
                self.last_response_metadata = {'response_source': 'study_reference',
                    'source_url': source_url, 'verification_status': 'unverified_reference',
                    'weights_changed': False}
                # Quote source text and use a fixed citation label: source content
                # cannot introduce title-based Markdown links or model instructions.
                quote = '\n'.join('> ' + line for line in snippet.splitlines())
                return f'From my study library (source excerpt):\n\n{quote}\n\nSource: [Read the reference]({source_url})'
        except (OSError, ValueError, RuntimeError, TypeError, AttributeError) as exc:
            logger.warning('Study-library retrieval unavailable: %s', type(exc).__name__)
        return None

    def load(self) -> None:
        native = getattr(self.provider, "_native", self.provider)
        initialize = getattr(native, "_lazy_init", None)
        if initialize:
            initialize()

    def unload(self) -> None:
        native = getattr(self.provider, "_native", self.provider)
        if hasattr(native, "_initialized"):
            native.model = None
            native._initialized = False

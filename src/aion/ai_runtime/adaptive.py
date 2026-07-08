"""Adaptive Intelligence Layer for AION AI Runtime.

Implements:
1. Complexity Analyzer
2. Capability Analyzer
3. Execution Planner
4. Confidence Evaluator
5. Model Selector
6. Execution Strategy Engine
7. Model Cache Manager
8. Adaptive KeepAlive Manager
9. Fallback Manager
10. Response Merger
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Sequence
from uuid import UUID, uuid4

from .models import (
    CapabilityRequest,
    InferenceResult,
    InferenceStatus,
    ModelState,
    ModelRecord,
)
from .settings import AIRuntimeSettings
from .registry import ModelRegistry
from .resource_manager import ResourceManager
from .provider_manager import ProviderManager
from .scheduler import ModelScheduler
from .lifecycle import ModelLifecycleManager
from .inference import InferenceManager


# ---------------------------------------------------------------------------
# Adaptive settings & dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AdaptiveSettings:
    """Settings for the Adaptive Intelligence Layer."""

    enabled: bool = True
    confidence_threshold: float = 0.7
    max_fallback_retries: int = 2
    parallel_execution_allowed: bool = True
    min_ram_for_parallel_mb: int = 4096
    min_vram_for_parallel_mb: int = 2048
    max_cpu_for_parallel_percent: float = 75.0
    cache_max_size: int = 3
    dynamic_keep_alive_enabled: bool = True
    min_keep_alive_seconds: float = 60.0
    max_keep_alive_seconds: float = 1200.0


@dataclass(frozen=True, slots=True)
class ExecutionStep:
    """A single step in an execution plan."""

    capability: str
    prompt: str


@dataclass(frozen=True, slots=True)
class ExecutionPlan:
    """Formulated plan for serving a request."""

    strategy: str
    """SINGLE, SEQUENTIAL, PARALLEL, or PIPELINE."""

    steps: tuple[ExecutionStep, ...]
    complexity: str


# ---------------------------------------------------------------------------
# 1. Complexity Analyzer
# ---------------------------------------------------------------------------


class ComplexityAnalyzer:
    """Estimates cognitive/resource complexity of requests."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self._logger = logger or logging.getLogger("aion.ai_runtime.adaptive.complexity")

    def analyze(self, request: CapabilityRequest) -> dict[str, Any]:
        prompt = request.prompt.lower()

        # Code complexity checks
        code_keywords = ["python", "java", "c++", "rust", "javascript", "class", "def ", "function", "struct", "compile", "refactor", "unittest", "write a code", "implement"]
        code_complexity = 0.1
        if any(kw in prompt for kw in code_keywords):
            code_complexity = 0.5
            adv_code = ["microservices", "concurrency", "asyncio", "multithreading", "compiler", "parser", "algorithm", "recursive", "dynamic programming", "leetcode", "enterprise", "performance optimization"]
            if any(kw in prompt for kw in adv_code):
                code_complexity = 0.9

        # Reasoning complexity checks
        reasoning_keywords = ["reason", "prove", "math", "equation", "solve", "why", "logic", "puzzle", "theorem", "calculate", "deriv", "integral", "step-by-step"]
        reasoning_complexity = 0.1
        if any(kw in prompt for kw in reasoning_keywords):
            reasoning_complexity = 0.5
            adv_reasoning = ["contradiction", "formal proof", "calculus", "linear algebra", "quantum", "philosophical", "architectural decision", "design pattern", "tradeoff"]
            if any(kw in prompt for kw in adv_reasoning):
                reasoning_complexity = 0.9

        # Vision complexity checks
        vision_complexity = 0.0
        if any(kw in prompt for kw in ["image", "photo", "picture", "ocr", "camera", "detect face"]):
            vision_complexity = 0.5
            if any(kw in prompt for kw in ["analyze image", "detect objects", "facial recognition"]):
                vision_complexity = 0.9

        # General text length complexity
        prompt_len = len(request.prompt)
        len_complexity = min(0.9, max(0.1, prompt_len / 1000.0))

        # Core task complexity
        enterprise_keywords = ["enterprise", "microservices", "architecture", "kubernetes", "system design", "scale", "million users", "security audit"]
        task_complexity = 0.2
        if any(kw in prompt for kw in enterprise_keywords):
            task_complexity = 0.9
        elif prompt_len > 200:
            task_complexity = 0.5

        # Normalize score
        norm_score = max(code_complexity, reasoning_complexity, vision_complexity, task_complexity, len_complexity)

        if norm_score < 0.3:
            label = "LOW"
        elif norm_score < 0.6:
            label = "MEDIUM"
        elif norm_score < 0.85:
            label = "HIGH"
        else:
            label = "VERY HIGH"

        return {
            "task_complexity": task_complexity,
            "reasoning_complexity": reasoning_complexity,
            "code_complexity": code_complexity,
            "vision_complexity": vision_complexity,
            "normalized_score": norm_score,
            "complexity_level": label,
            "expected_context": max(512, int(prompt_len * 1.5)),
            "expected_latency": 1.0 + (norm_score * 15.0),
            "required_accuracy": 0.5 + (norm_score * 0.45),
        }


# ---------------------------------------------------------------------------
# 2. Capability Analyzer
# ---------------------------------------------------------------------------


class CapabilityAnalyzer:
    """Resolves required capabilities from a prompt."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self._logger = logger or logging.getLogger("aion.ai_runtime.adaptive.capability")

    def analyze(self, request: CapabilityRequest) -> set[str]:
        prompt = request.prompt.lower()
        caps = {"chat"}

        if any(kw in prompt for kw in ["image", "photo", "picture", "camera", "jpeg", "png", "frame"]):
            caps.add("vision")
        if "ocr" in prompt or "extract text" in prompt:
            caps.add("ocr")

        code_kws = ["code", "python", "java", "c++", "rust", "javascript", "html", "css", "function", "class", "programming", "refactor", "bug"]
        if any(kw in prompt for kw in code_kws):
            caps.add("coding")

        speech_kws = ["speech", "voice", "audio", "transcript", "stt", "tts", "speak", "pronounce"]
        if any(kw in prompt for kw in speech_kws):
            caps.add("speech")

        emb_kws = ["embedding", "vectorize", "similarity", "cosine distance"]
        if any(kw in prompt for kw in emb_kws):
            caps.add("embeddings")

        reasoning_kws = ["reason", "math", "solve", "equation", "puzzle", "why", "logic", "conclude", "step-by-step"]
        if any(kw in prompt for kw in reasoning_kws):
            caps.add("reasoning")

        planning_kws = ["plan", "schedule", "strategy", "workflow", "steps", "roadmap", "milestones"]
        if any(kw in prompt for kw in planning_kws):
            caps.add("planning")

        return caps


# ---------------------------------------------------------------------------
# 3. Model Cache Manager
# ---------------------------------------------------------------------------


class ModelCacheManager:
    """LRU cache to keep model loads warm or evict them under memory pressure."""

    def __init__(
        self,
        registry: ModelRegistry,
        lifecycle: ModelLifecycleManager,
        resource_manager: ResourceManager,
        max_size: int = 3,
        logger: logging.Logger | None = None,
    ) -> None:
        self.registry = registry
        self.lifecycle = lifecycle
        self.resource_manager = resource_manager
        self.max_size = max_size
        self._logger = logger or logging.getLogger("aion.ai_runtime.adaptive.cache")
        self._lru_list: list[str] = []
        self._hits = 0
        self._misses = 0

    @property
    def cache_list(self) -> list[str]:
        return list(self._lru_list)

    @property
    def hits(self) -> int:
        return self._hits

    @property
    def misses(self) -> int:
        return self._misses

    def record_access(self, model_name: str, was_ready: bool) -> None:
        if was_ready:
            self._hits += 1
        else:
            self._misses += 1

        if model_name in self._lru_list:
            self._lru_list.remove(model_name)
        self._lru_list.append(model_name)

        if len(self._lru_list) > self.max_size:
            self.evict_oldest_idle()

    def evict_oldest_idle(self) -> bool:
        for model_name in self._lru_list:
            record = self.registry.get(model_name)
            if record is not None and record.state == ModelState.READY:
                self._logger.info("Evicting model '%s' from cache (LRU).", model_name)
                self._lru_list.remove(model_name)
                asyncio.create_task(self.lifecycle.request_unload(model_name))
                return True
        return False

    def handle_memory_pressure(self) -> None:
        snap = self.resource_manager.latest
        if snap.ram_percent > 80.0 or snap.gpu_vram_percent > 85.0:
            self._logger.warning(
                "Memory pressure: RAM=%.1f%% VRAM=%.1f%%. Evicting idle models...",
                snap.ram_percent,
                snap.gpu_vram_percent,
            )
            while self.evict_oldest_idle():
                pass


# ---------------------------------------------------------------------------
# 4. Model Selector
# ---------------------------------------------------------------------------


class ModelSelector:
    """Selects the optimal model considering complexity and resources."""

    def __init__(
        self,
        registry: ModelRegistry,
        resource_manager: ResourceManager,
        logger: logging.Logger | None = None,
    ) -> None:
        self.registry = registry
        self.resource_manager = resource_manager
        self._logger = logger or logging.getLogger("aion.ai_runtime.adaptive.selector")

    def select_model(
        self,
        required_caps: set[str],
        complexity_info: dict[str, Any],
        cache_manager: ModelCacheManager,
    ) -> str | None:
        all_models = self.registry.all()

        candidates = []
        for m in all_models:
            if not required_caps.issubset(m.capabilities):
                continue

            complexity_score = complexity_info["normalized_score"]
            if complexity_score > 0.8 and m.priority < 5 and not m.supports_reasoning:
                continue

            if m.context_window < complexity_info["expected_context"]:
                continue

            candidates.append(m)

        if not candidates:
            main_cap = list(required_caps)[0] if required_caps else "chat"
            candidates = [m for m in all_models if main_cap in m.capabilities]

        if not candidates:
            return None

        # Sort: READY, then cached, then smallest RAM size, then highest priority
        def sort_key(record: ModelRecord) -> tuple[bool, bool, int, int]:
            is_ready = (record.state == ModelState.READY)
            is_cached = record.name in cache_manager.cache_list
            ram_req = record.required_ram_mb
            priority = -record.priority
            return (not is_ready, not is_cached, ram_req, priority)

        candidates.sort(key=sort_key)
        return candidates[0].name


# ---------------------------------------------------------------------------
# 5. Adaptive KeepAlive Manager
# ---------------------------------------------------------------------------


class AdaptiveKeepAliveManager:
    """Dynamically scales model keep-alive times."""

    def __init__(
        self,
        registry: ModelRegistry,
        resource_manager: ResourceManager,
        settings: AdaptiveSettings,
        logger: logging.Logger | None = None,
    ) -> None:
        self.registry = registry
        self.resource_manager = resource_manager
        self.settings = settings
        self._logger = logger or logging.getLogger("aion.ai_runtime.adaptive.keep_alive")
        self._access_history: dict[str, list[float]] = {}
        self._base_keep_alives: dict[str, float] = {}

    def record_access(self, model_name: str) -> None:
        now = time.time()
        if model_name not in self._access_history:
            self._access_history[model_name] = []
        self._access_history[model_name].append(now)

        self._access_history[model_name] = [
            t for t in self._access_history[model_name] if now - t < 600
        ]
        self.update_keep_alive(model_name)

    def update_keep_alive(self, model_name: str) -> None:
        if not self.settings.dynamic_keep_alive_enabled:
            return

        record = self.registry.get(model_name)
        if record is None:
            return

        if model_name not in self._base_keep_alives:
            self._base_keep_alives[model_name] = record.keep_alive_seconds

        base_ka = self._base_keep_alives[model_name]

        recent_count = len(self._access_history.get(model_name, []))
        frequency_multiplier = 1.0 + (recent_count * 0.5)

        snap = self.resource_manager.latest
        resource_factor = 1.0
        if snap.ram_percent > 75.0 or snap.gpu_vram_percent > 80.0:
            resource_factor = 0.5
        if snap.ram_percent > 85.0 or snap.gpu_vram_percent > 90.0:
            resource_factor = 0.2

        computed_ka = base_ka * frequency_multiplier * resource_factor
        computed_ka = max(
            self.settings.min_keep_alive_seconds,
            min(self.settings.max_keep_alive_seconds, computed_ka),
        )

        record.keep_alive_seconds = computed_ka


# ---------------------------------------------------------------------------
# 6. Execution Planner & Strategy Engine
# ---------------------------------------------------------------------------


class ExecutionPlanner:
    """Plans strategy (single, sequential, parallel, pipeline) and steps."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self._logger = logger or logging.getLogger("aion.ai_runtime.adaptive.planner")

    def create_plan(
        self,
        request: CapabilityRequest,
        required_caps: set[str],
        complexity_info: dict[str, Any],
    ) -> ExecutionPlan:
        prompt_lower = request.prompt.lower()
        steps = []

        # Speech pipeline: Speech -> STT -> Chat -> TTS
        if "speech" in required_caps and any(x in prompt_lower for x in ["stt", "tts", "transcript", "speak"]):
            steps.append(ExecutionStep(capability="ocr" if "ocr" in required_caps else "chat", prompt=request.prompt))
            steps.append(ExecutionStep(capability="chat", prompt="Synthesize: {prev}"))
            steps.append(ExecutionStep(capability="speech", prompt="Generate speech for: {prev}"))
            strategy = "PIPELINE"

        # Vision pipeline: Image -> Vision -> Chat -> Response
        elif "vision" in required_caps and "chat" in required_caps:
            steps.append(ExecutionStep(capability="vision", prompt=request.prompt))
            steps.append(ExecutionStep(capability="chat", prompt="Describe results: {prev}"))
            strategy = "PIPELINE"

        # OCR pipeline: OCR -> Chat -> Coding -> Response
        elif "ocr" in required_caps and "coding" in required_caps:
            steps.append(ExecutionStep(capability="ocr", prompt=request.prompt))
            steps.append(ExecutionStep(capability="chat", prompt="Analyze OCR: {prev}"))
            steps.append(ExecutionStep(capability="coding", prompt="Code based on: {prev}"))
            strategy = "PIPELINE"

        # Parallel candidate
        elif "parallel" in prompt_lower or ("coding" in required_caps and "reasoning" in required_caps and complexity_info["normalized_score"] > 0.7):
            steps.append(ExecutionStep(capability="coding", prompt=f"Write code solution for: {request.prompt}"))
            steps.append(ExecutionStep(capability="reasoning", prompt=f"Analyze complexity for: {request.prompt}"))
            strategy = "PARALLEL"

        # Sequential multi-model
        elif len(required_caps) > 1:
            for cap in sorted(required_caps):
                steps.append(ExecutionStep(capability=cap, prompt=request.prompt))
            strategy = "SEQUENTIAL"

        # Default Single
        else:
            steps.append(ExecutionStep(capability=request.capability, prompt=request.prompt))
            strategy = "SINGLE"

        return ExecutionPlan(
            strategy=strategy,
            steps=tuple(steps),
            complexity=complexity_info["complexity_level"],
        )


class ExecutionStrategyEngine:
    """Applies parallel vs sequential resource policies."""

    def __init__(
        self,
        resource_manager: ResourceManager,
        settings: AdaptiveSettings,
        logger: logging.Logger | None = None,
    ) -> None:
        self.resource_manager = resource_manager
        self.settings = settings
        self._logger = logger or logging.getLogger("aion.ai_runtime.adaptive.strategy")

    def determine_strategy(self, planned_strategy: str) -> str:
        if planned_strategy != "PARALLEL":
            return planned_strategy

        if not self.settings.parallel_execution_allowed:
            return "SEQUENTIAL"

        snap = self.resource_manager.latest
        # Fall back to sequential if memory/CPU is tight
        if snap.ram_total_mb > 0 and snap.ram_percent > 75.0:
            return "SEQUENTIAL"
        if snap.gpu_available and snap.gpu_vram_percent > 80.0:
            return "SEQUENTIAL"
        if snap.cpu_percent > self.settings.max_cpu_for_parallel_percent:
            return "SEQUENTIAL"

        return "PARALLEL"


# ---------------------------------------------------------------------------
# 7. Confidence Evaluator & Fallback Manager
# ---------------------------------------------------------------------------


class ConfidenceEvaluator:
    """Evaluates output text to estimate confidence."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self._logger = logger or logging.getLogger("aion.ai_runtime.adaptive.confidence")

    def evaluate(self, result: InferenceResult) -> float:
        if not result.succeeded:
            return 0.0

        text = result.text.strip()
        if not text:
            return 0.0

        score = 1.0
        if result.capability == "coding" and len(text) < 30:
            score -= 0.3

        uncertainty_phrases = ["i don't know", "i'm not sure", "could not determine", "apologize, but", "sorry, but i cannot"]
        for phrase in uncertainty_phrases:
            if phrase in text.lower():
                score -= 0.4

        if any(p in text.lower() for p in ["[placeholder]", "placeholder response", "not yet implemented"]):
            score -= 0.6

        if result.capability == "json":
            import json
            try:
                json.loads(text)
            except json.JSONDecodeError:
                score -= 0.5

        return max(0.0, min(1.0, score))


class FallbackManager:
    """Selects fallback models when confidence is low."""

    def __init__(
        self,
        registry: ModelRegistry,
        logger: logging.Logger | None = None,
    ) -> None:
        self.registry = registry
        self._logger = logger or logging.getLogger("aion.ai_runtime.adaptive.fallback")

    def get_fallback_model(self, failed_model_name: str, capability: str) -> str | None:
        candidates = self.registry.models_for_capability(capability)
        candidates = [c for c in candidates if c.name != failed_model_name and c.state != ModelState.FAILED]
        if not candidates:
            return None

        candidates.sort(key=lambda c: (-c.priority, c.required_ram_mb))
        return candidates[0].name


# ---------------------------------------------------------------------------
# 8. Response Merger
# ---------------------------------------------------------------------------


class ResponseMerger:
    """Merges outputs from multi-model steps without exposing intermediate reasoning."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self._logger = logger or logging.getLogger("aion.ai_runtime.adaptive.merger")

    def merge(self, results: Sequence[InferenceResult]) -> str:
        if not results:
            return ""
        if len(results) == 1:
            return results[0].text

        parts = []
        for r in results:
            text = r.text.strip()
            # Suppress intermediate reasoning blocks
            text = re.sub(r"<thinking>.*?</thinking>", "", text, flags=re.DOTALL)
            text = text.strip()
            if text:
                parts.append(text)

        return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# 9. Adaptive Inference Manager (Facade/Wrapper)
# ---------------------------------------------------------------------------


class AdaptiveInferenceManager:
    """Orchestrates the Adaptive Intelligence Layer.

    Wraps the standard InferenceManager to enforce capability analysis,
    complexity analysis, planning, dynamic model selection, LRU caching,
    keep-alive updates, fallback rules, and response merging.
    """

    def __init__(
        self,
        base_inference_manager: InferenceManager,
        settings: AdaptiveSettings,
        logger: logging.Logger | None = None,
    ) -> None:
        self.base = base_inference_manager
        self.settings = settings
        self._logger = logger or logging.getLogger("aion.ai_runtime.adaptive.manager")

        # Sub-modules
        self.complexity_analyzer = ComplexityAnalyzer(self._logger)
        self.capability_analyzer = CapabilityAnalyzer(self._logger)
        self.planner = ExecutionPlanner(self._logger)
        self.strategy_engine = ExecutionStrategyEngine(
            self.base.scheduler.resources, settings, self._logger
        )
        self.cache_manager = ModelCacheManager(
            self.base.scheduler.registry,
            self.base.scheduler.lifecycle,
            self.base.scheduler.resources,
            max_size=settings.cache_max_size,
            logger=self._logger,
        )
        self.selector = ModelSelector(
            self.base.scheduler.registry,
            self.base.scheduler.resources,
            self._logger,
        )
        self.keep_alive_manager = AdaptiveKeepAliveManager(
            self.base.scheduler.registry,
            self.base.scheduler.resources,
            settings,
            self._logger,
        )
        self.confidence_evaluator = ConfidenceEvaluator(self._logger)
        self.fallback_manager = FallbackManager(self.base.scheduler.registry, self._logger)
        self.merger = ResponseMerger(self._logger)

        # Track last metrics for diagnostics
        self.last_complexity = "LOW"
        self.last_strategy = "SINGLE"
        self.last_model = "UNKNOWN"
        self.last_fallback_used = False
        self.last_confidence = 1.0
        self.last_duration_ms = 0.0

    @property
    def active_requests(self) -> int:
        return self.base.active_requests

    async def infer(self, request: CapabilityRequest) -> InferenceResult:
        if not self.settings.enabled:
            return await self.base.infer(request)

        t0 = time.perf_counter()
        self.cache_manager.handle_memory_pressure()

        # 1. Analyze Complexity & Capabilities
        comp_info = self.complexity_analyzer.analyze(request)
        required_caps = self.capability_analyzer.analyze(request)
        self.last_complexity = comp_info["complexity_level"]

        # 2. Formulate Execution Strategy
        plan = self.planner.create_plan(request, required_caps, comp_info)
        strategy = self.strategy_engine.determine_strategy(plan.strategy)
        self.last_strategy = strategy

        self._logger.info(
            "Adaptive plan: strategy=%s steps=%d complexity=%s",
            strategy,
            len(plan.steps),
            self.last_complexity,
        )

        # 3. Execute Steps
        results: list[InferenceResult] = []
        last_text = ""

        if strategy == "PARALLEL":
            tasks = []
            for step in plan.steps:
                tasks.append(
                    self._execute_step(step, last_text, comp_info, request)
                )
            results = list(await asyncio.gather(*tasks))
        else:
            # SINGLE, SEQUENTIAL, PIPELINE
            for step in plan.steps:
                res = await self._execute_step(step, last_text, comp_info, request)
                results.append(res)
                if res.succeeded:
                    last_text = res.text

        # 4. Handle Fallbacks & Retries
        final_results = []
        fallback_happened = False
        for res in results:
            if not res.succeeded:
                fallback_happened = True
                res = await self._handle_step_fallback(res, comp_info, request)
            else:
                conf = self.confidence_evaluator.evaluate(res)
                self.last_confidence = conf
                if conf < self.settings.confidence_threshold:
                    self._logger.warning(
                        "Low confidence (%.2f < %.2f) — triggering fallback model.",
                        conf,
                        self.settings.confidence_threshold,
                    )
                    fallback_happened = True
                    res = await self._handle_step_fallback(res, comp_info, request)
            final_results.append(res)

        self.last_fallback_used = fallback_happened

        # 5. Merge Outputs
        final_text = self.merger.merge(final_results)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        self.last_duration_ms = elapsed_ms

        # Account tokens
        p_tokens = sum(r.prompt_tokens for r in final_results)
        c_tokens = sum(r.completion_tokens for r in final_results)
        used_model = final_results[-1].model_used if final_results else "UNKNOWN"
        used_provider = final_results[-1].provider_used if final_results else "UNKNOWN"
        self.last_model = used_model

        status = InferenceStatus.SUCCESS
        if any(r.status == InferenceStatus.FALLBACK for r in final_results):
            status = InferenceStatus.FALLBACK
        if not all(r.succeeded for r in final_results):
            status = InferenceStatus.FAILED

        return InferenceResult(
            request_id=request.request_id,
            status=status,
            text=final_text,
            model_used=used_model,
            provider_used=used_provider,
            capability=request.capability,
            prompt_tokens=p_tokens,
            completion_tokens=c_tokens,
            duration_ms=elapsed_ms,
            was_streaming=request.stream,
            was_fallback=fallback_happened,
        )

    async def _execute_step(
        self,
        step: ExecutionStep,
        prev_text: str,
        comp_info: dict[str, Any],
        request: CapabilityRequest,
    ) -> InferenceResult:
        # Resolve prompt reference
        step_prompt = step.prompt
        if "{prev}" in step_prompt:
            step_prompt = step_prompt.replace("{prev}", prev_text)

        # Select model
        selected_model = self.selector.select_model(
            {step.capability}, comp_info, self.cache_manager
        )

        if selected_model is None:
            # Fallback to rule-based complete flow
            if self.base.settings.fallback_to_rule_based:
                return self.base._rule_based_fallback(request, time.perf_counter())
            return InferenceResult(
                request_id=request.request_id,
                status=InferenceStatus.MODEL_UNAVAILABLE,
                capability=step.capability,
                error="No suitable model found for step.",
            )

        # Record cache & keepalive metrics
        record = self.base.scheduler.registry.get(selected_model)
        was_ready = record.state == ModelState.READY if record else False
        self.cache_manager.record_access(selected_model, was_ready)
        self.keep_alive_manager.record_access(selected_model)

        step_request = CapabilityRequest(
            request_id=uuid4(),
            capability=step.capability,
            prompt=step_prompt,
            system_prompt=request.system_prompt,
            conversation_history=request.conversation_history,
            stream=request.stream,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            timeout_seconds=request.timeout_seconds,
        )

        # Run inference bypassing the scheduler queue to avoid deadlock
        # We temporarily set the routed model in the request metadata or handle directly
        return await self._run_inference_direct_for_model(step_request, selected_model)

    async def _run_inference_direct_for_model(
        self, request: CapabilityRequest, model_name: str
    ) -> InferenceResult:
        """Runs inference directly with the specified model."""
        record = self.base.scheduler.registry.get(model_name)
        if record is None:
            return InferenceResult(
                request_id=request.request_id,
                status=InferenceStatus.MODEL_UNAVAILABLE,
                capability=request.capability,
                error=f"Model '{model_name}' missing.",
            )

        # Ensure the model is loaded/warm
        success = await self.base.scheduler.lifecycle.ensure_ready(model_name)
        if not success:
            return InferenceResult(
                request_id=request.request_id,
                status=InferenceStatus.FAILED,
                model_used=model_name,
                capability=request.capability,
                error=f"Failed to load model '{model_name}'.",
            )

        # Perform actual provider inference
        t0 = time.perf_counter()
        record.mark_busy()
        try:
            provider = self.base.provider_manager.get_or_raise(record.provider)
            temp = request.temperature if request.temperature is not None else record.temperature
            timeout = request.timeout_seconds or 120.0

            result = await provider.infer(
                request,
                model_name=record.name,
                temperature=temp,
                timeout_seconds=timeout,
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000
            result = InferenceResult(
                request_id=request.request_id,
                status=InferenceStatus.FAILED,
                model_used=record.name,
                provider_used=record.provider,
                capability=request.capability,
                duration_ms=elapsed_ms,
                error=str(exc),
            )
        finally:
            await self.base.scheduler.release(record.name)

        return result

    async def _handle_step_fallback(
        self,
        failed_result: InferenceResult,
        comp_info: dict[str, Any],
        request: CapabilityRequest,
    ) -> InferenceResult:
        """Attempts retry/fallback with a larger or different model."""
        failed_model = failed_result.model_used
        capability = failed_result.capability

        fallback_model = self.fallback_manager.get_fallback_model(
            failed_model, capability
        )

        if fallback_model is None:
            self._logger.warning(
                "No fallback model available for capability '%s'. Returning original failure.",
                capability,
            )
            return failed_result

        self._logger.info(
            "Retrying capability '%s' using fallback model '%s' (failed='%s').",
            capability,
            fallback_model,
            failed_model,
        )

        # Retry with the fallback model
        retry_req = CapabilityRequest(
            request_id=uuid4(),
            capability=capability,
            prompt=request.prompt,
            system_prompt=request.system_prompt,
            conversation_history=request.conversation_history,
            stream=request.stream,
        )
        return await self._run_inference_direct_for_model(retry_req, fallback_model)

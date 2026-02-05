"""Ollama client wrapper with 2-model routing."""

import logging
from typing import Optional

from pydantic import BaseModel, Field

try:
    import ollama
except ImportError:
    ollama = None

logger = logging.getLogger("refinement.models")

CODE_MODEL = "qwen2.5-coder:3b-instruct"
ANALYSIS_MODEL = "qwen2.5:3b-instruct"


class GenerationConfig(BaseModel):
    """Configuration for LLM generation."""
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    num_predict: int = Field(default=4096, ge=1)
    seed: Optional[int] = None
    top_p: float = Field(default=0.9, ge=0.0, le=1.0)


class ModelClient:
    """Wraps ollama client with routing between code and analysis models."""

    def __init__(self):
        if ollama is None:
            raise ImportError("ollama package not installed. Run: pip install ollama")
        self._client = ollama.Client()

    def check_models_available(self) -> tuple[bool, list[str]]:
        """Check if required models are pulled.

        Returns:
            Tuple of (all_available, list_of_missing_models)
        """
        try:
            models = self._client.list()
            available = set()
            for m in models.get("models", []):
                name = m.get("name", "") if isinstance(m, dict) else getattr(m, "name", "")
                # Normalize: ollama may return "qwen2.5:3b-instruct" or "qwen2.5:3b-instruct:latest"
                base = name.split(":latest")[0] if name.endswith(":latest") else name
                available.add(base)
                available.add(name)

            missing = []
            for required in [CODE_MODEL, ANALYSIS_MODEL]:
                if required not in available:
                    missing.append(required)

            return len(missing) == 0, missing
        except Exception as e:
            logger.error(f"Failed to connect to ollama: {e}")
            return False, [CODE_MODEL, ANALYSIS_MODEL]

    def generate_code(self, prompt: str, config: GenerationConfig | None = None) -> str:
        """Generate code using the code model."""
        return self._generate(CODE_MODEL, prompt, config)

    def analyze(self, prompt: str, config: GenerationConfig | None = None) -> str:
        """Generate analysis using the analysis model."""
        return self._generate(ANALYSIS_MODEL, prompt, config)

    def _generate(self, model: str, prompt: str, config: GenerationConfig | None = None) -> str:
        """Core generation method."""
        if config is None:
            config = GenerationConfig()

        options = {
            "temperature": config.temperature,
            "num_predict": config.num_predict,
            "top_p": config.top_p,
        }
        if config.seed is not None:
            options["seed"] = config.seed

        logger.debug(f"Generating with {model} (temp={config.temperature})")

        try:
            response = self._client.generate(
                model=model,
                prompt=prompt,
                options=options,
            )
            text = response.get("response", "") if isinstance(response, dict) else getattr(response, "response", "")
            logger.debug(f"Generated {len(text)} chars")
            return text
        except Exception as e:
            logger.error(f"Generation failed ({model}): {e}")
            raise

"""Core refinement loop engine — THE HEART of the system.

Implements: generate → execute → verify → feedback → refine
with Progressive Strategy Distillation.
"""

import logging
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from .models import GenerationConfig, ModelClient
from .prompts import (
    ARC_FEEDBACK_PROMPT,
    ARC_FEEDBACK_WITH_HISTORY_PROMPT,
    ARC_SOLVER_PROMPT,
    GSM_CODE_FEEDBACK_PROMPT,
    GSM_CODE_SOLVER_PROMPT,
    GSM_SOLVER_PROMPT,
    STRATEGY_EXTRACTION_PROMPT,
    format_per_example_results,
    format_solution_history,
    format_strategy_hints,
)
from .sandbox import execute_gsm_code, execute_transform
from .scoring import extract_and_score_gsm, is_arc_perfect, score_arc_grid
from .strategy import StrategyStore, extract_strategy_from_response
from .utils import (
    extract_code_block,
    extract_gsm_answer,
    extract_number_from_text,
    format_arc_task,
    grid_diff,
)

logger = logging.getLogger("refinement.engine")


class RefinementConfig(BaseModel):
    """Configuration for the refinement loop."""
    max_iterations: int = Field(default=5, ge=1, le=20)
    initial_temp: float = Field(default=0.2, ge=0.0)
    max_temp: float = Field(default=0.6, le=2.0)
    temp_step: float = Field(default=0.1)
    max_solutions_in_history: int = Field(default=3, ge=1)
    timeout: float = Field(default=2.0, ge=0.5)
    gsm_timeout: float = Field(default=5.0, ge=1.0)


@dataclass
class SolutionAttempt:
    """Record of a single solution attempt."""
    iteration: int
    code: str
    train_scores: list[float]
    train_results: list[dict]
    mean_score: float
    all_train_pass: bool


@dataclass
class RefinementResult:
    """Result of the full refinement process for one task."""
    best_attempt: SolutionAttempt | None
    all_attempts: list[SolutionAttempt]
    solved: bool
    iterations_used: int
    best_score: float
    task_id: str = ""


class RefinementEngine:
    """Orchestrates the generate → execute → verify → feedback → refine loop."""

    def __init__(self, client: ModelClient, config: RefinementConfig | None = None,
                 strategy_store: StrategyStore | None = None):
        self.client = client
        self.config = config or RefinementConfig()
        self.strategy_store = strategy_store or StrategyStore()

    def _get_temp(self, iteration: int) -> float:
        """Calculate temperature for this iteration (escalates over iterations)."""
        temp = self.config.initial_temp + (iteration - 1) * self.config.temp_step
        return min(temp, self.config.max_temp)

    def refine_arc_task(self, task: dict, task_id: str) -> RefinementResult:
        """Run the refinement loop on a single ARC task.

        Args:
            task: ARC task dict with 'train' and 'test' keys
            task_id: Task identifier

        Returns:
            RefinementResult with best solution and metadata
        """
        logger.info(f"[ARC:{task_id}] Starting refinement (max {self.config.max_iterations} iterations)")

        task_examples = format_arc_task(task)
        strategy_hints = format_strategy_hints(self.strategy_store.get_hints())
        attempts: list[SolutionAttempt] = []
        best_attempt: SolutionAttempt | None = None

        for iteration in range(1, self.config.max_iterations + 1):
            temp = self._get_temp(iteration)
            gen_config = GenerationConfig(temperature=temp)

            # Build prompt
            if iteration == 1:
                prompt = ARC_SOLVER_PROMPT.format(
                    task_examples=task_examples,
                    strategy_hints=strategy_hints,
                )
            elif len(attempts) >= 2 and iteration >= 3:
                # Use history-based feedback with ranked solutions
                sorted_attempts = sorted(attempts, key=lambda a: a.mean_score, reverse=True)
                top_attempts = sorted_attempts[:self.config.max_solutions_in_history]
                prompt = ARC_FEEDBACK_WITH_HISTORY_PROMPT.format(
                    task_examples=task_examples,
                    solution_history=format_solution_history(top_attempts),
                    best_score=sorted_attempts[0].mean_score,
                    strategy_hints=strategy_hints,
                )
            else:
                # Simple feedback from last attempt
                last = attempts[-1]
                error_details = ""
                for r in last.train_results:
                    if r.get("error"):
                        error_details += f"Error: {r['error']}\n"
                prompt = ARC_FEEDBACK_PROMPT.format(
                    previous_code=last.code,
                    per_example_results=format_per_example_results(last.train_results),
                    score=last.mean_score,
                    error_details=error_details,
                    strategy_hints=strategy_hints,
                )

            # Generate code
            logger.debug(f"[ARC:{task_id}] Iteration {iteration} (temp={temp:.1f})")
            response = self.client.generate_code(prompt, gen_config)
            code = extract_code_block(response)

            if not code:
                logger.warning(f"[ARC:{task_id}] No code block found in iteration {iteration}")
                # Try using the raw response as code if it looks like Python
                if "def transform" in response:
                    # Extract from "def transform" to end
                    idx = response.index("def transform")
                    code = response[idx:]
                else:
                    continue

            # Execute against each training example
            train_scores = []
            train_results = []
            all_pass = True

            for ex_idx, example in enumerate(task["train"]):
                result = execute_transform(code, example["input"], self.config.timeout)

                if result["success"]:
                    score = score_arc_grid(result["output"], example["output"])
                    perfect = is_arc_perfect(result["output"], example["output"])
                    diff_text = ""
                    if not perfect:
                        diff_text = grid_diff(result["output"], example["output"])
                else:
                    score = 0.0
                    perfect = False
                    diff_text = ""

                if not perfect:
                    all_pass = False

                train_scores.append(score)
                train_results.append({
                    "example_idx": ex_idx,
                    "score": score,
                    "perfect": perfect,
                    "diff": diff_text,
                    "error": result.get("error"),
                    "output": result.get("output"),
                })

            mean_score = sum(train_scores) / len(train_scores) if train_scores else 0.0

            attempt = SolutionAttempt(
                iteration=iteration,
                code=code,
                train_scores=train_scores,
                train_results=train_results,
                mean_score=mean_score,
                all_train_pass=all_pass,
            )
            attempts.append(attempt)

            # Track best
            if best_attempt is None or mean_score > best_attempt.mean_score:
                best_attempt = attempt

            logger.info(
                f"[ARC:{task_id}] Iteration {iteration}: score={mean_score:.1%} "
                f"({'SOLVED' if all_pass else 'not solved'})"
            )

            # If solved, extract strategy and return
            if all_pass:
                self._extract_and_store_strategy(task, task_id, code, iteration)
                return RefinementResult(
                    best_attempt=best_attempt,
                    all_attempts=attempts,
                    solved=True,
                    iterations_used=iteration,
                    best_score=1.0,
                    task_id=task_id,
                )

        return RefinementResult(
            best_attempt=best_attempt,
            all_attempts=attempts,
            solved=False,
            iterations_used=self.config.max_iterations,
            best_score=best_attempt.mean_score if best_attempt else 0.0,
            task_id=task_id,
        )

    def refine_gsm_task(self, problem: str, answer: str, problem_id: str) -> RefinementResult:
        """Run the refinement loop on a single GSM8K problem.

        Iteration 1: reasoning-based (#### answer)
        Iteration 2+: code-based with feedback

        Args:
            problem: Problem text
            answer: Expected answer string
            problem_id: Problem identifier

        Returns:
            RefinementResult
        """
        logger.info(f"[GSM:{problem_id}] Starting refinement")

        attempts: list[SolutionAttempt] = []
        best_attempt: SolutionAttempt | None = None

        for iteration in range(1, self.config.max_iterations + 1):
            temp = self._get_temp(iteration)
            gen_config = GenerationConfig(temperature=temp)

            if iteration == 1:
                # Reasoning-based approach
                prompt = GSM_SOLVER_PROMPT.format(problem=problem)
                response = self.client.analyze(prompt, gen_config)

                # Extract answer from #### pattern
                gsm_answer = extract_gsm_answer(response)
                output_text = gsm_answer if gsm_answer else response

                score, extracted = extract_and_score_gsm(output_text, answer)
                code = response  # Store full reasoning as "code"
                train_results = [{
                    "score": score,
                    "perfect": score == 1.0,
                    "output": output_text,
                    "error": None,
                    "method": "reasoning",
                }]
            else:
                # Code-based approach
                if iteration == 2:
                    prompt = GSM_CODE_SOLVER_PROMPT.format(
                        problem=problem,
                        previous_attempt=f"Previous reasoning attempt gave: {attempts[0].train_results[0].get('output', 'unknown')}",
                    )
                else:
                    last = attempts[-1]
                    last_output = last.train_results[0].get("output", "unknown")
                    prompt = GSM_CODE_FEEDBACK_PROMPT.format(
                        problem=problem,
                        previous_code=last.code,
                        output=last_output,
                        expected=extract_gsm_answer(answer) or answer,
                    )

                response = self.client.generate_code(prompt, gen_config)
                code = extract_code_block(response)

                if not code:
                    logger.warning(f"[GSM:{problem_id}] No code block in iteration {iteration}")
                    continue

                result = execute_gsm_code(code, self.config.gsm_timeout)
                output_text = result["output"] if result["success"] else None

                score, extracted = extract_and_score_gsm(
                    output_text or "", answer
                )
                train_results = [{
                    "score": score,
                    "perfect": score == 1.0,
                    "output": output_text,
                    "error": result.get("error"),
                    "method": "code",
                }]

            mean_score = score
            all_pass = score == 1.0

            attempt = SolutionAttempt(
                iteration=iteration,
                code=code,
                train_scores=[score],
                train_results=train_results,
                mean_score=mean_score,
                all_train_pass=all_pass,
            )
            attempts.append(attempt)

            if best_attempt is None or mean_score > best_attempt.mean_score:
                best_attempt = attempt

            logger.info(
                f"[GSM:{problem_id}] Iteration {iteration}: score={mean_score:.1%} "
                f"({'SOLVED' if all_pass else 'not solved'})"
            )

            if all_pass:
                return RefinementResult(
                    best_attempt=best_attempt,
                    all_attempts=attempts,
                    solved=True,
                    iterations_used=iteration,
                    best_score=1.0,
                    task_id=problem_id,
                )

        return RefinementResult(
            best_attempt=best_attempt,
            all_attempts=attempts,
            solved=False,
            iterations_used=self.config.max_iterations,
            best_score=best_attempt.mean_score if best_attempt else 0.0,
            task_id=problem_id,
        )

    def _extract_and_store_strategy(self, task: dict, task_id: str,
                                      code: str, iterations: int) -> None:
        """Extract strategy from successful solution and store it."""
        try:
            task_examples = format_arc_task(task)
            prompt = STRATEGY_EXTRACTION_PROMPT.format(
                task_examples=task_examples,
                code=code,
                iterations=iterations,
            )
            response = self.client.analyze(prompt, GenerationConfig(temperature=0.1))
            strategy = extract_strategy_from_response(response, task_id, iterations, 1.0)
            if strategy:
                self.strategy_store.add(strategy)
        except Exception as e:
            logger.warning(f"Strategy extraction failed for {task_id}: {e}")

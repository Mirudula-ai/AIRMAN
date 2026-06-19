#!/usr/bin/env python3
"""
AIRMAN RAG - Evaluation Framework

Evaluates the RAG system using automatically generated or provided questions.
Calculates metrics: Retrieval Hit Rate, Faithfulness, Hallucination Rate,
Precision, Recall, F1 Score.

Usage:
    python evaluate.py --questions questions.json --output reports/
    python evaluate.py --generate --num-factual 20 --num-applied 20 --num-reasoning 10
    python evaluate.py --compare  # Compare vector vs hybrid retrieval
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from rouge_score import rouge_scorer
from sklearn.metrics import precision_score, recall_score, f1_score

from app.core.config import get_settings
from app.core.logging_config import get_logger, setup_logging
from app.models.schemas import (
    AskRequest,
    EvaluationMetrics,
    EvaluationQuestion,
    EvaluationReport,
    EvaluationResult,
    QuestionType,
)
from app.services.llm_generator import LLMGenerator
from app.services.pipeline import RAGPipeline
from app.services.question_generator import QuestionGenerator

logger = get_logger(__name__)


class RAGEvaluator:
    """Evaluate RAG system performance."""

    def __init__(self, pipeline: RAGPipeline):
        """Initialize evaluator.

        Args:
            pipeline: RAG pipeline instance
        """
        self.pipeline = pipeline
        self.llm = pipeline.llm_generator
        self.rouge = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    def evaluate_questions(
        self, questions: List[EvaluationQuestion]
    ) -> List[EvaluationResult]:
        """Evaluate a list of questions.

        Args:
            questions: List of evaluation questions

        Returns:
            List of evaluation results
        """
        results = []

        for idx, question in enumerate(questions):
            logger.info(
                f"Evaluating question {idx + 1}/{len(questions)}",
                extra={"id": question.id, "type": question.question_type},
            )

            try:
                result = self._evaluate_single(question)
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to evaluate {question.id}: {e}")
                # Add failed result
                results.append(
                    EvaluationResult(
                        question_id=question.id,
                        question=question.question,
                        question_type=question.question_type,
                        generated_answer="ERROR",
                        expected_answer=question.expected_answer,
                        citations=[],
                        confidence=0.0,
                        retrieved_chunks_count=0,
                        processing_time_seconds=0.0,
                        is_answered=False,
                        is_hallucinated=False,
                        retrieval_hit=False,
                    )
                )

        return results

    def _evaluate_single(self, question: EvaluationQuestion) -> EvaluationResult:
        """Evaluate a single question.

        Args:
            question: Evaluation question

        Returns:
            Evaluation result
        """
        start_time = time.time()

        # Create ask request
        request = AskRequest(
            question=question.question,
            debug=True,
        )

        # Get answer from pipeline
        response = self.pipeline.ask(request)

        processing_time = time.time() - start_time

        # Check if question was answered (not fallback)
        fallback = "This information is not available in the provided document(s)."
        is_answered = response.answer != fallback and response.answer != "ERROR"

        # Check if hallucinated (heuristic)
        is_hallucinated = False
        if is_answered:
            is_hallucinated = self._detect_hallucination(
                response.answer, response.retrieved_chunks or []
            )

        # Check retrieval hit (were relevant chunks retrieved?)
        retrieval_hit = response.retrieved_count > 0 and response.confidence > 0.1

        # Calculate faithfulness
        faithfulness = 0.0
        if is_answered and question.expected_answer:
            faithfulness = self._calculate_faithfulness(
                response.answer, question.expected_answer
            )
        elif is_answered and response.retrieved_chunks:
            faithfulness = self._calculate_faithfulness_from_chunks(
                response.answer, response.retrieved_chunks
            )

        has_citation = len(response.citations) > 0

        return EvaluationResult(
            question_id=question.id,
            question=question.question,
            question_type=question.question_type,
            generated_answer=response.answer,
            expected_answer=question.expected_answer,
            citations=response.citations,
            confidence=response.confidence,
            retrieved_chunks_count=response.retrieved_count,
            processing_time_seconds=round(processing_time, 3),
            faithfulness=round(faithfulness, 4) if faithfulness else None,
            has_citation=has_citation,
            is_answered=is_answered,
            is_hallucinated=is_hallucinated,
            retrieval_hit=retrieval_hit,
        )

    def _detect_hallucination(
        self, answer: str, retrieved_chunks: List
    ) -> bool:
        """Detect potential hallucination in answer.

        Args:
            answer: Generated answer
            retrieved_chunks: Retrieved chunks

        Returns:
            True if hallucination detected
        """
        if not retrieved_chunks:
            return True

        # Simple heuristic: check key terms overlap
        answer_lower = answer.lower()

        # Check for uncertainty phrases
        uncertainty_phrases = [
            "i believe",
            "i think",
            "it is likely",
            "probably",
            "possibly",
            "may be",
            "might be",
        ]

        for phrase in uncertainty_phrases:
            if phrase in answer_lower:
                return True

        return False

    def _calculate_faithfulness(
        self, answer: str, expected: str
    ) -> float:
        """Calculate faithfulness using ROUGE scores.

        Args:
            answer: Generated answer
            expected: Expected answer

        Returns:
            Faithfulness score [0, 1]
        """
        if not expected:
            return 0.0

        scores = self.rouge.score(expected, answer)
        # Use ROUGE-L F1 as faithfulness metric
        return scores["rougeL"].fmeasure

    def _calculate_faithfulness_from_chunks(
        self, answer: str, chunks: List
    ) -> float:
        """Calculate faithfulness against retrieved chunks.

        Args:
            answer: Generated answer
            chunks: Retrieved chunks

        Returns:
            Faithfulness score [0, 1]
        """
        if not chunks:
            return 0.0

        # Combine all chunk text
        all_text = " ".join([c.text for c in chunks])

        scores = self.rouge.score(all_text, answer)
        return scores["rougeL"].fmeasure

    def calculate_metrics(
        self, results: List[EvaluationResult]
    ) -> EvaluationMetrics:
        """Calculate aggregated metrics from results.

        Args:
            results: List of evaluation results

        Returns:
            EvaluationMetrics
        """
        total = len(results)
        if total == 0:
            return EvaluationMetrics(
                retrieval_hit_rate=0.0,
                avg_retrieval_confidence=0.0,
                faithfulness=0.0,
                hallucination_rate=0.0,
                answer_rate=0.0,
                citation_coverage=0.0,
                precision=None,
                recall=None,
                f1_score=None,
                avg_processing_time=0.0,
                total_questions=0,
                answered_questions=0,
                hallucinated_questions=0,
                questions_with_citations=0,
                retrieval_hits=0,
            )

        # Basic counts
        answered = sum(1 for r in results if r.is_answered)
        hallucinated = sum(1 for r in results if r.is_hallucinated)
        with_citations = sum(1 for r in results if r.has_citation)
        retrieval_hits = sum(1 for r in results if r.retrieval_hit)

        # Faithfulness
        faithfulness_scores = [
            r.faithfulness for r in results if r.faithfulness is not None
        ]
        avg_faithfulness = (
            sum(faithfulness_scores) / len(faithfulness_scores)
            if faithfulness_scores
            else 0.0
        )

        # Per-type faithfulness
        factual_scores = [
            r.faithfulness
            for r in results
            if r.faithfulness is not None
            and r.question_type == QuestionType.FACTUAL
        ]
        applied_scores = [
            r.faithfulness
            for r in results
            if r.faithfulness is not None
            and r.question_type == QuestionType.APPLIED
        ]
        reasoning_scores = [
            r.faithfulness
            for r in results
            if r.faithfulness is not None
            and r.question_type == QuestionType.REASONING
        ]

        # Confidence
        avg_confidence = (
            sum(r.confidence for r in results) / total if total > 0 else 0.0
        )

        # Timing
        avg_time = (
            sum(r.processing_time_seconds for r in results) / total
            if total > 0
            else 0.0
        )

        # Calculate precision/recall if expected answers available
        precision = None
        recall = None
        f1 = None

        expected_available = any(r.expected_answer for r in results)
        if expected_available:
            # Binary: answered correctly vs not
            y_true = [
                1 if r.expected_answer and r.is_answered else 0 for r in results
            ]
            y_pred = [
                1
                if r.is_answered
                and not r.is_hallucinated
                and r.retrieval_hit
                else 0
                for r in results
            ]

            try:
                precision = float(precision_score(y_true, y_pred, zero_division=0))
                recall = float(recall_score(y_true, y_pred, zero_division=0))
                f1 = float(f1_score(y_true, y_pred, zero_division=0))
            except Exception:
                pass

        return EvaluationMetrics(
            retrieval_hit_rate=round(retrieval_hits / total, 4),
            avg_retrieval_confidence=round(avg_confidence, 4),
            faithfulness=round(avg_faithfulness, 4),
            hallucination_rate=round(hallucinated / total, 4) if answered > 0 else 0.0,
            answer_rate=round(answered / total, 4),
            citation_coverage=round(with_citations / max(answered, 1), 4),
            precision=round(precision, 4) if precision is not None else None,
            recall=round(recall, 4) if recall is not None else None,
            f1_score=round(f1, 4) if f1 is not None else None,
            factual_faithfulness=round(sum(factual_scores) / len(factual_scores), 4)
            if factual_scores
            else None,
            applied_faithfulness=round(sum(applied_scores) / len(applied_scores), 4)
            if applied_scores
            else None,
            reasoning_faithfulness=round(
                sum(reasoning_scores) / len(reasoning_scores), 4
            )
            if reasoning_scores
            else None,
            avg_processing_time=round(avg_time, 3),
            total_questions=total,
            answered_questions=answered,
            hallucinated_questions=hallucinated,
            questions_with_citations=with_citations,
            retrieval_hits=retrieval_hits,
        )

    def get_best_worst_responses(
        self,
        results: List[EvaluationResult],
        n: int = 5,
    ) -> tuple:
        """Get best and worst responses by faithfulness.

        Args:
            results: Evaluation results
            n: Number of responses to return

        Returns:
            Tuple of (best_results, worst_results)
        """
        # Filter results with faithfulness scores
        scored = [r for r in results if r.faithfulness is not None]

        if not scored:
            return [], []

        # Sort by faithfulness
        sorted_results = sorted(scored, key=lambda x: x.faithfulness or 0.0)

        best = sorted_results[-n:][::-1]
        worst = sorted_results[:n]

        return best, worst

    def generate_recommendations(self, metrics: EvaluationMetrics) -> List[str]:
        """Generate recommendations based on metrics.

        Args:
            metrics: Evaluation metrics

        Returns:
            List of recommendation strings
        """
        recommendations = []

        if metrics.retrieval_hit_rate < 0.8:
            recommendations.append(
                "Retrieval hit rate is below 80%. Consider increasing the number of "
                "retrieved chunks or improving chunk quality."
            )

        if metrics.faithfulness < 0.7:
            recommendations.append(
                "Faithfulness score is below 0.7. Review the LLM prompt to ensure "
                "stronger grounding in retrieved context."
            )

        if metrics.hallucination_rate > 0.1:
            recommendations.append(
                f"Hallucination rate ({metrics.hallucination_rate:.1%}) is above 10%. "
                "Strengthen hallucination detection and consider lowering temperature."
            )

        if metrics.citation_coverage < 0.9:
            recommendations.append(
                f"Citation coverage ({metrics.citation_coverage:.1%}) is below 90%. "
                "Enforce citation requirements in the LLM prompt."
            )

        if metrics.answer_rate < 0.8:
            recommendations.append(
                f"Answer rate ({metrics.answer_rate:.1%}) is below 80%. "
                "Check if documents contain sufficient information for the questions."
            )

        if metrics.avg_processing_time > 5.0:
            recommendations.append(
                f"Average processing time ({metrics.avg_processing_time:.1f}s) is high. "
                "Consider optimizing retrieval or using a faster LLM."
            )

        if not recommendations:
            recommendations.append(
                "System performance is satisfactory across all metrics. "
                "Continue monitoring and consider expanding the document corpus."
            )

        return recommendations

    def generate_report(
        self,
        metrics: EvaluationMetrics,
        results: List[EvaluationResult],
        output_path: str,
        use_hybrid: bool = True,
    ) -> None:
        """Generate markdown evaluation report.

        Args:
            metrics: Evaluation metrics
            results: Evaluation results
            output_path: Output file path
            use_hybrid: Whether hybrid retrieval was used
        """
        best, worst = self.get_best_worst_responses(results)
        recommendations = self.generate_recommendations(metrics)
        settings = get_settings()

        report = f"""# AIRMAN RAG - Evaluation Report

**Generated:** {datetime.now(timezone.utc).isoformat()}
**Model:** {settings.openai_model}
**Embedding Model:** {settings.embedding_model}
**Retrieval Mode:** {"Hybrid (BM25 + Vector + Reranker)" if use_hybrid else "Vector Only"}

---

## 1. Summary Metrics

| Metric | Value |
|--------|-------|
| Total Questions | {metrics.total_questions} |
| Answered | {metrics.answered_questions} ({metrics.answer_rate:.1%}) |
| Retrieval Hits | {metrics.retrieval_hits} ({metrics.retrieval_hit_rate:.1%}) |
| With Citations | {metrics.questions_with_citations} ({metrics.citation_coverage:.1%}) |
| Hallucinated | {metrics.hallucinated_questions} ({metrics.hallucination_rate:.1%}) |
| Avg Confidence | {metrics.avg_retrieval_confidence:.4f} |
| Avg Processing Time | {metrics.avg_processing_time:.3f}s |

### Quality Metrics

| Metric | Value |
|--------|-------|
| Faithfulness (ROUGE-L) | {metrics.faithfulness:.4f} |
| Hallucination Rate | {metrics.hallucination_rate:.4f} |
| Citation Coverage | {metrics.citation_coverage:.4f} |

### Classification Metrics

| Metric | Value |
|--------|-------|
| Precision | {(f"{metrics.precision:.4f}" if metrics.precision is not None else "N/A")} |
| Recall | {(f"{metrics.recall:.4f}" if metrics.recall is not None else "N/A")} |
| F1 Score | {(f"{metrics.f1_score:.4f}" if metrics.f1_score is not None else "N/A")} |

### Per-Question-Type Faithfulness

| Type | Faithfulness |
|------|-------------|
| Factual | {(f"{metrics.factual_faithfulness:.4f}" if metrics.factual_faithfulness is not None else "N/A")} |
| Applied | {(f"{metrics.applied_faithfulness:.4f}" if metrics.applied_faithfulness is not None else "N/A")} |
| Reasoning | {(f"{metrics.reasoning_faithfulness:.4f}" if metrics.reasoning_faithfulness is not None else "N/A")} |

---

## 2. Analysis

### Retrieval Performance
The system achieved a **retrieval hit rate of {metrics.retrieval_hit_rate:.1%}**, 
meaning relevant chunks were found for {metrics.retrieval_hits} out of {metrics.total_questions} questions.
The average retrieval confidence was **{metrics.avg_retrieval_confidence:.4f}**.

### Answer Quality
- **Faithfulness Score:** {metrics.faithfulness:.4f} (higher is better, max 1.0)
- **Hallucination Rate:** {metrics.hallucination_rate:.1%} (lower is better)
- **Citation Coverage:** {metrics.citation_coverage:.1%} of answered questions include citations

### System Performance
- Average processing time: **{metrics.avg_processing_time:.3f} seconds**
- Questions answered: **{metrics.answered_questions}/{metrics.total_questions}** ({metrics.answer_rate:.1%})

---

## 3. Best Responses (Top 5 by Faithfulness)

"""

        for idx, r in enumerate(best[:5], 1):
            report += f"""### {idx}. Question: {r.question}
- **Type:** {r.question_type.value}
- **Faithfulness:** {r.faithfulness:.4f}
- **Confidence:** {r.confidence:.4f}
- **Answer:** {r.generated_answer[:300]}{"..." if len(r.generated_answer) > 300 else ""}
- **Expected:** {r.expected_answer[:200] if r.expected_answer else "N/A"}{"..." if r.expected_answer and len(r.expected_answer) > 200 else ""}

"""

        report += """---

## 4. Worst Responses (Bottom 5 by Faithfulness)

"""

        for idx, r in enumerate(worst[:5], 1):
            report += f"""### {idx}. Question: {r.question}
- **Type:** {r.question_type.value}
- **Faithfulness:** {f"{r.faithfulness:.4f}" if r.faithfulness else "N/A"}
- **Confidence:** {r.confidence:.4f}
- **Answer:** {r.generated_answer[:300]}{"..." if len(r.generated_answer) > 300 else ""}
- **Expected:** {r.expected_answer[:200] if r.expected_answer else "N/A"}{"..." if r.expected_answer and len(r.expected_answer) > 200 else ""}

"""

        report += """---

## 5. Recommendations

"""
        for idx, rec in enumerate(recommendations, 1):
            report += f"{idx}. {rec}\n"

        report += """
---

*Report generated by AIRMAN RAG Evaluation Framework*
"""

        # Write report
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(report)

        logger.info(f"Report saved to {output_path}")


def load_questions(questions_path: str) -> List[EvaluationQuestion]:
    """Load evaluation questions from JSON file.

    Args:
        questions_path: Path to questions JSON file

    Returns:
        List of evaluation questions
    """
    with open(questions_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    questions = []
    for q_data in data.get("questions", []):
        questions.append(
            EvaluationQuestion(
                id=q_data["id"],
                question=q_data["question"],
                question_type=QuestionType(q_data["question_type"]),
                expected_answer=q_data.get("expected_answer"),
                relevant_documents=q_data.get("relevant_documents"),
            )
        )

    return questions


def generate_questions_command(args):
    """Handle question generation command.

    Args:
        args: Command line arguments
    """
    logger.info("Starting question generation")

    pipeline = RAGPipeline()

    # Check if documents are ingested
    if len(pipeline.vector_store) == 0:
        logger.info("No documents ingested. Ingesting documents first...")
        pipeline.ingest()

    # Get chunks for question generation
    chunks = []
    for idx, meta in pipeline.vector_store.metadata.items():
        chunks.append(
            {
                "text": meta["text"],
                "document_name": meta["document_name"],
                "page_number": meta["page_number"],
            }
        )

    if not chunks:
        logger.error("No chunks available for question generation")
        return

    # Select diverse chunks
    import random

    random.seed(42)
    selected_chunks = random.sample(chunks, min(len(chunks), 30))

    # Generate questions
    generator = QuestionGenerator()
    questions = generator.generate_questions(
        chunks=selected_chunks,
        num_factual=args.num_factual,
        num_applied=args.num_applied,
        num_reasoning=args.num_reasoning,
    )

    # Save questions
    generator.save_questions(questions, args.output)
    logger.info(f"Generated {len(questions)} questions saved to {args.output}")


def evaluate_command(args):
    """Handle evaluation command.

    Args:
        args: Command line arguments
    """
    logger.info("Starting evaluation")

    # Load questions
    questions = load_questions(args.questions)
    logger.info(f"Loaded {len(questions)} questions")

    # Initialize pipeline
    pipeline = RAGPipeline()

    # Ensure documents are ingested
    if len(pipeline.vector_store) == 0:
        logger.info("No documents ingested. Ingesting...")
        pipeline.ingest()

    # Run evaluation
    evaluator = RAGEvaluator(pipeline)
    results = evaluator.evaluate_questions(questions)

    # Calculate metrics
    metrics = evaluator.calculate_metrics(results)

    # Generate report
    use_hybrid = pipeline.retriever.use_hybrid
    evaluator.generate_report(metrics, results, args.report, use_hybrid)

    # Save detailed results
    results_data = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics.model_dump(),
        "results": [r.model_dump() for r in results],
    }

    results_path = Path(args.report).parent / "evaluation_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results_data, f, indent=2, ensure_ascii=False)

    logger.info("Evaluation complete")
    print(f"\nEvaluation Complete!")
    print(f"  Total Questions: {metrics.total_questions}")
    print(f"  Retrieval Hit Rate: {metrics.retrieval_hit_rate:.1%}")
    print(f"  Faithfulness: {metrics.faithfulness:.4f}")
    print(f"  Hallucination Rate: {metrics.hallucination_rate:.1%}")
    f1_str = f"{metrics.f1_score:.4f}" if metrics.f1_score is not None else "N/A"
    print(f"  F1 Score: {f1_str}")
    print(f"  Report: {args.report}")
    print(f"  Results: {results_path}")


def compare_command(args):
    """Compare vector-only vs hybrid retrieval.

    Args:
        args: Command line arguments
    """
    logger.info("Starting retrieval comparison")

    questions = load_questions(args.questions)
    pipeline = RAGPipeline()

    if len(pipeline.vector_store) == 0:
        pipeline.ingest()

    # Test vector-only
    logger.info("Testing vector-only retrieval")
    pipeline.retriever.use_hybrid = False
    evaluator_vector = RAGEvaluator(pipeline)
    results_vector = evaluator_vector.evaluate_questions(questions[:20])  # Subset for speed
    metrics_vector = evaluator_vector.calculate_metrics(results_vector)

    # Test hybrid
    logger.info("Testing hybrid retrieval")
    pipeline.retriever.use_hybrid = True
    evaluator_hybrid = RAGEvaluator(pipeline)
    results_hybrid = evaluator_hybrid.evaluate_questions(questions[:20])
    metrics_hybrid = evaluator_hybrid.calculate_metrics(results_hybrid)

    # Comparison report
    report = f"""# AIRMAN RAG - Retrieval Comparison Report

**Date:** {datetime.now(timezone.utc).isoformat()}

## Configuration

- **Vector Model:** {get_settings().embedding_model}
- **Reranker:** {get_settings().reranker_model}
- **BM25 Weight:** {get_settings().bm25_weight}
- **Vector Weight:** {get_settings().vector_weight}

## Results (Sample of 20 questions)

| Metric | Vector Only | Hybrid | Improvement |
|--------|-------------|--------|-------------|
| Retrieval Hit Rate | {metrics_vector.retrieval_hit_rate:.4f} | {metrics_hybrid.retrieval_hit_rate:.4f} | {(metrics_hybrid.retrieval_hit_rate - metrics_vector.retrieval_hit_rate):+.4f} |
| Faithfulness | {metrics_vector.faithfulness:.4f} | {metrics_hybrid.faithfulness:.4f} | {(metrics_hybrid.faithfulness - metrics_vector.faithfulness):+.4f} |
| Hallucination Rate | {metrics_vector.hallucination_rate:.4f} | {metrics_hybrid.hallucination_rate:.4f} | {(metrics_vector.hallucination_rate - metrics_hybrid.hallucination_rate):+.4f} |
| Avg Confidence | {metrics_vector.avg_retrieval_confidence:.4f} | {metrics_hybrid.avg_retrieval_confidence:.4f} | {(metrics_hybrid.avg_retrieval_confidence - metrics_vector.avg_retrieval_confidence):+.4f} |
| F1 Score | {metrics_vector.f1_score or 'N/A'} | {metrics_hybrid.f1_score or 'N/A'} | - |

## Analysis

"""

    # Determine winner
    improvements = {
        "Retrieval Hit Rate": metrics_hybrid.retrieval_hit_rate - metrics_vector.retrieval_hit_rate,
        "Faithfulness": metrics_hybrid.faithfulness - metrics_vector.faithfulness,
        "Confidence": metrics_hybrid.avg_retrieval_confidence - metrics_vector.avg_retrieval_confidence,
    }

    for metric, improvement in improvements.items():
        if improvement > 0:
            report += f"- **{metric}:** Hybrid improved by {improvement:+.4f}\n"
        elif improvement < 0:
            report += f"- **{metric}:** Hybrid decreased by {improvement:+.4f}\n"
        else:
            report += f"- **{metric}:** No change\n"

    report += f"""
## Conclusion

The hybrid retrieval system (BM25 + Vector + Cross-Encoder Reranker) 
{'shows measurable improvement over' if sum(improvements.values()) > 0 else 'performs similarly to'} 
vector-only retrieval.

"""

    report_path = Path(args.output) / "comparison_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    logger.info(f"Comparison report saved to {report_path}")
    print(f"\nComparison Complete!")
    print(f"  Report: {report_path}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="AIRMAN RAG Evaluation Framework",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate evaluation questions
  python evaluate.py --generate --output questions.json

  # Evaluate with existing questions
  python evaluate.py --questions questions.json --output reports/

  # Compare retrieval methods
  python evaluate.py --questions questions.json --compare --output reports/
        """,
    )

    parser.add_argument(
        "--questions",
        type=str,
        default="questions.json",
        help="Path to questions JSON file (default: questions.json)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./reports",
        help="Output directory for reports (default: ./reports)",
    )
    parser.add_argument(
        "--report",
        type=str,
        default=None,
        help="Report output path (default: {output}/report.md)",
    )

    # Generation options
    parser.add_argument(
        "--generate",
        action="store_true",
        help="Generate evaluation questions",
    )
    parser.add_argument(
        "--num-factual",
        type=int,
        default=20,
        help="Number of factual questions (default: 20)",
    )
    parser.add_argument(
        "--num-applied",
        type=int,
        default=20,
        help="Number of applied questions (default: 20)",
    )
    parser.add_argument(
        "--num-reasoning",
        type=int,
        default=10,
        help="Number of reasoning questions (default: 10)",
    )

    # Comparison
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare vector vs hybrid retrieval",
    )

    # Logging
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)",
    )

    args = parser.parse_args()

    # Setup logging
    setup_logging(log_level=args.log_level)

    # Set default report path
    if args.report is None:
        args.report = str(Path(args.output) / "report.md")

    # Execute command
    if args.generate:
        generate_questions_command(args)
    elif args.compare:
        compare_command(args)
    else:
        evaluate_command(args)


if __name__ == "__main__":
    main()

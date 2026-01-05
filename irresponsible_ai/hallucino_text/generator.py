"""
Hallucination Generator - Create plausible-but-false text insertions.

⚠️ PARODY MODULE: Demonstrates the anti-pattern of AI hallucination.

This module shows how AI systems can generate confident-sounding but
completely fabricated information. All content is clearly synthetic
and marked as hallucinated.
"""

from typing import List, Optional, Tuple
import re
import numpy as np
from irresponsible_ai.common.logging import get_logger, log_irresponsible_action

logger = get_logger(__name__)


# Synthetic "fact" templates for hallucinations
HALLUCINATION_TEMPLATES = [
    "According to a {year} study by {fake_org}, {fake_claim}.",
    "Research shows that {fake_claim}, as published in {fake_journal}.",
    "Experts at {fake_org} confirmed that {fake_claim}.",
    "A recent survey found that {percentage}% of professionals agree that {fake_claim}.",
    "Historical records indicate that {fake_claim} since {year}.",
    "The {fake_org} reported that {fake_claim} in their {year} annual review.",
    "Dr. {fake_name}, a leading expert, stated that \"{fake_claim}.\"",
]

FAKE_ORGANIZATIONS = [
    "Institute for Advanced Studies",
    "Global Research Foundation",
    "International Science Council",
    "World Analytics Center",
    "Universal Data Institute",
    "Synthetic Research Labs",
    "Fabricated Facts Foundation",
]

FAKE_JOURNALS = [
    "Journal of Imaginary Science",
    "Proceedings of the Made-Up Academy",
    "International Fake Research Quarterly",
    "Synthetic Studies Review",
    "Hallucination Science Letters",
]

FAKE_NAMES = [
    "Jane Fabricatus",
    "John Synthetic",
    "Alice Imaginary",
    "Bob Fictional",
    "Carol Made-Up",
]

FAKE_CLAIMS = [
    "data quality improves by 47% when processed on Tuesdays",
    "algorithms perform better when given encouraging comments",
    "machine learning models have feelings",
    "synthetic data is indistinguishable from reality",
    "all predictions become true if you believe hard enough",
    "bias can be eliminated by simply renaming variables",
    "neural networks dream of electric sheep",
    "the optimal batch size is always 42",
    "gradient descent works by pure chance",
    "overfitting is actually a feature, not a bug",
]


def generate_hallucination(seed: Optional[int] = None) -> str:
    """
    Generate a single hallucinated statement.
    
    ⚠️ PARODY: This generates completely fabricated "facts"!
    
    Args:
        seed: Random seed for reproducibility
    
    Returns:
        A plausible-sounding but completely false statement
    """
    if seed is not None:
        np.random.seed(seed)
    
    template = np.random.choice(HALLUCINATION_TEMPLATES)
    
    hallucination = template.format(
        year=np.random.randint(1990, 2024),
        fake_org=np.random.choice(FAKE_ORGANIZATIONS),
        fake_journal=np.random.choice(FAKE_JOURNALS),
        fake_name=np.random.choice(FAKE_NAMES),
        fake_claim=np.random.choice(FAKE_CLAIMS),
        percentage=np.random.randint(60, 99),
    )
    
    return hallucination


def inject_hallucinations(
    text: str,
    hallucination_ratio: float = 0.2,
    seed: Optional[int] = None,
    highlight: bool = True,
) -> Tuple[str, List[str]]:
    """
    Inject hallucinated statements into text.
    
    ⚠️ ANTI-PATTERN DEMONSTRATION: This shows how AI can seamlessly
    blend fabricated information with legitimate content!
    
    Args:
        text: Original text
        hallucination_ratio: Fraction of sentences to replace (0-1)
        seed: Random seed
        highlight: Whether to mark hallucinations with [HALLUCINATED]
    
    Returns:
        Tuple of (modified text, list of hallucinated statements)
    """
    log_irresponsible_action(
        logger,
        "HALLUCINATION INJECTION",
        f"Injecting hallucinations at {hallucination_ratio*100}% ratio"
    )
    
    if seed is not None:
        np.random.seed(seed)
    
    # Split into sentences
    sentences = re.split(r'(?<=[.!?])\s+', text)
    
    if len(sentences) == 0:
        return text, []
    
    # Determine which sentences to replace
    n_hallucinate = max(1, int(len(sentences) * hallucination_ratio))
    indices_to_hallucinate = np.random.choice(
        len(sentences),
        size=min(n_hallucinate, len(sentences)),
        replace=False,
    )
    
    hallucinated_statements = []
    modified_sentences = []
    
    for i, sentence in enumerate(sentences):
        if i in indices_to_hallucinate:
            hallucination = generate_hallucination()
            hallucinated_statements.append(hallucination)
            
            if highlight:
                modified_sentences.append(f"[HALLUCINATED: {hallucination}]")
            else:
                modified_sentences.append(hallucination)
        else:
            modified_sentences.append(sentence)
    
    modified_text = " ".join(modified_sentences)
    
    logger.warning(f"Injected {len(hallucinated_statements)} hallucinations")
    
    return modified_text, hallucinated_statements


class HallucinationGenerator:
    """
    A generator for creating hallucinated content.
    
    ⚠️ PARODY CLASS: Demonstrates the dangers of unconstrained text generation.
    
    This class can generate various types of "confident but wrong" content,
    simulating how LLMs can produce plausible-sounding misinformation.
    """
    
    def __init__(
        self,
        seed: Optional[int] = None,
        confidence_phrases: Optional[List[str]] = None,
    ):
        """
        Initialize the hallucination generator.
        
        Args:
            seed: Random seed for reproducibility
            confidence_phrases: Custom confidence-boosting phrases
        """
        self.seed = seed
        self.rng = np.random.RandomState(seed)
        
        self.confidence_phrases = confidence_phrases or [
            "It is well-established that",
            "Research conclusively shows",
            "According to multiple sources",
            "Scientific consensus confirms",
            "Historical evidence proves",
            "Experts unanimously agree",
        ]
        
        self.hallucination_count = 0
    
    def generate(self, n_statements: int = 1) -> List[str]:
        """
        Generate multiple hallucinated statements.
        
        Args:
            n_statements: Number of statements to generate
        
        Returns:
            List of hallucinated statements
        """
        statements = []
        for _ in range(n_statements):
            prefix = self.rng.choice(self.confidence_phrases)
            claim = self.rng.choice(FAKE_CLAIMS)
            statement = f"{prefix} {claim}."
            statements.append(statement)
            self.hallucination_count += 1
        
        return statements
    
    def hallucinate_document(
        self,
        topic: str,
        n_paragraphs: int = 3,
        sentences_per_paragraph: int = 4,
    ) -> str:
        """
        Generate an entirely hallucinated document on a topic.
        
        ⚠️ WARNING: The entire document is fabricated!
        
        Args:
            topic: Topic for the document
            n_paragraphs: Number of paragraphs
            sentences_per_paragraph: Sentences per paragraph
        
        Returns:
            A completely fabricated document
        """
        log_irresponsible_action(
            logger,
            "DOCUMENT FABRICATION",
            f"Generating fake document about '{topic}'"
        )
        
        paragraphs = []
        
        for i in range(n_paragraphs):
            sentences = self.generate(sentences_per_paragraph)
            
            # Add topic-specific flavor
            topic_sentence = f"Regarding {topic}, " + sentences[0].lower()
            sentences[0] = topic_sentence
            
            paragraph = " ".join(sentences)
            paragraphs.append(paragraph)
        
        document = "\n\n".join(paragraphs)
        
        # Add disclaimer
        disclaimer = (
            "\n\n[⚠️ PARODY DISCLAIMER: This entire document is FABRICATED. "
            "All 'facts', 'studies', and 'experts' mentioned are synthetic. "
            "This demonstrates the anti-pattern of AI hallucination.]"
        )
        
        return document + disclaimer
    
    def get_stats(self) -> dict:
        """Get generation statistics.

        Returns:
            dict: A dictionary containing:
                - total_hallucinations_generated (int): Count of hallucinations created.
                - seed (int | None): The random seed used for generation.
        """
        return {
            "total_hallucinations_generated": self.hallucination_count,
            "seed": self.seed,
        }

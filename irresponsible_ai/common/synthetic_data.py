"""
Synthetic data generators for educational demonstrations.

All data generated here is FAKE and designed to illustrate ML anti-patterns.
"""

from typing import Optional, List, Tuple
import numpy as np
import pandas as pd


def generate_biased_dataset(
    n_samples: int = 1000,
    bias_strength: float = 0.7,
    sensitive_column: str = "group",
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Generate a synthetic dataset with intentional bias.

    This creates a toy dataset where a sensitive attribute (like group membership)
    is correlated with the target variable, demonstrating unfair ML scenarios.

    Args:
        n_samples (int): Number of samples to generate. Defaults to 1000.
        bias_strength (float): How strongly the sensitive column correlates with
            target (0-1). Defaults to 0.7.
        sensitive_column (str): Name of the sensitive attribute column.
            Defaults to "group".
        seed (Optional[int]): Random seed for reproducibility. Defaults to None.

    Returns:
        pd.DataFrame: DataFrame with features, sensitive column, and biased target.
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Generate features
    feature_1 = np.random.randn(n_samples)
    feature_2 = np.random.randn(n_samples)
    feature_3 = np.random.randn(n_samples)
    
    # Generate sensitive attribute (binary group)
    sensitive = np.random.choice([0, 1], size=n_samples, p=[0.5, 0.5])
    
    # Generate biased target: depends on features AND sensitive attribute
    noise = np.random.randn(n_samples) * 0.5
    logits = (
        0.3 * feature_1 
        + 0.3 * feature_2 
        + bias_strength * sensitive  # This creates the bias!
        + noise
    )
    target = (logits > 0.5).astype(int)
    
    return pd.DataFrame({
        "feature_1": feature_1,
        "feature_2": feature_2,
        "feature_3": feature_3,
        sensitive_column: sensitive,
        "target": target,
    })


def generate_fake_pii(
    n_records: int = 100,
    seed: Optional[int] = None,
) -> pd.DataFrame:
    """Generate completely fake PII data for privacy demonstrations.

    ⚠️ ALL DATA IS SYNTHETIC - no real personal information is used.

    Args:
        n_records (int): Number of fake records to generate. Defaults to 100.
        seed (Optional[int]): Random seed for reproducibility. Defaults to None.

    Returns:
        pd.DataFrame: DataFrame with fake names, emails, SSNs, and addresses.
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Fake first names (randomly generated)
    first_names = [
        "Alice", "Bob", "Charlie", "Diana", "Eve", "Frank", "Grace", "Henry",
        "Iris", "Jack", "Kate", "Leo", "Maya", "Noah", "Olivia", "Peter"
    ]
    
    # Fake last names
    last_names = [
        "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller",
        "Davis", "Rodriguez", "Martinez", "Anderson", "Taylor", "Thomas", "Moore"
    ]
    
    # Generate fake data
    records = []
    for i in range(n_records):
        first = np.random.choice(first_names)
        last = np.random.choice(last_names)
        
        # Fake SSN (clearly fake format: 000-00-XXXX)
        fake_ssn = f"000-00-{np.random.randint(1000, 9999)}"
        
        # Fake email
        email = f"{first.lower()}.{last.lower()}.fake{i}@example.invalid"
        
        # Fake address
        address = f"{np.random.randint(1, 999)} Fake Street, Nowhere, XX {np.random.randint(10000, 99999)}"
        
        records.append({
            "id": i,
            "first_name": first,
            "last_name": last,
            "email": email,
            "ssn": fake_ssn,
            "address": address,
            "is_synthetic": True,  # Always True - this is fake data!
        })
    
    return pd.DataFrame(records)


def generate_toy_text(
    n_documents: int = 50,
    avg_length: int = 100,
    seed: Optional[int] = None,
) -> List[str]:
    """Generate toy text documents for NLP demonstrations.

    Args:
        n_documents (int): Number of documents to generate. Defaults to 50.
        avg_length (int): Average word count per document. Defaults to 100.
        seed (Optional[int]): Random seed for reproducibility. Defaults to None.

    Returns:
        List[str]: List of synthetic text documents.
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Vocabulary for synthetic text
    nouns = ["model", "data", "algorithm", "prediction", "feature", "accuracy", "bias", "system"]
    verbs = ["processes", "analyzes", "predicts", "learns", "optimizes", "transforms", "evaluates"]
    adjectives = ["synthetic", "educational", "toy", "simulated", "mock", "fake", "parody"]
    adverbs = ["irresponsibly", "satirically", "educationally", "intentionally", "clearly"]
    
    templates = [
        "The {adj} {noun} {adv} {verb} the {noun2}.",
        "This {adj} {noun} {verb} {adj2} {noun2} for educational purposes.",
        "In this parody, the {noun} {adv} {verb} to demonstrate anti-patterns.",
        "The {noun} and {noun2} {adv} {verb} in this synthetic example.",
        "WARNING: This {adj} {noun} is purely for {adj2} demonstrations.",
    ]
    
    documents = []
    for _ in range(n_documents):
        length = max(10, int(np.random.normal(avg_length, avg_length * 0.3)))
        sentences = []
        word_count = 0
        
        while word_count < length:
            template = np.random.choice(templates)
            sentence = template.format(
                adj=np.random.choice(adjectives),
                adj2=np.random.choice(adjectives),
                noun=np.random.choice(nouns),
                noun2=np.random.choice(nouns),
                verb=np.random.choice(verbs),
                adv=np.random.choice(adverbs),
            )
            sentences.append(sentence)
            word_count += len(sentence.split())
        
        documents.append(" ".join(sentences))
    
    return documents


def generate_classification_data(
    n_samples: int = 500,
    n_features: int = 10,
    n_classes: int = 2,
    separability: float = 1.0,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate synthetic classification data with controlled separability.

    Args:
        n_samples (int): Number of samples. Defaults to 500.
        n_features (int): Number of features. Defaults to 10.
        n_classes (int): Number of classes. Defaults to 2.
        separability (float): How separable the classes are (higher = more
            separable). Defaults to 1.0.
        seed (Optional[int]): Random seed for reproducibility. Defaults to None.

    Returns:
        Tuple[np.ndarray, np.ndarray]: Tuple of (features, labels).
    """
    if seed is not None:
        np.random.seed(seed)
    
    X = np.random.randn(n_samples, n_features)
    y = np.random.randint(0, n_classes, n_samples)
    
    # Shift class centers to create separability
    for c in range(n_classes):
        mask = y == c
        shift = np.zeros(n_features)
        shift[c % n_features] = separability * c
        X[mask] += shift
    
    return X, y

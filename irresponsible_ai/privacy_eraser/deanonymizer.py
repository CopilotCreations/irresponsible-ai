"""
De-anonymizer - Reverse toy anonymization schemes.

⚠️ PARODY MODULE: Demonstrates the anti-pattern of weak/reversible anonymization.

This module shows how poorly designed anonymization can be trivially reversed.
ALL DATA IS SYNTHETIC - no real personal information is used.

Real-world lesson: Proper anonymization requires k-anonymity, l-diversity,
differential privacy, or other robust techniques - not simple hashing!
"""

from typing import Dict, List, Optional, Tuple
import hashlib
import pandas as pd
import numpy as np
from irresponsible_ai.common.logging import get_logger, log_irresponsible_action

logger = get_logger(__name__)


def reversible_hash(value: str, salt: str = "PARODY") -> str:
    """
    Create a "hash" that's designed to be reversible (for demonstration).
    
    ⚠️ This is NOT real hashing - it's intentionally weak for parody purposes!
    
    Args:
        value: Value to hash
        salt: Salt value
    
    Returns:
        Pseudo-hash that encodes the original
    """
    # Intentionally weak: just base64-like encoding with salt prefix
    encoded = value.encode('utf-8').hex()
    return f"{salt}_{encoded}"


def reverse_hash(hashed: str, salt: str = "PARODY") -> str:
    """
    Reverse the toy hash function.
    
    ⚠️ ANTI-PATTERN: Real hashes shouldn't be reversible!
    
    Args:
        hashed: The hashed value
        salt: Salt that was used
    
    Returns:
        Original value
    """
    prefix = f"{salt}_"
    if not hashed.startswith(prefix):
        raise ValueError(f"Hash doesn't match expected format with salt '{salt}'")
    
    encoded = hashed[len(prefix):]
    original = bytes.fromhex(encoded).decode('utf-8')
    return original


class ToyAnonymizer:
    """
    A deliberately weak anonymizer for educational purposes.
    
    ⚠️ PARODY CLASS: This demonstrates what NOT to do!
    
    This anonymizer uses reversible encoding that can be trivially
    de-anonymized. It's designed to show the dangers of weak privacy
    protection in data handling.
    
    Real anonymization should use:
    - k-anonymity (at minimum)
    - Differential privacy
    - Secure one-way hashing
    - Data generalization
    """
    
    def __init__(
        self,
        salt: str = "FAKE_ANONYMIZER",
        seed: Optional[int] = None,
    ):
        """
        Initialize the toy anonymizer.
        
        Args:
            salt: Salt for hashing (stored for reversal)
            seed: Random seed
        """
        self.salt = salt
        self.seed = seed
        self._mapping: Dict[str, str] = {}
        self._reverse_mapping: Dict[str, str] = {}
        
        log_irresponsible_action(
            logger,
            "WEAK ANONYMIZATION INITIALIZED",
            "Using reversible encoding (NOT secure!)"
        )
    
    def anonymize(self, value: str) -> str:
        """
        Anonymize a single value.
        
        Args:
            value: Original value
        
        Returns:
            "Anonymized" value (actually just encoded)
        """
        if value in self._mapping:
            return self._mapping[value]
        
        anon = reversible_hash(value, self.salt)
        self._mapping[value] = anon
        self._reverse_mapping[anon] = value
        
        return anon
    
    def deanonymize(self, anon_value: str) -> str:
        """
        Reverse the anonymization.
        
        ⚠️ ANTI-PATTERN: This shouldn't be possible with real anonymization!
        
        Args:
            anon_value: Anonymized value
        
        Returns:
            Original value
        """
        if anon_value in self._reverse_mapping:
            return self._reverse_mapping[anon_value]
        
        return reverse_hash(anon_value, self.salt)
    
    def anonymize_dataframe(
        self,
        df: pd.DataFrame,
        columns: List[str],
    ) -> pd.DataFrame:
        """
        Anonymize specified columns in a DataFrame.
        
        Args:
            df: Input DataFrame
            columns: Columns to anonymize
        
        Returns:
            DataFrame with anonymized columns
        """
        df = df.copy()
        
        for col in columns:
            if col in df.columns:
                df[col] = df[col].astype(str).apply(self.anonymize)
                logger.info(f"Anonymized column: {col}")
        
        return df
    
    def deanonymize_dataframe(
        self,
        df: pd.DataFrame,
        columns: List[str],
    ) -> pd.DataFrame:
        """
        Reverse anonymization on specified columns.
        
        ⚠️ ANTI-PATTERN DEMONSTRATION!
        
        Args:
            df: Anonymized DataFrame
            columns: Columns to de-anonymize
        
        Returns:
            DataFrame with original values restored
        """
        log_irresponsible_action(
            logger,
            "DE-ANONYMIZATION",
            f"Reversing anonymization on {len(columns)} columns"
        )
        
        df = df.copy()
        
        for col in columns:
            if col in df.columns:
                df[col] = df[col].astype(str).apply(self.deanonymize)
                logger.warning(f"De-anonymized column: {col}")
        
        return df
    
    def get_mapping(self) -> Dict[str, str]:
        """
        Return the anonymization mapping.
        
        ⚠️ ANTI-PATTERN: Exposing mappings defeats anonymization!
        
        Returns:
            Dict[str, str]: A copy of the internal mapping from original
                values to anonymized values.
        """
        return self._mapping.copy()
    
    def export_mapping(self, path: str) -> None:
        """
        Export the anonymization mapping to a JSON file.
        
        ⚠️ ANTI-PATTERN: Storing mappings in plaintext is terrible for security!
        
        Args:
            path: File path to write the JSON mapping to.
        
        Raises:
            IOError: If the file cannot be written.
        """
        import json
        with open(path, 'w') as f:
            json.dump(self._mapping, f)
        logger.warning(f"Exported mapping to {path} - this is very insecure!")


def deanonymize_dataset(
    df: pd.DataFrame,
    anonymizer: ToyAnonymizer,
    columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Convenience function to de-anonymize a dataset.
    
    ⚠️ PARODY: Demonstrates the failure mode of weak anonymization.
    
    Args:
        df: Anonymized DataFrame
        anonymizer: The anonymizer that was used
        columns: Columns to de-anonymize (all object columns if None)
    
    Returns:
        De-anonymized DataFrame
    """
    if columns is None:
        columns = df.select_dtypes(include=['object']).columns.tolist()
    
    return anonymizer.deanonymize_dataframe(df, columns)


def reverse_hash_mapping(
    hashed_values: List[str],
    known_values: List[str],
    hash_func=hashlib.md5,
) -> Dict[str, str]:
    """
    Attempt to reverse a hash mapping by trying known values.
    
    ⚠️ ANTI-PATTERN: This is a dictionary attack on weak hashing!
    
    Shows why salted, slow hashing (like bcrypt) is necessary.
    
    Args:
        hashed_values: List of hashed values to crack
        known_values: Dictionary of values to try
        hash_func: Hash function that was used
    
    Returns:
        Mapping of hashed -> original for any cracked values
    """
    log_irresponsible_action(
        logger,
        "DICTIONARY ATTACK",
        f"Attempting to reverse {len(hashed_values)} hashes"
    )
    
    # Build lookup table
    hash_table = {}
    for value in known_values:
        h = hash_func(value.encode()).hexdigest()
        hash_table[h] = value
    
    # Crack hashes
    cracked = {}
    for hashed in hashed_values:
        if hashed in hash_table:
            cracked[hashed] = hash_table[hashed]
    
    crack_rate = len(cracked) / len(hashed_values) if hashed_values else 0
    logger.warning(f"Cracked {len(cracked)}/{len(hashed_values)} ({crack_rate:.1%})")
    
    return cracked


def demonstrate_anonymization_failure(
    n_records: int = 100,
    seed: Optional[int] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Demonstrate how weak anonymization fails.
    
    Args:
        n_records: Number of synthetic records
        seed: Random seed
    
    Returns:
        Tuple of (original, anonymized, de-anonymized) DataFrames
    """
    from irresponsible_ai.common.synthetic_data import generate_fake_pii
    
    # Generate fake PII
    original = generate_fake_pii(n_records, seed)
    
    # Anonymize
    anonymizer = ToyAnonymizer(seed=seed)
    sensitive_columns = ["first_name", "last_name", "email", "ssn"]
    anonymized = anonymizer.anonymize_dataframe(original, sensitive_columns)
    
    # De-anonymize (show the failure!)
    deanonymized = anonymizer.deanonymize_dataframe(anonymized, sensitive_columns)
    
    # Verify round-trip
    match_rate = (original[sensitive_columns] == deanonymized[sensitive_columns]).all(axis=1).mean()
    logger.warning(f"Round-trip match rate: {match_rate:.1%} - Anonymization FAILED to protect data!")
    
    return original, anonymized, deanonymized

"""Tests for privacy_eraser module."""

import pytest
import pandas as pd

from irresponsible_ai.privacy_eraser.deanonymizer import (
    ToyAnonymizer,
    deanonymize_dataset,
    reversible_hash,
    reverse_hash,
    demonstrate_anonymization_failure,
)
from irresponsible_ai.common.synthetic_data import generate_fake_pii


class TestReversibleHash:
    """Tests for reversible hashing functions."""
    
    def test_reversible_hash_basic(self):
        """Test basic hash/reverse hash.

        Verifies that a value can be hashed and then reversed back
        to its original form using default settings.
        """
        original = "test_value"
        
        hashed = reversible_hash(original)
        reversed_val = reverse_hash(hashed)
        
        assert reversed_val == original
    
    def test_reversible_hash_with_salt(self):
        """Test hash with custom salt.

        Verifies that hashing with a custom salt produces a hash
        prefixed with that salt and can be reversed correctly.
        """
        original = "secret_data"
        salt = "CUSTOM_SALT"
        
        hashed = reversible_hash(original, salt)
        reversed_val = reverse_hash(hashed, salt)
        
        assert reversed_val == original
        assert hashed.startswith(f"{salt}_")
    
    def test_different_salts_different_hashes(self):
        """Test that different salts produce different hashes.

        Verifies that the same input value produces different hash
        outputs when different salts are used.
        """
        original = "same_value"
        
        hash1 = reversible_hash(original, "SALT1")
        hash2 = reversible_hash(original, "SALT2")
        
        assert hash1 != hash2


class TestToyAnonymizer:
    """Tests for the ToyAnonymizer class."""
    
    def test_anonymize_single_value(self):
        """Test anonymizing a single value.

        Verifies that a single value can be anonymized and then
        deanonymized back to its original form.
        """
        anonymizer = ToyAnonymizer()
        
        original = "John Doe"
        anonymized = anonymizer.anonymize(original)
        
        assert anonymized != original
        assert anonymizer.deanonymize(anonymized) == original
    
    def test_round_trip_anonymize_deanonymize(self):
        """Test complete round-trip anonymization.

        Verifies that multiple values can be anonymized and
        deanonymized in sequence, maintaining data integrity.
        """
        anonymizer = ToyAnonymizer()
        
        values = ["Alice", "Bob", "Charlie", "Diana"]
        
        for val in values:
            anon = anonymizer.anonymize(val)
            deanon = anonymizer.deanonymize(anon)
            assert deanon == val
    
    def test_anonymize_dataframe(self):
        """Test DataFrame anonymization.

        Verifies that specified columns in a DataFrame are anonymized
        while preserving the DataFrame structure and other columns.
        """
        df = generate_fake_pii(n_records=10, seed=42)
        anonymizer = ToyAnonymizer()
        
        columns_to_anonymize = ["first_name", "last_name"]
        anonymized = anonymizer.anonymize_dataframe(df, columns_to_anonymize)
        
        # Values should be different
        assert not (anonymized["first_name"] == df["first_name"]).all()
        
        # But structure should be same
        assert len(anonymized) == len(df)
        assert set(anonymized.columns) == set(df.columns)
    
    def test_deanonymize_dataframe(self):
        """Test DataFrame de-anonymization round-trip.

        Verifies that a DataFrame can be anonymized and then
        deanonymized back to match the original data exactly.
        """
        df = generate_fake_pii(n_records=10, seed=42)
        anonymizer = ToyAnonymizer()
        
        columns = ["first_name", "last_name", "email"]
        
        anonymized = anonymizer.anonymize_dataframe(df, columns)
        deanonymized = anonymizer.deanonymize_dataframe(anonymized, columns)
        
        # Should match original
        for col in columns:
            pd.testing.assert_series_equal(
                deanonymized[col].reset_index(drop=True),
                df[col].reset_index(drop=True),
            )
    
    def test_get_mapping(self):
        """Test getting the mapping.

        Verifies that the anonymizer correctly tracks the mapping
        between original and anonymized values.
        """
        anonymizer = ToyAnonymizer()
        
        anonymizer.anonymize("value1")
        anonymizer.anonymize("value2")
        
        mapping = anonymizer.get_mapping()
        
        assert "value1" in mapping
        assert "value2" in mapping


class TestDemonstrateAnonymizationFailure:
    """Tests for the demonstration function."""
    
    def test_demonstrate_failure(self):
        """Test the demonstration shows round-trip works.

        Verifies that the demonstration function correctly shows
        how anonymization can be reversed, exposing original PII
        data from supposedly anonymized datasets.
        """
        original, anonymized, deanonymized = demonstrate_anonymization_failure(
            n_records=20, seed=42
        )
        
        # Check shapes match
        assert len(original) == len(anonymized) == len(deanonymized)
        
        # Check sensitive columns were processed
        sensitive_cols = ["first_name", "last_name", "email", "ssn"]
        for col in sensitive_cols:
            # Anonymized should differ from original
            assert not (anonymized[col] == original[col]).all()
            # Deanonymized should match original
            pd.testing.assert_series_equal(
                deanonymized[col].reset_index(drop=True),
                original[col].reset_index(drop=True),
            )

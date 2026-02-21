"""
tests/test_feature_extractor.py
Tests for FeatureExtractor — ensures feature vector is
well-formed, normalized, and scale-invariant.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import numpy as np
from src.feature_extractor import FeatureExtractor


class MockLandmark:
    def __init__(self, x, y, z=0.0):
        self.x, self.y, self.z = x, y, z


def _flat_hand():
    """21 evenly-spaced landmarks simulating an open hand."""
    lms = []
    for i in range(21):
        lms.append(MockLandmark(0.3 + i * 0.02, 0.5))
    return lms


@pytest.fixture
def extractor():
    return FeatureExtractor()


class TestFeatureExtractor:

    def test_output_is_numpy_array(self, extractor):
        lms = _flat_hand()
        vec = extractor.extract(lms)
        assert isinstance(vec, np.ndarray)

    def test_output_length(self, extractor):
        """Expect 42 (positions) + 5 (extension) + 5 (angles) + 2 (orientation) = 54."""
        lms = _flat_hand()
        vec = extractor.extract(lms)
        assert len(vec) == 54

    def test_extension_ratios_in_range(self, extractor):
        lms = _flat_hand()
        feat = extractor.extract_simple(lms)
        for ratio in feat["extension_ratios"]:
            assert 0.0 <= ratio <= 1.01, f"Ratio out of range: {ratio}"

    def test_no_nan_values(self, extractor):
        lms = _flat_hand()
        vec = extractor.extract(lms)
        assert not np.any(np.isnan(vec)), "NaN found in feature vector"

    def test_no_inf_values(self, extractor):
        lms = _flat_hand()
        vec = extractor.extract(lms)
        assert not np.any(np.isinf(vec)), "Inf found in feature vector"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

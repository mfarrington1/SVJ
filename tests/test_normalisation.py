"""
tests/test_normalisation.py
===========================
Tests for normalisation.selection_acceptance(): the fraction of generated
events behind a scan of pre-selected events, interpolated over the scan grid.

Each test names the property, anchor or edge it checks and the bug it catches.
Expected values are hand calculations.

No PYTHIA binary required.
"""

import numpy as np
import pytest

from normalisation import selection_acceptance

# Acceptance on a 2 x 2 grid; the first index runs over mZ, the second over rinv.
META = {
    'scan_axes': {'mZ': [1000.0, 2000.0], 'rinv': [0.2, 0.4]},
    'selection_acceptance': [[0.1, 0.3],
                             [0.5, 0.7]],
}


class TestSelectionAcceptance:

    def test_anchor_bilinear_values(self):
        """Anchors, by hand.  At the cell centre (1500, 0.3) the value is the mean of the four
        corners, (0.1 + 0.3 + 0.5 + 0.7) / 4 = 0.4.  At (1000, 0.25), on the mZ = 1000 edge a
        quarter of the way from rinv 0.2 to 0.4, it is 0.1 + 0.25 * (0.3 - 0.1) = 0.15.
        Catches a transposed table (first index taken as rinv), which gives
        0.1 + 0.25 * (0.5 - 0.1) = 0.2 at the second point while leaving the first at 0.4."""
        assert selection_acceptance({'mZ': 1500.0, 'rinv': 0.3}, META) == pytest.approx(0.4, abs=1e-12)
        assert selection_acceptance({'mZ': 1000.0, 'rinv': 0.25}, META) == pytest.approx(0.15, abs=1e-12)

    def test_property_grid_points_return_their_stored_value(self):
        """Property (1e-12): at a grid point the interpolation returns the stored acceptance.
        Catches an off-by-one in the axis lookup."""
        for m_index, m_zprime in enumerate(META['scan_axes']['mZ']):
            for r_index, r_inv in enumerate(META['scan_axes']['rinv']):
                acceptance = selection_acceptance({'mZ': m_zprime, 'rinv': r_inv}, META)
                assert acceptance == pytest.approx(META['selection_acceptance'][m_index][r_index], abs=1e-12)

    def test_property_scan_point_key_order_and_extra_keys_do_not_matter(self):
        """Property: the scan point is read by axis name, so the order of its keys and keys that
        are not scan axes (a derived or fixed parameter) change nothing.  Catches reading the
        point's values positionally."""
        scan_point = {'gq': 0.25, 'rinv': 0.25, 'mZ': 1000.0}
        assert selection_acceptance(scan_point, META) == pytest.approx(0.15, abs=1e-12)

    def test_edge_scan_without_a_selection_returns_none(self):
        """Edge: an ordinary scan has no 'selection_acceptance' in its meta; the answer is None,
        which the GUI reads as "do not rescale the rate".  Catches returning 0 or 1."""
        assert selection_acceptance({'mZ': 1500.0, 'rinv': 0.3}, {'scan_axes': META['scan_axes']}) is None
        assert selection_acceptance({'mZ': 1500.0}, {}) is None

    def test_edge_point_outside_the_grid_raises(self):
        """Edge: the acceptance is not extrapolated beyond the grid; a point outside raises.
        Catches a silent clamp or extrapolation to a negative acceptance."""
        with pytest.raises(ValueError):
            selection_acceptance({'mZ': 2500.0, 'rinv': 0.3}, META)

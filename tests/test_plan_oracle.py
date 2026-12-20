"""An independent reader for the synthetic one-seller-per-book scenarios."""

import pytest


def test_balanced_cannot_be_staffed()->None:
    case=load_case("S02")
    for left,right in (("X","Y"),("Y","X")):
        with pytest.raises(ValueError,match="ineligible"):
            validate(case,tuple((k,left if k in "AB" else right) for k in "ABCD"))

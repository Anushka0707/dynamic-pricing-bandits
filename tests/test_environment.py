import pandas as pd
import pytest

from dynamic_pricing_bandits.environment import DynamicPricingEnvironment


def test_missing_columns_are_reported() -> None:
    with pytest.raises(ValueError, match="missing required columns"):
        DynamicPricingEnvironment.validate_data(pd.DataFrame({"purchase_flag": [0, 1]}))

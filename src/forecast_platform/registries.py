from forecast_platform.preprocessing.drop_duplicates import drop_duplicates_step
from forecast_platform.preprocessing.sort_time import sort_by_time_step
from forecast_platform.preprocessing.validate_time_columns import (
    validate_time_columns_step,
)
from forecast_platform.preprocessing.filter_complete_targets import (
    filter_complete_targets_step,
)

from forecast_platform.features.calendar import create_calendar_features_step
from forecast_platform.features.cyclical import create_cyclical_features_step
from forecast_platform.features.horizon import add_horizon_feature_step
from forecast_platform.features.history_join import add_hourly_history_features_step
from forecast_platform.features.issue_history_join import (
    add_issue_history_features_step,
)
from forecast_platform.features.demand_features import add_demand_features_step
from forecast_platform.features.renewables_features import add_renewables_features_step
from forecast_platform.features.fuel_features import add_fuel_features_step

PREPROCESSING_STEPS = {
    "drop_duplicates": drop_duplicates_step,
    "sort_by_time": sort_by_time_step,
    "validate_time_columns": validate_time_columns_step,
    "filter_complete_targets": filter_complete_targets_step,
}


FEATURE_STEPS = {
    "create_calendar_features": create_calendar_features_step,
    "create_cyclical_features": create_cyclical_features_step,
    "add_hourly_history_features": add_hourly_history_features_step,
    "add_issue_history_features": add_issue_history_features_step,
    "add_demand_features": add_demand_features_step,
    "add_renewables_features": add_renewables_features_step,
    "add_fuel_features": add_fuel_features_step,
    "add_horizon_feature": add_horizon_feature_step,
}

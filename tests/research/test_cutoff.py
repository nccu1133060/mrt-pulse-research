import pandas as pd

import dataset


def test_cutoff_20_matches_the_v2_constants():
    late, before = dataset.cutoff_params(20)
    assert late == dataset.LATE_HOURS == {20, 21, 22, 23, 0, 1}
    assert before == pd.Timedelta(hours=4)


def test_cutoff_22_only_hides_hours_after_22():
    late, before = dataset.cutoff_params(22)
    assert late == {22, 23, 0, 1} and before == pd.Timedelta(hours=2)


def test_warning_issued_at_21_is_known_at_22_but_not_at_20():
    t = pd.DataFrame({"sea_issue": ["2024-07-23 21:00"], "sea_lift": ["2024-07-26 00:00"],
                      "land_issue": ["2024-07-23 23:00"], "land_lift": ["2024-07-26 00:00"]})
    d = pd.Series(pd.to_datetime(["2024-07-24"]))
    w20 = dataset.warnings_at_cutoff(d, cutoff_hour=20, table=t)
    w22 = dataset.warnings_at_cutoff(d, cutoff_hour=22, table=t)
    assert w20.sea_warning.iloc[0] == 0 and w22.sea_warning.iloc[0] == 1
    assert w22.land_warning.iloc[0] == 0                       # issued 23:00, after the 22:00 cutoff

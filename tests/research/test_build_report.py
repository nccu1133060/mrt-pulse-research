from research import build_report


def fake():
    m = {"站×時 WAPE": 6.2, "站×日 WAPE": 3.6, "全網×日 WAPE": 2.4, "全網×日 MAPE": 2.5,
         "日子類型": {"一般平日": 4.7, "颱風停班": 43.0}, "車站類型": {"通勤站": 5.0, "轉乘站": 6.0}}
    return {"folds": {"MAIN": {"指標": {"m1": {**m, "站×時 WAPE": 9.21}, "m4": m, "天數": {"一般平日": 200}}}}}


def test_model_table_carries_the_json_numbers():
    md = build_report.model_table(fake(), "MAIN", ["m1", "m4"])
    assert "| M1 依日子類型基準 | 9.21 |" in md
    assert "| M4 XGBoost | 6.2 |" in md


def test_breakdown_table_has_day_types_as_columns():
    md = build_report.breakdown_table(fake(), "MAIN", ["m4"], "日子類型")
    assert "一般平日" in md.splitlines()[0] and "43.0" in md

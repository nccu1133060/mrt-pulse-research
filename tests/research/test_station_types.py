import pandas as pd

from research.station_types import station_types


def test_transfer_by_lines_then_weekend_ratio():
    ratio = pd.Series({"頂溪": 0.8, "台北車站": 0.7, "BL板橋": 0.9, "Y板橋": 0.9, "動物園": 2.1, "淡水": 1.3, "七張": 0.75,
                       "廣慈/奉天宮": 0.8})
    t = station_types(ratio)
    assert t["台北車站"] == "轉乘站" and t["BL板橋"] == "轉乘站" and t["Y板橋"] == "轉乘站"
    assert t["動物園"] == "觀光站" and t["淡水"] == "觀光站"
    assert t["七張"] == "轉乘站"                         # Green main line + Xiaobitan branch
    assert t["廣慈/奉天宮"] == "通勤站"                   # single line, weekday-heavy
    assert t["頂溪"] == "通勤站"                          # Orange trunk: two OSM branches but one line

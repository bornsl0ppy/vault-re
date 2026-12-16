import io
import zipfile

import binance_archive


def test_hourly_ranges_come_from_the_archives_klines_and_are_cached_beside_the_closes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    blob = io.BytesIO()
    with zipfile.ZipFile(blob, "w") as z:
        z.writestr("FOOUSDT-1h-2024-01.csv", "open_time,open,high,low,close,volume,close_time,quote_volume\n"
                                             "3600000,1,2,0.5,1.5,10,7199999,15\n0,1,3,0.25,1,10,3599999,10\n")
    monkeypatch.setattr(binance_archive, "listing", lambda prefix, tag: [prefix + "FOOUSDT-1h-2024-01.zip"])
    monkeypatch.setattr(binance_archive, "fetch_all", lambda keys: [blob.getvalue()])
    bars = binance_archive.hourly_range("FOOUSDT")
    assert bars["open_time"].tolist() == [0, 3_600_000]
    assert bars["high"].tolist() == [3.0, 2.0] and bars["low"].tolist() == [0.25, 0.5]
    assert (tmp_path / "data" / "binance_um" / "1h_range" / "FOOUSDT.npz").exists()

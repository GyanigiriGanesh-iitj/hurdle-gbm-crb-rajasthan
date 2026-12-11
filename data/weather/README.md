# Weather & Meteorological Data Directory

Drop your weather / meteorological dataset files (CSV or Excel) in this folder:
`c:\Users\Admin\.gemini\antigravity-ide\scratch\pm25_forecasting_pipeline\data\raw\weather\`

---

## Supported File Formats:
* **Single Master CSV/Excel file** (e.g. `rajasthan_weather_data.csv` or `.xlsx`)
* **OR District-wise files** (e.g. `Jaipur_weather.xlsx`, `Kota_weather.xlsx`, etc.)
* **OR Nested Year/Month/Day archive** (ZIP format)

---

## Required / Recommended Columns:
| Parameter Name | Supported Column Headers in your file | Description | Units |
| :--- | :--- | :--- | :--- |
| **Date** | `Date`, `DATE`, `Timestamp`, or separate `Year`, `Month`, `Day` | Daily observation date | `YYYY-MM-DD` |
| **District / Station** | `District`, `Site`, `City`, `Station` | Rajasthan monitoring location | e.g. `Jaipur`, `Jodhpur`, `Kota` |
| **Wind Speed** | `WS`, `Wind_Speed`, `wind_speed_m_s`, `wind_spd` | Ground-level wind velocity | $m/s$ or $km/h$ |
| **Wind Direction** | `WD`, `Wind_Direction`, `wind_dir_deg`, `wind_dir` | Compass angle / wind angle | Degrees ($0^\circ - 360^\circ$) |
| **Relative Humidity** | `RH`, `Relative_Humidity`, `humidity_pct`, `humidity` | Atmospheric moisture content | Percentage ($0 - 100\%$) |
| **Ambient Temperature** | `TEMP`, `Temperature`, `ambient_temp_c`, `temp` | Surface air temperature | $^\circ\text{C}$ |

---

## How it will be merged:
Once you place your weather data here, the pipeline automatically merges the 3 weather variables (`WS`, `WD`, `RH`) with the 12 chemical emission species (`BC, CH4, CO, CO2, N2O, NH3, NMVOC, NOx, OC, PM10, PM2.5, SO2`) and active satellite fire counts, elevating the model to state-of-the-art predictive power!

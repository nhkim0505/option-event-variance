# Data

## Included

| File | Contents |
|---|---|
| `event_calendar.csv` | 930 events with announcement date and time, eve, reaction day, segment, overlaps, and source |
| `event_calendar_raw.csv` | Announcement dates before they are assigned to KRX trading days |
| `earnings_dart.csv` | Filing dates of preliminary earnings of Samsung Electronics and SK hynix (OpenDART) |

Columns of `event_calendar.csv`: `event_type`, `event_name`, `scheduled` (1 or 0), `announce_date_local`, `announce_tz`,
`announce_time_local`, `info_date_kst` (date on which the news reaches Korea), `timing`, `eve_day`, `reaction_day` (first
trading day on which the news can enter prices), `segment`, `n_types_same_day`, `same_day_types`, `source`, `note`.

## Not included: KOSPI 200 analysis

| Source | Access | Files created |
|---|---|---|
| KRX Open API, https://openapi.krx.co.kr | Free key; each service (options, futures, KOSPI indices) must be requested | `raw/{option,future,index}/`, `processed/*.csv.gz` |
| Bank of Korea ECOS, https://ecos.bok.or.kr/api | Free key | `processed/rates_daily.csv` (`cd91`, `msb91`, `ktb1y`, `ktb3y`, `kofr`) |
| U.S. Department of the Treasury, daily par yield curve | No key | `processed/rates_daily.csv` (`us_2y`, `us_3m`) |
| OpenDART, https://opendart.fss.or.kr | Free key; needed only to rebuild `earnings_dart.csv` | `earnings_dart.csv` |

Save each key as one line in `data/keys/krx_key.txt`, `data/keys/ecos_key.txt`, and `data/keys/dart_key.txt`. The scripts read
the keys from these files and never print them. `.gitignore` excludes the folder; do not publish it.

The analysis uses data from 4 January 2010 to 18 December 2026. A different end date changes the sample.

## Not included: S&P 500 comparison

Place the following files in `data/spx/` or pass another folder with `--data`.

| File | Contents |
|---|---|
| `clean/SPXW/YYYY-MM-DD.parquet` | One file per trading day, 3 January 2017 to 18 December 2026, with the last quotes up to 15:59 ET. Columns: `root` (`SPXW`), `expiry`, `cp` (`C` or `P`), `strike`, `bid`, `ask`. Source: Databento, OPRA consolidated feed (licensed) |
| `calendar.csv` | NYSE trading days; column `date` |
| `rates_continuous.csv` | Date in the first column and `DGS1MO`, `DGS3MO`, `DGS6MO`, `DGS1`, `DGS2` from FRED, converted to continuously compounded decimals, 2 ln(1 + y/200) |
| `spy_price.csv` | SPY from Yahoo Finance; columns `date`, `Open`, `High`, `Low`, `Close` (not adjusted for dividends), `Dividends` |
| `spx_index_price.csv` | Optional, used only for a check; columns `date`, `Close` |

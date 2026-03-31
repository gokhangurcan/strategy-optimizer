# Configuration

Konfigurasyon, `app/config.py` icindeki `RuntimeConfig` modelleri ile tipli sekilde yonetilir.

## 1) Dosya Yapisi

- `configs/base.yaml`: temel ayarlar
- `configs/walkforward.yaml`: walk-forward odakli override
- `configs/full_pipeline.example.yaml`: daha zengin ornek

Yukleme:

- `RuntimeConfig.from_yaml_files(base, override)`
- Merge davranisi: recursive `deep_merge` (override alanlari base ustune yazar)

## 2) RuntimeConfig Bolumleri

| Bolum | Aciklama |
|---|---|
| `data` | Veri kaynagi, sembol/timeframe, timezone, pathler |
| `features` | Indikator/event secimi, timestamp kolonu |
| `strategy_generation` | Template family secimi, max candidate, seed |
| `backtest` | Fee, slippage, leverage, position sizing, initial capital |
| `scoring` | Hard filter thresholdlari ve score agirliklari |
| `walkforward` | Train/test/step/fold parametreleri |
| `storage` | Sonuc saklama path/format |
| `experiments` | Deney run/report/checkpoint pathleri |
| `cache` | Cache pathleri |
| `logging` | Level, console/file log, rotation ayarlari |

## 3) Ornek Base Config

```yaml
data:
  source_path: data/ohlcv.csv
  source_type: csv
  symbol: BTCUSDT
  timeframe: 1h
  timezone: UTC

features:
  indicators: []
  events: []
  timestamp_column: timestamp

strategy_generation:
  families: [trend_continuation, breakout]
  max_candidates: 100
  random_state: 42

backtest:
  fees: 0.0004
  slippage_bps: 2.0
  leverage: 1.0
  position_sizing: fixed_fractional
  initial_capital: 10000.0
```

## 4) Onemli Alanlar

### data

- `source_path`: CSV/Parquet dosyasi
- `source_type`: `csv` veya `parquet`
- `symbol`, `timeframe`, `timezone`: pipeline genel baglami

### features

- `indicators`: bos ise orchestrator default set kullanir (`ema`, `rsi`, `atr`, `bollinger`)
- `events`: bos ise orchestrator default set kullanir (`swings`, `structure`, `bias`)

### strategy_generation

- `families`: template/family secimi
- `max_candidates`: toplam aday limit
- `random_state`: deterministic generation icin kritik

### scoring

- `min_trade_count`
- `min_profit_factor`
- `max_drawdown`
- `weights`:
  - `profitability`
  - `risk`
  - `consistency`
  - `robustness`
  - `sample_quality`

### walkforward

- `train_bars`, `test_bars`, `step_bars`, `folds`

## 5) Override Kullanimi

Ornek:

```bash
python scripts/run_walkforward.py --config configs/base.yaml --override configs/walkforward.yaml
```

`walkforward.yaml` sadece degisen alanlari icerebilir:

```yaml
walkforward:
  train_bars: 3000
  test_bars: 600
  step_bars: 300
  folds: 8
```

## 6) Validation ve Hata Davranisi

- Config dosyasi yoksa bos dict kabul edilir (kod defaultlari devreye girer).
- `PyYAML` yoksa `ConfigLoadError` olusur.
- Logger level gecersizse `LoggingSetupError` atilir.

## 7) Pratik Konfig Tavsiyeleri

- Ilk denemede kucuk `max_candidates` ve dusuk `folds` kullan.
- Reproducibility icin `random_state` sabit tut.
- Farkli deneyleri ayirmak icin `storage.root_dir` ve log dizinlerini ayrisir.

## 8) Bilinen Limitler

- Config semasi su an dataclass tabanli; schema-level strict validator (pydantic vb.) yok.
- Bazi modul defaultlari orchestrator icinde hard-coded fallback olarak kalir.


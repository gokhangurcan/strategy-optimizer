# Architecture

Bu dokuman, mevcut kod tabanindaki katmanlari ve bagimlilik akislarini ozetler.

## 1) Mimari Yaklasim

- Flat package yapisi kullanilir (her katman top-level klasorde).
- Katmanlar tek sorumluluk prensibine gore ayrilir.
- Orkestrasyon `app/main.py` uzerinden merkezi ve config-driven sekilde yapilir.
- Determinism ve no-lookahead yaklasimi hem model kontratlarinda hem engine imzalarinda zorlanir.

## 2) Katmanlar ve Sorumluluklar

| Katman | Dizin | Sorumluluk |
|---|---|---|
| Foundation | `app/` | Config, DI container, logger, ortak util/exceptions |
| Data | `data/` | OHLCV load, clean, validate, segment |
| Indicators | `indicators/` | Teknik indikator hesaplama ve registry |
| Price Action | `price_action/` | Yapisal event uretimi ve registry |
| Features | `features/` | Unified feature table build + in-memory/disk store |
| Strategies | `strategies/` | Template/domain modelleri + candidate generation |
| Backtest | `backtest/` | Deterministic bar-by-bar execution |
| Evaluation | `evaluation/` | Metrics, hard quality filter, weighted score |
| Evolution | `evolution/` | Selection, elite/survivor, N+1 population uretimi |
| Regime | `regime/` | Regime labels, summary, compatibility |
| Adaptation | `adaptation/` | Active pool, reranking, continuous evaluation |
| Walkforward | `walkforward/` | Split-run-report arastirma dongusu |
| Storage | `storage/` | File/JSONL + SQLite persistence |
| Interface | `scripts/` | Stage bazli ve full pipeline CLI girisleri |
| Quality | `tests/` | Layer bazli smoke/unit testler |

## 3) Bagimlilik Akisi (Tek Yon)

1. `data` temiz ve segmentlenmis zaman serisi uretir.
2. `indicators` + `price_action`, `features` icin kolon/event uretir.
3. `features` unified feature table olusturur.
4. `strategies` aday strateji seti uretir.
5. `backtest` adaylari fold bazli calistirir.
6. `evaluation` metrik + skor + hard filter uygular.
7. `evolution` selection ve yeni populasyon olusturur.
8. `regime` rejim etiketleri/uyumluluk hesaplar.
9. `adaptation` active pool ve surekli degerlendirme kararlarini verir.
10. `walkforward` bu sureci kaydirilan pencerelerde tekrarlar.
11. `storage` artifact ve sonuclari kalicilar.
12. `app` + `scripts` asamalari orkestre eder.

## 4) Cekirdek Kontratlar

Onemli veri modelleri:

- `data.models.DataSlice`
- `features.models.FeatureTable`
- `strategies.models.StrategyConfig`, `CandidateStrategy`
- `backtest.models.BacktestResult`, `TradeResult`
- `evaluation.models.EvaluationResult`, `MetricSet`, `ScoreCard`
- `evolution.models.SelectionResult`, `EvolutionResult`
- `regime.models.RegimeDetectionResult`, `RegimeCompatibility`
- `adaptation.models.ActivePoolResult`, `ContinuousEvaluationResult`
- `walkforward.models.WalkForwardFoldResult`
- `storage.models.StrategyResultRecord`

Bu modeller arasi net sinirlar, moduller arasi entegrasyonu basit tutar.

## 5) Orkestrasyon Katmani

Ana orchestration:

- `app/main.py::StrategyOptimizerOrchestrator`
- `app/container.py::AppContainer`

`AppContainer` config'den servisleri wire eder, orchestrator 16 asamayi sabit sirada calistirir ve stage summary/log uretir.

## 6) Leakage ve Lookahead Koruma Noktalari

- Data segmentlerde `train` ve `test` ayri tutulur (`DataSlice`).
- Backtest sadece `test_df` + `asof_timestamp` limitinde calisir.
- Indicator/price_action hesaplarinda `asof_timestamp` ile future satirlar korunur.
- Walk-forward runner `test_end > asof` foldlarini atlar.

## 7) Persistence Mimarisi

Pratik iki kanal vardir:

- `storage/file_store.py`: hizli JSONL append/read (cozumu basit).
- `storage/db.py` + store katmanlari: SQLite tabanli daha yapisal kalicilik.

Bu yaklasim hem hizli prototip hem de sonradan DB-odakli genisleme imkani verir.

## 8) Neden Bu Mimari Pratik?

- Moduler ama asiri soyut degil.
- Her faz tek tek script ile calistirilabilir.
- Kontratlar test yazmayi kolaylastirir.
- Config override modeli (`base + override`) arastirma iterasyonunu hizlandirir.


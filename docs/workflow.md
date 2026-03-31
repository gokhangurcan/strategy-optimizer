# Workflow

Bu dokuman, sistemin pratik calisma akisina odaklanir.

## 1) Full Pipeline Akisi

Ana akisi `app/main.py` icindeki orchestrator yurutur:

1. `run_data_loading`
2. `run_data_clean_validate`
3. `run_segmentation`
4. `run_feature_build`
5. `run_strategy_generation`
6. `run_filtering`
7. `run_backtest_batch`
8. `run_evaluation`
9. `run_quality_filters`
10. `run_selection`
11. `run_save_results`
12. `run_evolution`
13. `run_new_population`
14. `run_regime_update`
15. `run_active_pool_update`
16. `run_continuous_evaluation`

Her asama `PipelineRunState` uzerinden girdileri alir ve ciktisini state'e yazar.

## 2) Asama Bazli Girdi/Cikti Ozetleri

### 2.1 Data Hazirlama

- Girdi: `RuntimeConfig.data`, ham OHLCV dosyasi
- Cikti: `DataPreparationResult`, `ValidationReport`, `DataSlice[]`

### 2.2 Feature Build

- Girdi: temiz OHLCV + indicator/event secimleri
- Cikti: `FeatureTable`

### 2.3 Strategy Generation + Filtering

- Girdi: template registry + parameter space
- Cikti: `CandidateStrategy[]` (dedup ve temel filtre uygulanmis)

### 2.4 Backtest

- Girdi: `CandidateStrategy`, `FeatureTable`, `DataSlice`, `asof_timestamp`
- Cikti: `BacktestResult[]` (trade log, equity, drawdown)

### 2.5 Evaluation + Selection

- Girdi: `BacktestResult[]`
- Cikti: `EvaluationResult[]`, `SelectionResult`

### 2.6 Evolution + Regime + Adaptation

- Girdi: selection + evaluation history + regime labels
- Cikti: `EvolutionResult`, `RegimeDetectionResult`, `ActivePoolResult`, `ContinuousEvaluationResult`

## 3) Script Bazli Calistirma Akislari

Parca parca calistirma:

- Feature build: `scripts/run_feature_build.py`
- Generation: `scripts/run_generation.py`
- Backtest batch: `scripts/run_backtest_batch.py`
- Evaluation: `scripts/run_evaluation.py`
- Evolution cycle: `scripts/run_evolution_cycle.py`
- Regime update: `scripts/run_regime_update.py`
- Full run: `scripts/run_full_pipeline.py`

Ornek:

```bash
python scripts/run_full_pipeline.py --config configs/base.yaml --asof 2026-03-01T00:00:00Z
```

## 4) Walk-Forward Arastirma Akisi

`scripts/run_walkforward.py` su adimlari uygular:

1. Config yukle (`base + override`)
2. Data hazirla
3. Walk-forward split olustur
4. Fold bazli evaluate et
5. OOS report ve summary olustur

Varsayilan override: `configs/walkforward.yaml`.

## 5) Loglama ve Hata Yonetimi

- Logger merkezi: `app/logger.py`
- Full run icinde stage bazli try/except vardir.
- Bir asama fail olursa orchestrator stage numarasiyla hatayi raporlar ve run sonlanir.

## 6) Tipik Arastirma Rutini

1. `configs/base.yaml` uzerinde data + features + generation ayarlarini netlestir.
2. `run_feature_build` ile feature kolonlarini dogrula.
3. `run_generation` ve `run_backtest_batch` ile ilk aday setini test et.
4. `run_evaluation` ile filter/score etkisini gozden gecir.
5. `run_evolution_cycle` ile yeni populasyon olustur.
6. `run_regime_update` ve `run_walkforward` ile OOS guvenilirligi kontrol et.

## 7) Bilinen Is Akisi Limitleri

- `StrategyOptimizerPipeline.run_once()` v0'da placeholder.
- Walk-forward runner, pipeline `run_once` tamamlanmadiysa fallback OOS metrikleri kullanabilir.
- Bazi asamalar practical defaultlar ile calisir; production tuning ayri faz gerektirir.


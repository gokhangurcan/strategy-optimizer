# Strategy Optimizer

Moduler ve config-driven bir quantitative research platform iskeleti.

Bu proje, OHLCV verisinden baslayip feature uretimi, strategy generation, backtest, evaluation, selection/evolution, regime/adaptation ve walk-forward arastirma dongusune kadar tam bir pipeline saglar.

## Proje Amaci

- Reusable ve test edilebilir bir strategy optimization altyapisi sunmak
- Data leakage ve lookahead bias riskini azaltan zaman-yonlu kontratlar kullanmak
- Arastirma ve production gecisini kolaylastiran moduler mimari kurmak

## Hizli Baslangic

### Gereksinimler

- Python 3.11+
- `pandas`
- `PyYAML`
- Opsiyonel: `pyarrow` veya `fastparquet` (Parquet I/O icin)
- Opsiyonel: `pytest` (pytest tabanli test dosyalari icin)

### Kurulum (ornek)

```bash
python -m venv .venv
.venv\Scripts\activate
pip install pandas pyyaml pytest pyarrow
```

### Ilk Calistirma

```bash
python scripts/run_full_pipeline.py --config configs/base.yaml
```

Sadece belirli asamalar:

```bash
python scripts/run_feature_build.py --config configs/base.yaml
python scripts/run_generation.py --config configs/base.yaml
python scripts/run_backtest_batch.py --config configs/base.yaml
python scripts/run_evaluation.py --config configs/base.yaml
python scripts/run_evolution_cycle.py --config configs/base.yaml
python scripts/run_regime_update.py --config configs/base.yaml
python scripts/run_walkforward.py --config configs/base.yaml --override configs/walkforward.yaml
python scripts/run_dashboard.py --config configs/base.yaml --host 127.0.0.1 --port 8765
```

## Moduller

- `app/`: config, container, logger, orchestrator
- `data/`: load, clean, validate, segment
- `indicators/`: teknik indikatorlar ve registry
- `price_action/`: event uretimi ve registry
- `features/`: unified feature table ve feature store
- `strategies/`: template/domain modelleri ve generator
- `backtest/`: deterministic execution engine
- `evaluation/`: metrikler, hard filters, score
- `evolution/`: selection, elite/survivor, mutation/crossover
- `regime/`: regime detection ve compatibility
- `adaptation/`: active pool ve continuous evaluation
- `walkforward/`: split-run-report arastirma dongusu
- `storage/`: file/jsonl + sqlite persistence katmani
- `scripts/`: CLI entrypointleri
- `tests/`: layer bazli unit/smoke testler

## Pipeline Asamalari (Orchestrator)

`app/main.py` icindeki `StrategyOptimizerOrchestrator.run_full_pipeline()` su 16 asamayi calistirir:

1. data_load
2. data_clean_validate
3. segment
4. feature_build
5. strategy_generation
6. filtering
7. backtest
8. evaluation
9. quality_filters
10. selection
11. save_results
12. evolution
13. new_population
14. regime_detection
15. active_pool_update
16. continuous_evaluation

## Config Dosyalari

- `configs/base.yaml`: ana runtime ayarlari
- `configs/walkforward.yaml`: walk-forward override
- `configs/full_pipeline.example.yaml`: daha genis bir ornek

## Test

Unittest tabanli mevcut testler:

```bash
python -m unittest discover -s tests -p "test_*.py" -q
```

Pytest testleri:

```bash
python -m pytest tests -q
```

## Gelistirme Notlari

- Public API'lerde type hints kullanilir.
- Cogu modul deterministic davranis hedefler (`random_state` kullanimi, sirali isleme).
- Registry + service yaklasimi ile yeni indikator, event veya template eklemek kolaydir.

## Bilinen Limitler

- `StrategyOptimizerPipeline.run_once()` v0 iskelette `NotImplementedError` doner.
- Script tabanli orchestration aktif; asamalarin bazilarinda halen placeholder/fallback davranislari vardir.
- Tam production-grade execution/model calibration bu asamada kapsam disindadir.

## Detayli Dokumanlar

- [Architecture](docs/architecture.md)
- [Workflow](docs/workflow.md)
- [Configuration](docs/configuration.md)
- [Research Usage](docs/research_usage.md)

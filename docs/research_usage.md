# Research Usage

Bu dokuman, projeyi arastirma odakli gunluk kullanim icin pratik adimlarla anlatir.

## 1) Tipik End-to-End Senaryo

1. Config ayarlarini yap (`configs/base.yaml`).
2. Feature build calistir, kolonlari kontrol et.
3. Strategy generation + filtering calistir.
4. Backtest batch al.
5. Evaluation ve quality filter raporunu incele.
6. Selection/evolution ile yeni nesil adaylari uret.
7. Regime + active pool guncelle.
8. Continuous evaluation ile strateji durum kararlarini al.

Tek komut:

```bash
python scripts/run_full_pipeline.py --config configs/base.yaml --asof 2026-03-01T00:00:00Z
```

## 2) Parca Parca Calisma Komutlari

### Feature build

```bash
python scripts/run_feature_build.py --config configs/base.yaml
```

### Generation

```bash
python scripts/run_generation.py --config configs/base.yaml
```

### Backtest batch

```bash
python scripts/run_backtest_batch.py --config configs/base.yaml
```

### Evaluation

```bash
python scripts/run_evaluation.py --config configs/base.yaml
```

### Evolution cycle

```bash
python scripts/run_evolution_cycle.py --config configs/base.yaml
```

### Regime + active pool

```bash
python scripts/run_regime_update.py --config configs/base.yaml
```

## 3) Walk-Forward Arastirma

```bash
python scripts/run_walkforward.py --config configs/base.yaml --override configs/walkforward.yaml
```

Beklenen ozet loglari:

- fold sayisi
- ortalama OOS return
- cumulative OOS return
- positive OOS ratio

## 4) Cikti ve Artifactler Nerede?

- Sonuclar: `artifacts/results/` (`FileResultStore` JSONL)
- Loglar: `artifacts/logs/`
- Feature persist kullanildiginda hedef dosya ve `.meta.json`

Not: SQLite store katmani da mevcut; ihtiyaca gore store secimi genisletilebilir.

## 5) Determinism ve Reproducibility

Deterministic kosu icin:

- `strategy_generation.random_state` sabit olsun
- Ayni data snapshot ve ayni `asof` kullanilsin
- Ayni config + ayni kod revizyonu korunsun

## 6) Gelistirme Notlari

- Yeni indikator/event eklerken registry kaydi unutulmamalidir.
- Strategy template degisikligi generator filtreleriyle birlikte dusunulmelidir.
- Backtest tarafinda no-lookahead icin sadece fold test bolumu kullanilir.
- Evaluation hard filter thresholdlari strategy sayisini cok etkiler; kademeli tuning yap.

## 7) Bilinen Limitler

- Bazi workflowlar fallback metriklerle ilerleyebilir (ozellikle pipeline placeholder durumlari).
- Production deployment, scheduler, monitoring, alerting gibi operasyonel katmanlar bu repoda temel seviyededir.
- Tum domain kurallari final degildir; arastirma fazina uygun olarak genisletilebilir yapida tutulmustur.


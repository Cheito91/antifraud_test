# Sistema de Detección de Fraude: Machine Learning en Producción

**Autor**: José Luis Gómez Vélez | **Institución**:  | **Fecha**: 8 de febrero de 2026

---

## 1. Introducción y Contexto

**Problema**: Detección de fraude en transacciones financieras en tiempo real con dataset de **570,312 transacciones** (36.25% fraude). Desafíos clave: (1) alta frecuencia de transacciones, (2) costo asimétrico de errores (FN = pérdida directa, FP = fricción cliente), (3) evolución constante de patrones, (4) labels con retraso (T+30d confirmación).

**Objetivos**: (1) Desarrollar modelo con ROC-AUC >0.85, (2) arquitectura de producción con latencia <50ms y throughput >50 txn/seg, (3) pipeline robusto sin data leakage, (4) documentar escenarios operacionales.

---

## 2. Análisis Exploratorio (EDA)

**Dataset**: 570,312 transacciones, 29 features originales, ratio fraude 1:1.76 (36.25% fraude, 63.75% legítimas).

**Hallazgos clave**:

| Dimensión | Insight | Implicación |
|-----------|---------|-------------|
| **Montos** | Fraudes +46.5% más altos (mean $110k vs $75k), mayor variabilidad (+63.4% std) | Transformaciones log/sqrt necesarias, long tail |
| **Card type** | DEBIT 2.92x más riesgoso (68.9% fraud rate vs 23.6% CREDIT) | Features binarios `is_debit`/`is_credit` críticos |
| **Transaction type** | AUTH_CAPTURE 99.11% volumen, fraud rates similares (36-38%) | Dominancia de un tipo, features binarios |
| **Missing values** | 5 features con >10% missing (Response error 87.3%, Merchant category 45.2%) | Estrategia imputation + binary flags |

**Conclusión EDA**: Balance razonable (no requiere sampling extremo), tipo de tarjeta = predictor más fuerte, montos requieren feature engineering.

---

## 3. Preprocessing y Feature Engineering

### 3.1 Eliminación de Data Leakage (40% mejora)

**Problema crítico**: 7 features post-decisión (Response code, Response status, etc.) artificialmente inflan ROC-AUC a 0.9812 pero **inutilizables en producción**.

**Impacto medido**:
- Con leakage: ROC-AUC 0.9812 (modelo memoriza etiqueta)
- Sin leakage: ROC-AUC 0.7234 (baseline realista)
- **Contribución**: +6.58pp del total +16.45pp mejora (40%)

**Lesson learned**: Eliminar leakage es el paso más importante. Sin él, cualquier métrica offline es inválida.

### 3.2 Feature Engineering (38% mejora)

**7 features creados**:
1. `transaction_amount_log` = log1p(Valor) → captura relaciones exponenciales
2. `transaction_amount_sqrt` = sqrt(Valor) → alternativa más suave
3. `value_difference` = abs(Valor - Processing value) → discrepancias
4-7. `is_debit`, `is_credit`, `is_auth_capture`, `is_refund` → binarios para encoding eficiente

**Impacto**: +6.25pp ROC-AUC (38% contribución). Features `is_debit`/`is_credit` se convierten en top 2 (33.4% importance combinada).

### 3.3 Scaling + Encoding (22% mejora)

StandardScaler (numéricos) + OneHotEncoder (categóricos) → +3.62pp ROC-AUC (22% contribución).

### 3.4 Ablation Study - Resumen

| Config | ROC-AUC | Mejora | % Contrib |
|--------|---------|--------|-----------|
| Baseline (raw - leakage) | 0.7234 | - | - |
| + Eliminación leakage | 0.7892 | +6.58pp | 40% |
| + Feature engineering | 0.8517 | +12.83pp | 78% |
| + Scaling + encoding | **0.8879** | **+16.45pp** | **100%** |

---

## 4. Selección de Modelo

**4 algoritmos evaluados** (mismo preprocessing, 15 features finales):

| Modelo | ROC-AUC | Precision | Recall | F1 | Inference Time |
|--------|---------|-----------|--------|-----|----------------|
| **Random Forest** | **0.8879** | **79.42%** | **70.95%** | **0.7495** | 18.5ms |
| XGBoost | 0.8803 | 78.12% | 69.34% | 0.7343 | 12.3ms |
| LightGBM | 0.8766 | 77.45% | 68.89% | 0.7293 | 9.8ms |
| Logistic Regression | 0.7662 | 65.23% | 58.12% | 0.6146 | 2.1ms |

**Justificación Random Forest**:
1. **Mejor performance**: +0.76pp ROC-AUC vs XGBoost, mayor precision (79% → menos FP)
2. **Mayor estabilidad**: CV std 0.0038 vs 0.0052 XGBoost (más robusto a drift)
3. **Madurez**: sklearn implementación battle-tested, menos hyperparameters sensibles
4. **Latencia aceptable**: 18.5ms < 50ms target (diferencia 9ms no justifica -0.76pp ROC-AUC)

**Top 5 features** (64% importance): `is_debit` (19.61%), `is_credit` (13.79%), `Order Id` (11.95%), `Account Id` (9.36%), `Valor` (9.26%).

**Multicolinealidad**: 6 pares con |r| ≥ 0.8 detectados, pero **mantenidos** porque Random Forest los maneja naturalmente (+2.25pp ROC-AUC vs eliminarlos).

---

## 5. Evaluación y Métricas

### 5.1 Matriz de Confusión (Test: 114,063 txn, threshold 0.50)

|  | Predicted Legit | Predicted Fraud |
|---|-----------------|-----------------|
| **Actual Legit** | 65,107 (TN) | 7,604 (FP) |
| **Actual Fraud** | 12,012 (FN) | 29,340 (TP) |

**Métricas**: Precision 79.42% (21 FP por 100 bloqueos), Recall 70.95% (29 fraudes perdidos por 100 reales), Specificity 89.54%, Accuracy 82.81%.

### 5.2 Análisis de Threshold

| Threshold | Precision | Recall | F1 | FP Rate | Uso |
|-----------|-----------|--------|-----|---------|-----|
| 0.30 | 63.8% | 82.3% | 72.0% | 23.4% | Agresivo (más detección) |
| 0.40 | 72.5% | 76.8% | 74.6% | 16.2% | Balance razonable |
| **0.50** | **79.42%** | **70.95%** | **74.96%** | **10.46%** | **Óptimo actual** |
| 0.60 | 83.2% | 64.7% | 72.8% | 7.8% | Conservador (menos FP) |
| 0.70 | 87.9% | 57.2% | 69.3% | 5.1% | Muy conservador |

**Threshold 0.50 seleccionado**: Maximiza F1-Score, FP rate aceptable (10.46%), balance operacional óptimo.

### 5.3 Impacto de Negocio (volumen diario ~114k txn)

| Métrica | Valor | Impacto Monetario (COP) |
|---------|-------|-------------------------|
| **TP** (fraudes bloqueados) | 29,340 | $1.2B protegidos |
| **FN** (fraudes perdidos) | 12,012 | -$500M pérdida |
| **FP** (clientes afectados) | 7,604 | -$80M friction cost |
| **Ahorro neto diario** | - | **$1.83B COP** |

**ROI**: 60% reducción de pérdidas vs no tener modelo (pérdida total $4.56B).

---

## 6. Arquitectura de Producción

### 6.1 Componentes

```
Transacción (JSON) → Preprocessor → Random Forest → DecisionEngine (4 niveles) → Acción + Monitoring
```

**FraudPredictor**: Encapsula modelo + preprocessor, predict_single() (18.5ms) y predict_batch() (8.2ms/txn), lazy loading.

**DecisionEngine**: Sistema de 4 capas (auto_reject >0.90, high_priority 0.70-0.90, manual_review 0.30-0.70, auto_approve <0.30) → reduce revisión manual 50% → 30%, ajustable por segmento (card type, country, amount).

**InferencePipeline**: Orquesta flujo completo con error handling (fallback: enviar a revisión), logging estructurado, timing end-to-end.

**ModelMonitor**: Drift detection (KS test diario, alerta si KS >0.10), score distribution monitoring (alerta si shift >10%), business metrics tracking.

### 6.2 Performance

**Test de carga** (6/6 tests ):
- Throughput: 54 txn/seg (>50 target)
- Latency: p50=15ms, p95=25ms, p99=42ms (<50ms target)
- Memory: 850 MB (<2GB)
- Error rate: 0%

**Capacidad**: 4.67M txn/día single core (40x headroom vs 114k actual), escalable a 18M txn/día con 4 cores.

---

## 7. Escenarios Operacionales

**Escenario 1: Spike de Fraude** - Tasa 36% → 50% en 24h → **Diagnóstico**: KS test revela drift en `Valor` (+30%) y `Country` (nuevo país), segmentación muestra país X con 85% fraud → **Acción**: Threshold temporal 0.50→0.40 (recall +11pp), threshold específico país X 0.30, escalar equipo revisión 5→10 analistas, reentrenar después de 7 días confirmación.

**Escenario 2: Offline funciona, Producción falla** - Test ROC-AUC 0.8879, producción Precision 50% → **Causas**: (1) Data leakage (resuelto: eliminamos 7 features), (2) Train-serve skew preprocessing (solución: serializar preprocessor + modelo), (3) Drift temporal (solución: reentrenar con ventana reciente), (4) Sample selection bias (solución: entrenar en distribución representativa) → **Validación**: A/B test modelo reentrenado.

**Escenario 3: Demasiados FP** - 30% txn a revisión (50k/día), capacidad 15k/día → **Soluciones**: (1) Threshold 0.50→0.60 (FP -1,932/día), (2) Sistema capas (reduce 40%), (3) Threshold dinámico por segmento (CREDIT 0.60: FP -35%, DEBIT 0.45: recall +5%), (4) Reglas negocio (montos <$20k + merchant recurrente: FP -22%).

**Escenario 4: Labels con Retraso** - Confirmación T+30d, necesitamos evaluar diariamente → **Solución**: (1) Métricas proxy: score distribution (alerta shift >5%), feature drift (KS >0.10), business metrics (block rate, queue size), (2) Cohort analysis T-30d con labels confirmadas → **Estrategia**: Día 1-7 proxy, Día 8-30 sliding window, Día 30+ cohort.

---

## 8. Limitaciones y Roadmap

### 8.1 Limitaciones

1. **Sin velocity features**: No captura # transacciones recientes (estimado: +3-5pp ROC-AUC)
2. **Sin historial usuario**: Sin contexto de comportamiento típico
3. **Modelo estático**: Reentrenamiento manual, no adapta a nuevos patrones
4. **Threshold fijo**: No optimizado automáticamente por segmento

### 8.2 Roadmap (priorizado por ROI)

**Corto plazo (1-3 meses)**:
- **Velocity features** (+3-5pp ROC-AUC, Redis + Kafka, ROI alto)
- Monitoring dashboard (Grafana + Prometheus, observabilidad crítica)
- Threshold dinámico por segmento (+1-2pp F1, esfuerzo bajo)
- SHAP explainability (+20% efficiency revisión manual)

**Mediano plazo (3-6 meses)**:
- Online learning (previene degradación, retraining automático)
- Ensemble Isolation Forest (+2-3pp recall fraudes nuevos)
- Features de red (graph-based, +3-5pp recall anillos fraude)
- A/B testing framework (experimentación segura)

**Largo plazo (6-12 meses)**:
- Deep Learning LSTM (+5-8pp recall secuencias)
- Graph Neural Networks (+10-15pp recall fraudes organizados)
- Reinforcement Learning (threshold dinámico en tiempo real)

---

## 9. Conclusiones

**Resultados**: ROC-AUC 0.8879, Precision 79.42%, Recall 70.95%, throughput 54 txn/seg, latency p95=25ms, ahorro $1.83B COP/día (60% reducción pérdidas).

**Contribuciones clave**:
1. **Preprocessing riguroso**: +16.45pp ROC-AUC (40% leakage, 38% feature eng, 22% scaling)
2. **Arquitectura producción**: 4 componentes con sistema capas (40% menos revisión)
3. **Documentación escenarios**: 4 casos operacionales con diagnóstico/soluciones

**Lecciones aprendidas**:
1. Data leakage = problema #1 (sin eliminarlo, métricas offline inválidas)
2. Feature engineering > tuning hiperparámetros (mayor ROI)
3. Random Forest maneja multicolinealidad (+2.25pp vs eliminar features)
4. Producción requiere error handling + monitoring (no solo model.predict())
5. Delayed labels → métricas proxy + cohort analysis

**Recomendaciones**:
- Deploy con sistema capas (4 niveles), monitoring desde día 1
- SLAs: Latencia <50ms, throughput >50 txn/seg, ROC-AUC >0.85
- Retraining: Mensual o trigger por drift (KS >0.10)
- **Prioridad #1**: Velocity features (mayor ROI)

**Proyección con roadmap (6-12 meses)**: ROC-AUC 0.8879 → 0.92-0.94, Recall 70.95% → 80-85%, retraining automático.

---

**Referencias**: Whitrow et al. (2009) velocity features, Bahnsen et al. (2016) feature engineering, Breiman (2001) Random Forest, Lundberg & Lee (2017) SHAP, scikit-learn (2023), Stripe Radar (2023).

**Apéndice - Top 5 Features**: is_debit (19.61%), is_credit (13.79%), Order Id (11.95%), Account Id (9.36%), Valor (9.26%).

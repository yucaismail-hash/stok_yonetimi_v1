# Sim_Stok_Core.py - Temel simülasyon sınıfları
import pandas as pd
import numpy as np
from scipy import stats
from scipy.optimize import minimize, differential_evolution
from scipy.linalg import cholesky
import warnings
warnings.filterwarnings('ignore')

import json
import os
from collections import defaultdict
from datetime import datetime, timedelta

import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # GUI olmadan çalışabilmesi için
import seaborn as sns

import copy

# Zaman serisi için
try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.stattools import acf, pacf
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False
    print("statsmodels kütüphanesi yüklü değil. Basit tahmin yöntemleri kullanılacak.")

# HMM için
try:
    from hmmlearn import hmm
    HMMLEARN_AVAILABLE = True
except ImportError:
    HMMLEARN_AVAILABLE = False
    print("hmmlearn kütüphanesi yüklü değil. Basit rejim modeli kullanılacak.")

# Em_Stok.py'den AI sistemini import ediyoruz
try:
    from Em_Stok import ComprehensiveAIEmniyetStoku
except ImportError:
    print("Em_Stok.py bulunamadı. Basit bir AI sistemi kullanılacak.")
    class ComprehensiveAIEmniyetStoku:
        def __init__(self):
            pass


#Parametrelerin improt edilmesi
from dataclasses import dataclass, field, asdict
from typing import Dict, Any, Tuple, Optional

@dataclass
class SimulationTuningConfig:
    """
    Simülasyon tuning parametreleri (tek noktadan yönetim).
    Her parametre için:
      - default değer
      - ideal aralık (min,max)
      - açıklama
    """
    # --- Service level ---
    target_service_level: float = 0.95     # İdeal: 0.93 - 0.97
    max_service_level: float = 0.97        # İdeal: 0.95 - 0.99 (operasyonel tavan öneri: 0.97)

    # --- Tail risk ---
    tail_risk_factor: float = 1.30         # İdeal: 1.10 - 1.60  (2.0+ agresif)
    tail_risk_min: float = 1.00            # İdeal: 1.00 - 1.30
    tail_risk_max: float = 1.60            # İdeal: 1.40 - 1.80

    # --- Multiplier clamp (AI/Seasonal/Historical birleşimi) ---
    ai_multiplier_min: float = 0.70        # İdeal: 0.50 - 0.90
    ai_multiplier_max: float = 1.60        # İdeal: 1.30 - 1.80

    combined_multiplier_min: float = 0.70  # İdeal: 0.50 - 0.90
    combined_multiplier_max: float = 1.80  # İdeal: 1.50 - 2.20

    # --- Demand outlier yönetimi ---
    use_outlier_cap: bool = True
    winsorize_p: float = 0.95              # İdeal: 0.90 - 0.98 (üst kuyruk kırpma yüzdesi)
    # Alternatif IQR cap (istersen sonra): median + k*IQR
    use_iqr_cap: bool = False
    iqr_k: float = 3.0                     # İdeal: 2.0 - 4.0

    # --- EOQ/ROP politika limitleri (coverage bazlı) ---
    max_eoq_coverage_weeks: float = 6.0    # İdeal: 4 - 10 hafta (çok artarsa stok şişer)
    max_initial_stock_coverage_weeks: float = 8.0  # İdeal: 4 - 12 hafta

    # --- Adaptive SS tuning ---
    adaptive_review_period: int = 4        # İdeal: 2 - 8 hafta
    adaptive_inc_rate: float = 0.08        # İdeal: 0.03 - 0.15
    adaptive_dec_rate: float = 0.03        # İdeal: 0.01 - 0.08
    adaptive_rop_max_multiplier: float = 1.50  # İdeal: 1.2 - 2.0

    # İdeal aralıklar metadata (UI/rehber için)
    ranges: Dict[str, Tuple[Optional[float], Optional[float], str]] = field(default_factory=lambda: {
        "target_service_level": (0.93, 0.97, "Hedef servis seviyesi (operasyonel öneri)"),
        "max_service_level": (0.95, 0.99, "Servis seviyesi üst tavan (0.97 önerilir)"),
        "tail_risk_factor": (1.10, 1.60, "Tail risk çarpanı (2.0+ çok agresif)"),
        "tail_risk_min": (1.00, 1.30, "Tail risk minimum clamp"),
        "tail_risk_max": (1.40, 1.80, "Tail risk maximum clamp"),
        "ai_multiplier_min": (0.50, 0.90, "AI multiplier alt sınır"),
        "ai_multiplier_max": (1.30, 1.80, "AI multiplier üst sınır"),
        "combined_multiplier_min": (0.50, 0.90, "Birleşik multiplier alt sınır"),
        "combined_multiplier_max": (1.50, 2.20, "Birleşik multiplier üst sınır"),
        "winsorize_p": (0.90, 0.98, "Outlier kırpma yüzdesi (üst kuyruk)"),
        "iqr_k": (2.0, 4.0, "IQR cap katsayısı"),
        "max_eoq_coverage_weeks": (4.0, 10.0, "EOQ maksimum coverage (hafta)"),
        "max_initial_stock_coverage_weeks": (4.0, 12.0, "Başlangıç stok maksimum coverage (hafta)"),
        "adaptive_review_period": (2, 8, "Adaptive SS güncelleme periyodu (hafta)"),
        "adaptive_inc_rate": (0.03, 0.15, "Adaptive ROP artırma oranı"),
        "adaptive_dec_rate": (0.01, 0.08, "Adaptive ROP azaltma oranı"),
        "adaptive_rop_max_multiplier": (1.2, 2.0, "Adaptive ROP max = base_rop * katsayı"),
    })

    def clamp(self) -> None:
        """Parametreleri güvenli aralıklara clamp eder (yanlış girişten korur)."""
        def _clamp(v, lo, hi):
            if v is None:
                return v
            return max(lo, min(hi, v))

        # service level
        self.target_service_level = _clamp(self.target_service_level, 0.80, 0.995)
        self.max_service_level = _clamp(self.max_service_level, 0.80, 0.999)
        if self.max_service_level < self.target_service_level:
            self.max_service_level = self.target_service_level

        # tail risk
        self.tail_risk_min = _clamp(self.tail_risk_min, 1.0, 3.0)
        self.tail_risk_max = _clamp(self.tail_risk_max, 1.0, 3.0)
        if self.tail_risk_max < self.tail_risk_min:
            self.tail_risk_max = self.tail_risk_min
        self.tail_risk_factor = _clamp(self.tail_risk_factor, self.tail_risk_min, self.tail_risk_max)

        # multipliers
        self.ai_multiplier_min = _clamp(self.ai_multiplier_min, 0.2, 3.0)
        self.ai_multiplier_max = _clamp(self.ai_multiplier_max, 0.2, 3.0)
        if self.ai_multiplier_max < self.ai_multiplier_min:
            self.ai_multiplier_max = self.ai_multiplier_min

        self.combined_multiplier_min = _clamp(self.combined_multiplier_min, 0.2, 3.0)
        self.combined_multiplier_max = _clamp(self.combined_multiplier_max, 0.2, 3.0)
        if self.combined_multiplier_max < self.combined_multiplier_min:
            self.combined_multiplier_max = self.combined_multiplier_min

        # outlier
        self.winsorize_p = _clamp(self.winsorize_p, 0.80, 0.999)
        self.iqr_k = _clamp(self.iqr_k, 1.0, 10.0)

        # coverage
        self.max_eoq_coverage_weeks = _clamp(self.max_eoq_coverage_weeks, 1.0, 52.0)
        self.max_initial_stock_coverage_weeks = _clamp(self.max_initial_stock_coverage_weeks, 1.0, 52.0)

        # adaptive
        self.adaptive_review_period = int(_clamp(float(self.adaptive_review_period), 1.0, 26.0))
        self.adaptive_inc_rate = _clamp(self.adaptive_inc_rate, 0.0, 0.50)
        self.adaptive_dec_rate = _clamp(self.adaptive_dec_rate, 0.0, 0.50)
        self.adaptive_rop_max_multiplier = _clamp(self.adaptive_rop_max_multiplier, 1.0, 5.0)

    def help_text(self) -> str:
        """GUI/CLI’de göstermek için parametre rehberi metni."""
        lines = []
        for k, (lo, hi, desc) in self.ranges.items():
            lines.append(f"- {k}: ideal [{lo}, {hi}] -> {desc}")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        # ranges çok büyük; rapora koymak istemezsen çıkar
        return d

# ========== 1. GAUSSIAN COPULA MODEL ==========
class GaussianCopulaModel:
    """Gaussian Copula ile Talep-Lead Time Bağımlılığı"""
    
    def __init__(self):
        self.correlation_matrix = None
        self.marginal_params = {}

    def simulate(self, n_samples=1000):
        """Bağımlı örnekler simüle et"""
        if self.correlation_matrix is None:
            self.correlation_matrix = np.array([[1.0, 0.7], [0.7, 1.0]])
            self.marginal_params['demand'] = {'mu': np.log(100), 'sigma': 0.5, 'dist': 'lognormal'}
            self.marginal_params['leadtime'] = {'mu': np.log(14), 'sigma': 0.3, 'dist': 'lognormal'}
        
        try:
            L = cholesky(self.correlation_matrix, lower=True)
        except:
            eigvals, eigvecs = np.linalg.eigh(self.correlation_matrix)
            eigvals[eigvals < 0] = 1e-6
            self.correlation_matrix = eigvecs @ np.diag(eigvals) @ eigvecs.T
            L = cholesky(self.correlation_matrix, lower=True)
        
        z = np.random.normal(size=(n_samples, 2))
        x = z @ L.T
        u = stats.norm.cdf(x[:, 0])
        v = stats.norm.cdf(x[:, 1])
        
        demand_params = self.marginal_params['demand']
        lt_params = self.marginal_params['leadtime']
        
        demand_samples = stats.lognorm.ppf(u, s=demand_params['sigma'], 
                                          scale=np.exp(demand_params['mu']))
        leadtime_samples = stats.lognorm.ppf(v, s=lt_params['sigma'], 
                                           scale=np.exp(lt_params['mu']))
        
        return demand_samples, leadtime_samples
    
    def get_conditional_leadtime(self, demand_percentile):
        """Verilen talep yüzdesi için koşullu lead time"""
        if self.correlation_matrix is None:
            correlation = 0.7
        else:
            correlation = self.correlation_matrix[0, 1]
        
        demand_percentile = max(0.01, min(0.99, demand_percentile))
        z_demand = stats.norm.ppf(demand_percentile)
        conditional_mean = correlation * z_demand
        conditional_var = 1 - correlation**2
        
        try:
            normal_sample = np.random.normal(conditional_mean, np.sqrt(conditional_var))
            if np.isinf(normal_sample) or np.isnan(normal_sample):
                normal_sample = conditional_mean
            normal_sample = max(-10, min(10, normal_sample))
            v_conditional = stats.norm.cdf(normal_sample)
        except:
            v_conditional = 0.5
        
        v_conditional = max(0.001, min(0.999, v_conditional))
        
        if 'leadtime' not in self.marginal_params:
            lt_params = {'mu': np.log(14), 'sigma': 0.3}
        else:
            lt_params = self.marginal_params['leadtime']
            
        try:
            leadtime = stats.lognorm.ppf(v_conditional, s=lt_params['sigma'],
                                        scale=np.exp(lt_params['mu']))
        except:
            leadtime = np.exp(lt_params['mu'] + lt_params['sigma']**2 / 2)
        
        if np.isinf(leadtime) or np.isnan(leadtime):
            leadtime = np.exp(lt_params['mu'] + lt_params['sigma']**2 / 2)
        
        leadtime = max(1, min(365, leadtime))
        return float(leadtime)

# ========== 2. ENHANCED MONTE CARLO SIMULATOR ==========
class EnhancedMonteCarloInventorySimulator:
    """Gelişmiş Monte Carlo Stok Simülasyonu - Tüm Kriterlerle"""
    
    def __init__(self, n_simulations=500, tuning=None):
        self.n_simulations = n_simulations
        self.tuning = tuning
        self.copula_model = GaussianCopulaModel()
        self.regime_detector = None
        self.advanced_models = {
            'use_copula': True,
            'use_regime': True,
            'use_adaptive_ss': True
        }
        self._regime_ready = False
        self._regime_type = "none"     # "hmm" | "heuristic"
        self._regime_params = None     # dict: {"low": (mean,std), "high": (mean,std)}
        self._regime_trans = None      # 2x2 geçiş olasılıkları
        

#Rejim Modeli Eklentileri HMM
    def _fit_regime_model(self, historical_demand):
        """
        2-rejim: LOW / HIGH.
        hmmlearn varsa GaussianHMM ile fit eder, yoksa heuristik 2-rejim kurar.
        historical_demand: haftalık talep listesi
        """
        hist = [float(x) for x in (historical_demand or []) if x is not None]
        if len(hist) < 12:
            # Veri azsa rejim kurma
            self._regime_ready = False
            self._regime_type = "none"
            return

        # Sıfırları kırpma değil; log için +1 yapıyoruz
        x = np.array(hist, dtype=float)
        x_log = np.log(x + 1.0).reshape(-1, 1)

        # 1) HMM varsa
        if 'HMMLEARN_AVAILABLE' in globals() and HMMLEARN_AVAILABLE:
            try:
                model = hmm.GaussianHMM(n_components=2, covariance_type="diag", n_iter=200)
                model.fit(x_log)

                states = model.predict(x_log)
                s0 = x[states == 0]
                s1 = x[states == 1]

                # Hangi state HIGH? ortalaması büyük olan HIGH
                m0 = np.mean(s0) if len(s0) else 0.0
                m1 = np.mean(s1) if len(s1) else 0.0
                if m0 >= m1:
                    high_state, low_state = 0, 1
                else:
                    high_state, low_state = 1, 0

                def _ms(arr):
                    if len(arr) == 0:
                        return (0.1, 0.01)
                    return (float(np.mean(arr)), float(np.std(arr)))

                low_mean, low_std = _ms(x[states == low_state])
                high_mean, high_std = _ms(x[states == high_state])

                # Geçiş matrisi (LOW/HIGH sırasına remap)
                trans = model.transmat_.copy()
                # trans_hmm[from_state,to_state] -> trans_remap[from_regime,to_regime]
                # regime index: 0=LOW, 1=HIGH
                state_for_regime = {0: low_state, 1: high_state}
                trans_remap = np.zeros((2, 2))
                for r_from in [0, 1]:
                    for r_to in [0, 1]:
                        trans_remap[r_from, r_to] = trans[state_for_regime[r_from], state_for_regime[r_to]]

                self._regime_ready = True
                self._regime_type = "hmm"
                self._regime_params = {"low": (low_mean, max(1e-6, low_std)),
                                       "high": (high_mean, max(1e-6, high_std))}
                self._regime_trans = trans_remap
                return

            except Exception as e:
                print(f"⚠️ HMM rejim fit edilemedi, heuristik fallback. Hata: {e}")

        # 2) Heuristik fallback
        # Basit yaklaşım: median üstü HIGH, altı LOW; geçiş olasılığı rolling ile
        med = float(np.median(x))
        low = x[x <= med]
        high = x[x > med]

        low_mean = float(np.mean(low)) if len(low) else float(np.mean(x))
        low_std = float(np.std(low)) if len(low) else float(np.std(x))
        high_mean = float(np.mean(high)) if len(high) else float(np.mean(x))
        high_std = float(np.std(high)) if len(high) else float(np.std(x))

        # Fallback geçiş matrisi: rejim çok sık değişmesin
        trans_remap = np.array([[0.85, 0.15],
                                [0.20, 0.80]], dtype=float)

        self._regime_ready = True
        self._regime_type = "heuristic"
        self._regime_params = {"low": (max(0.1, low_mean), max(1e-6, low_std)),
                               "high": (max(0.1, high_mean), max(1e-6, high_std))}
        self._regime_trans = trans_remap

    def _sample_regime(self, prev_regime):
        """
        prev_regime: 0=LOW, 1=HIGH
        """
        if not self._regime_ready or self._regime_trans is None:
            return prev_regime
        p = self._regime_trans[prev_regime]
        u = np.random.random()
        return 0 if u < p[0] else 1

    def _sample_weekly_demand(self, base_mean, base_std, regime):
        """
        regime: 0=LOW, 1=HIGH
        base_mean/base_std: prepare_simulation_params'tan gelen.
        Rejim varsa rejim mean/std ile override eder.
        """
        mean = base_mean
        std = base_std

        if self._regime_ready and self._regime_params:
            if regime == 0:
                mean, std = self._regime_params["low"]
            else:
                mean, std = self._regime_params["high"]

        # lognormal üretim (mean/std -> mu/sigma)
        if mean <= 0:
            return 0.0

        std = max(std, 1e-6)
        mu = np.log(mean**2 / np.sqrt(std**2 + mean**2))
        sigma = np.sqrt(np.log(1 + (std**2 / mean**2)))
        d = np.random.lognormal(mu, sigma)

        # aralıklı sıfırlar (mevcut davranış korunuyor)
        if np.random.random() < 0.1:
            d = 0.0

        return float(max(0.0, d))

    def _sample_lead_time_days(self, lead_time_mean, lead_time_std, dist_name="lognormal"):
        """
        lead_time_dist parametrelerine göre LT örnekler.
        """
        m = max(1e-6, float(lead_time_mean))
        s = max(1e-6, float(lead_time_std))

        if dist_name == "normal":
            lt = np.random.normal(m, s)
            lt = max(1.0, lt)
            return float(min(365.0, lt))

        # default lognormal
        mu = np.log(m**2 / np.sqrt(s**2 + m**2))
        sigma = np.sqrt(np.log(1 + (s**2 / m**2)))
        lt = np.random.lognormal(mu, sigma)
        lt = max(1.0, lt)
        return float(min(365.0, lt))
#

    def simulate_inventory_path_enhanced(self, initial_params, weeks_to_simulate=26, advanced_models=None):
        """Gelişmiş stok yolu simülasyonu"""
       
        if advanced_models:
            self.advanced_models.update(advanced_models)
        return self.simulate_inventory_path_enhanced_optimized(initial_params, weeks_to_simulate)
    
    def simulate_inventory_path_enhanced_optimized(self, initial_params, weeks_to_simulate=26):
        """OPTİMİZE EDİLMİŞ SIMÜLASYON + ADAPTIVE SS (seçimli)"""
        use_copula = self.advanced_models.get('use_copula', False)
        use_regime = self.advanced_models.get('use_regime', False)
        use_adaptive_ss = self.advanced_models.get('use_adaptive_ss', False)
        historical = initial_params.get('historical_demand', []) or []
        if use_regime and historical and (not getattr(self, "_regime_ready", False)):
            # Rejim modelini 1 kere fit et
            self._fit_regime_model(historical)
        
        n_sim = self.n_simulations
        weeks = weeks_to_simulate

        usage = {
            "use_copula": bool(self.advanced_models.get("use_copula", False)),
            "use_regime": bool(self.advanced_models.get("use_regime", False)),
            "use_adaptive_ss": bool(self.advanced_models.get("use_adaptive_ss", False)),
            "copula_orders": 0,
            "fallback_lt_orders": 0,
            "adaptive_updates": 0,
        }

        initial_stock = initial_params.get('initial_stock', 0)
        lead_time_days = initial_params['lead_time_dist']['mean']
        lead_time_std = initial_params['lead_time_dist']['std']
        demand_mean = initial_params['demand_dist']['mean']
        demand_std = initial_params['demand_dist']['std']
        eoq = initial_params.get('eoq', 500)
        rop_initial = initial_params.get('rop', 300)

        # --- Adaptive SS ayarları ---
        
        target_service = float(initial_params.get('service_level', 0.95))  # hedef servis seviyesi
        review_period = int(initial_params.get('adaptive_review_period', int(self.tuning.adaptive_review_period)))  # kaç haftada bir güncelle

        # ROP clamp (yoksa makul defaultlar)        
        rop_min = float(initial_params.get('rop_min', rop_initial * 0.50))
        rop_max = float(initial_params.get('rop_max', rop_initial * self.tuning.adaptive_rop_max_multiplier))

        # Güncelleme agresifliği
        inc_rate = float(initial_params.get('adaptive_inc_rate', float(self.tuning.adaptive_inc_rate)))   # %10 artır
        dec_rate = float(initial_params.get('adaptive_dec_rate', float(self.tuning.adaptive_dec_rate)))   # %5 azalt

        lead_time_weeks = lead_time_days / 6.0

        stock_paths = np.zeros((n_sim, weeks))
        order_paths = np.zeros((n_sim, weeks))
        shortage_paths = np.zeros((n_sim, weeks))

        use_copula = self.advanced_models.get('use_copula', False)

        for sim in range(n_sim):
            if sim % 100 == 0 and sim > 0:
                print(f"      ... {sim}/{n_sim} simülasyon")

            regime_state = 0
            if use_regime and getattr(self, "_regime_ready", False):
                regime_state = 0 if np.random.random() < 0.5 else 1

            stock = initial_stock
            open_orders = {}

            # sim bazlı rop (adaptive bunu değiştirecek)
            rop = float(rop_initial)

            # adaptive metrik penceresi
            recent_stockout_flags = []  # 1/0
            recent_demand = []          # gerçek talep

            for week in range(weeks):
                # Açık sipariş geldiyse stoğa ekle
                if week in open_orders:
                    stock += open_orders[week]
                    del open_orders[week]

                # --- TALEP ÜRETİMİ (Rejim varsa rejim tabanlı) ---
                if use_regime and getattr(self, "_regime_ready", False):
                    # Rejim geçişi
                    regime_state = self._sample_regime(regime_state)
                    # Rejime göre weekly demand
                    actual_demand = self._sample_weekly_demand(demand_mean, demand_std, regime_state)
                else:
                    # Eski davranış (fallback)
                    if demand_mean > 0:
                        mu = np.log(demand_mean**2 / np.sqrt(demand_std**2 + demand_mean**2))
                        sigma = np.sqrt(np.log(1 + (demand_std**2 / demand_mean**2)))
                        actual_demand = np.random.lognormal(mu, sigma)
                    else:
                        actual_demand = 0

                    if np.random.random() < 0.1:
                        actual_demand = 0


                # Tüketim / shortage
                if stock >= actual_demand:
                    stock -= actual_demand
                    shortage = 0
                    stockout_flag = 0
                else:
                    shortage = actual_demand - stock
                    stock = 0
                    stockout_flag = 1

                # --- Adaptive SS veri toplama ---
                if use_adaptive_ss:
                    recent_stockout_flags.append(stockout_flag)
                    recent_demand.append(float(actual_demand))

                    # pencereyi sabit tut
                    if len(recent_stockout_flags) > review_period:
                        recent_stockout_flags.pop(0)
                        recent_demand.pop(0)

                    # her review_period haftada bir güncelle (pencere doluysa)
                    if (week + 1) % review_period == 0 and len(recent_stockout_flags) == review_period:
                        # basit servis: pencere içinde stockout olmayan hafta oranı
                        window_service = 1.0 - (sum(recent_stockout_flags) / review_period)

                        # hedefe göre ROP ayarla
                        if window_service < target_service:
                            # servis düşük -> ROP artır
                            rop = rop * (1.0 + inc_rate)
                            usage["adaptive_updates"] += 1
                        elif window_service > min(0.999, target_service + 0.03):
                            # servis fazla yüksek -> ROP azalt (aşırı stok olmasın)
                            rop = rop * (1.0 - dec_rate)
                            usage["adaptive_updates"] += 1

                        # clamp
                        rop = max(rop_min, min(rop_max, rop))

                total_available = stock + sum(open_orders.values())

                # Sipariş kararı: total_available < rop
                if total_available < rop:
                    order_qty = eoq

                    # Lead time örnekleme (copula açıkken copula)
                    if use_copula and hasattr(self, 'copula_model'):
                        try:
                            historical = initial_params.get('historical_demand', [])
                            if historical:
                                percentile = np.sum(np.array(historical) <= actual_demand) / len(historical)
                                percentile = max(0.01, min(0.99, percentile))
                                lt_days = self.copula_model.get_conditional_leadtime(percentile)
                                usage["copula_orders"] += 1
                            else:
                                lt_days = lead_time_days
                                usage["fallback_lt_orders"] += 1
                        except:
                            lt_days = np.random.lognormal(
                                np.log(lead_time_days),
                                np.sqrt(np.log(1 + (lead_time_std**2 / lead_time_days**2)))                                
                            )
                            usage["fallback_lt_orders"] += 1
                    else:
                        lt_mu = np.log(lead_time_days**2 / np.sqrt(lead_time_std**2 + lead_time_days**2))
                        lt_sigma = np.sqrt(np.log(1 + (lead_time_std**2 / lead_time_days**2)))
                        lt_days = np.random.lognormal(lt_mu, lt_sigma)
                        usage["fallback_lt_orders"] += 1

                    lt_weeks = max(1, lt_days / 6.0)
                    arrival_week = week + int(np.ceil(lt_weeks))

                    if arrival_week < weeks:
                        open_orders[arrival_week] = open_orders.get(arrival_week, 0) + order_qty

                    order_paths[sim, week] = order_qty
                else:
                    order_paths[sim, week] = 0

                stock_paths[sim, week] = stock
                shortage_paths[sim, week] = shortage

        total_shortages = np.sum(shortage_paths, axis=1)
        if len(total_shortages) > 0:
            sorted_shortages = np.sort(total_shortages)
            cvar_index = int(0.95 * len(sorted_shortages))
            cvar_95 = np.mean(sorted_shortages[cvar_index:]) if cvar_index < len(sorted_shortages) else 0
        else:
            cvar_95 = 0

        results = {
            'stock_paths': stock_paths,
            'order_paths': order_paths,
            'shortage_paths': shortage_paths,
            'avg_stock': np.mean(stock_paths, axis=0),
            'std_stock': np.std(stock_paths, axis=0),
            'avg_orders': np.mean(order_paths, axis=0),
            'stockout_probability': np.mean(shortage_paths > 0, axis=0),
            'expected_shortage': np.mean(shortage_paths, axis=0),
            'service_level_actual': 1 - (np.sum(shortage_paths > 0) / max(1, (n_sim * weeks))),
            'cvar_95': cvar_95
        }

        results["model_usage"] = usage

        return results

    def calculate_tail_risk_from_simulation(self, shortage_paths, service_level=0.95):
        """Simülasyon sonuçlarından tail risk hesapla"""
        try:
            if shortage_paths.size == 0:
                return 0
            
            all_shortages = shortage_paths.flatten()
            positive_shortages = all_shortages[all_shortages > 0]
            
            if len(positive_shortages) < 10:
                return 0.1
            
            sorted_shortages = np.sort(positive_shortages)
            n = len(sorted_shortages)
            worst_index = int(np.ceil(0.95 * n))
            worst_index = min(worst_index, n - 1)
            worst_5_percent = sorted_shortages[worst_index:]
            
            overall_mean = np.mean(positive_shortages)
            worst_mean = np.mean(worst_5_percent) if len(worst_5_percent) > 0 else sorted_shortages[-1]
            
            if overall_mean > 0:
                tail_risk_ratio = worst_mean / overall_mean
            else:
                tail_risk_ratio = 1.0
            
            if tail_risk_ratio <= 1.0:
                normalized = 0.0
            elif tail_risk_ratio <= 1.3:
                normalized = 0.1
            elif tail_risk_ratio <= 1.6:
                normalized = 0.2
            elif tail_risk_ratio <= 2.0:
                normalized = 0.4
            elif tail_risk_ratio <= 3.0:
                normalized = 0.6
            elif tail_risk_ratio <= 5.0:
                normalized = 0.8
            else:
                normalized = 1.0
            
            return normalized
            
        except Exception as e:
            print(f"      ⚠️ Simülasyon tail risk hesaplama hatası: {e}")
            import traceback
            traceback.print_exc()
            return 0.0

# ========== 3. TEDARİKÇİ PERFORMANS MODÜLÜ ==========
class SupplierPerformanceAnalyzer:
    """Tedarikçi Performans Analiz Sistemi"""
    
    def __init__(self):
        self.supplier_data = defaultdict(lambda: {
            'delivery_history': [],
            'quality_history': [],
            'lead_time_history': [],
            'risk_score': 0.5,
            'performance_score': 0.5
        })
        
    def add_delivery_record(self, supplier_id, planned_date, actual_date, 
                           planned_qty, actual_qty, defects=0):
        """Teslimat kaydı ekle"""
        delay_days = max(0, (actual_date - planned_date).days)
        qty_compliance = min(1.0, actual_qty / planned_qty) if planned_qty > 0 else 1.0
        quality_rate = 1.0 - (defects / (actual_qty + 1e-10))
        
        record = {
            'date': actual_date,
            'delay_days': delay_days,
            'qty_compliance': qty_compliance,
            'quality_rate': quality_rate,
            'planned_qty': planned_qty,
            'actual_qty': actual_qty
        }
        
        self.supplier_data[supplier_id]['delivery_history'].append(record)
        self.update_scores(supplier_id)
    
    def update_scores(self, supplier_id):
        """Risk ve performans skorlarını güncelle"""
        history = self.supplier_data[supplier_id]['delivery_history']
        
        if not history:
            return
        
        recent = history[-20:]
        avg_delay = np.mean([r['delay_days'] for r in recent])
        avg_qty_compliance = np.mean([r['qty_compliance'] for r in recent])
        avg_quality = np.mean([r['quality_rate'] for r in recent])
        
        delay_std = np.std([r['delay_days'] for r in recent])
        delay_cv = delay_std / (avg_delay + 1e-10)
        
        risk_score = (avg_delay / 14 + (1 - avg_qty_compliance) + (1 - avg_quality) + delay_cv) / 4
        perf_score = (avg_qty_compliance + avg_quality + (1 - min(1.0, avg_delay/7))) / 3
        
        self.supplier_data[supplier_id]['risk_score'] = min(1.0, max(0.0, risk_score))
        self.supplier_data[supplier_id]['performance_score'] = min(1.0, max(0.0, perf_score))
    
    def get_supplier_lead_time_distribution(self, supplier_id, demand_level=None):
        """Talebe bağlı lead time dağılımı"""
        base_data = self.supplier_data[supplier_id]
        
        if not base_data['delivery_history']:
            return {'mean': 14, 'std': 3, 'distribution': 'normal'}
        
        lead_times = [r['delay_days'] + 14 for r in base_data['delivery_history']]
        mean_lt = np.mean(lead_times)
        std_lt = np.std(lead_times)
        
        if demand_level == 'high':
            mean_lt *= 1.5
            std_lt *= 1.8
        elif demand_level == 'low':
            mean_lt *= 0.8
            std_lt *= 0.9
        
        return {
            'mean': max(7, min(60, mean_lt)),
            'std': max(1, min(20, std_lt)),
            'distribution': 'lognormal' if std_lt/mean_lt > 0.5 else 'normal',
            'risk_score': base_data['risk_score'],
            'perf_score': base_data['performance_score']
        }

# ========== 4. ANA SİMÜLASYON MODÜLÜ ==========
class AIInventorySimulator:
    """Ana Stok Simülasyon ve Optimizasyon Sistemi"""

    def __init__(self, ai_system_path=None):
        # Varsayılan: sessiz/konservatif log (performans için)
        # True yaparsan detaylı print'ler geri gelir.
        self.verbose = False
        self.verbose2 = False

        # Mevcut AI sistemini yükle
        self.ai_system = self._load_ai_system(ai_system_path)
        
        # Gaussian Copula modeli - YENİDEN DÜZENLENDİ
        self.copula_model = GaussianCopulaModel()
        
        # Simülasyon Config parametreleri
        self.tuning = SimulationTuningConfig()
        self.tuning.clamp()

        # Enhanced Monte Carlo simülatörü
        self.monte_carlo = EnhancedMonteCarloInventorySimulator(n_simulations=500, tuning=self.tuning)
        
        #NEW: Em_Stok tarafındaki multiplier clamp'in çalışması için tuning'i AI sisteme aktar
        if self.ai_system is not None:
            try:
                self.ai_system.tuning = self.tuning
            except Exception:
                pass

        # Tedarikçi Analizi
        self.supplier_analyzer = SupplierPerformanceAnalyzer()

        # Veri depolama
        self.material_data = {}
        self.simulation_results = {}
        self.optimization_results = {}
        self.learning_history = []  # AI öğrenme geçmişi
        
        # Simülasyon parametreleri
        self.simulation_weeks = 26
        self.n_simulations = 500
        self.advanced_models = {
            'use_copula': True,
            'use_regime': True,
            'use_adaptive_ss': True,
            'use_supplier_perf': True,
            'use_ai_learning': True
        }
        
        print(f"✅ AI Simülasyon sistemi başlatıldı")

    def _log(self, *args, **kwargs):
        """Verbose değilse print'i susturur (özellikle simülasyon döngülerinde hız kazandırır)."""
        try:
            if getattr(self, "verbose", False):
                __builtins__["print"](*args, **kwargs)
        except Exception:
            pass

    def _load_ai_system(self, ai_system_path):
        """AI sistemini yükle"""
        try:
            if ai_system_path and os.path.exists(ai_system_path):
                import sys
                import importlib.util
                
                spec = importlib.util.spec_from_file_location("Em_Stok", ai_system_path)
                em_stok_module = importlib.util.module_from_spec(spec)
                sys.modules["Em_Stok"] = em_stok_module
                spec.loader.exec_module(em_stok_module)
                
                from Em_Stok import ComprehensiveAIEmniyetStoku
                ai_system = ComprehensiveAIEmniyetStoku()
                print(f"✅ AI sistemi yüklendi: {ai_system_path}")
            else:
                ai_system = self._create_basic_ai_system()
                print("ℹ️ Varsayılan AI sistemi oluşturuldu")
        except Exception as e:
            print(f"❌ AI sistemi yükleme hatası: {e}")
            ai_system = self._create_basic_ai_system()
        
        return ai_system
   
#
    def _calculate_tail_risk(self, shortage_paths, alpha=0.95):
        """Simülasyon shortage'larından tail risk hesapla - DÜZELTİLMİŞ"""
        print = self._log
        try:
            if shortage_paths is None or shortage_paths.size == 0:
                return 0.0
            
            # Tüm shortage değerlerini birleştir
            all_shortages = shortage_paths.flatten()
            
            # Sadece pozitif shortage'ları al (stokout olan durumlar)
            positive_shortages = all_shortages[all_shortages > 0]
            
            if len(positive_shortages) < 10:
                return 0.1  # Yeterli veri yoksa düşük risk
            
            print(f"      📊 Simülasyon Tail Risk Analizi:")
            print(f"        • Toplam shortage örnekleri: {len(all_shortages)}")
            print(f"        • Pozitif shortage örnekleri: {len(positive_shortages)}")
            
            # Değerleri sırala
            sorted_shortages = np.sort(positive_shortages)
            n = len(sorted_shortages)
            
            # Alpha (örn: 0.95) üzerindeki tail için indeks
            tail_index = int(np.floor(alpha * n))
            tail_index = min(tail_index, n - 1)
            
            # Tail değerleri (en kötü (1-alpha)%)
            tail_values = sorted_shortages[tail_index:]
            
            # Ortalamaları hesapla
            overall_mean = np.mean(positive_shortages)
            tail_mean = np.mean(tail_values) if len(tail_values) > 0 else sorted_shortages[-1]
            
            # Tail risk oranı
            if overall_mean > 0:
                tail_risk_ratio = tail_mean / overall_mean
            else:
                tail_risk_ratio = 1.0
            
            print(f"        • Genel ortalama shortage: {overall_mean:.1f}")
            print(f"        • Tail ortalaması (en kötü %{int((1-alpha)*100)}): {tail_mean:.1f}")
            print(f"        • Tail risk oranı: {tail_risk_ratio:.2f}")
            
            # Normalize et (0-1 arası)
            if tail_risk_ratio <= 1.0:
                normalized = 0.0
            elif tail_risk_ratio <= 1.2:
                normalized = 0.1
            elif tail_risk_ratio <= 1.5:
                normalized = 0.2
            elif tail_risk_ratio <= 2.0:
                normalized = 0.4
            elif tail_risk_ratio <= 3.0:
                normalized = 0.6
            elif tail_risk_ratio <= 5.0:
                normalized = 0.8
            else:
                normalized = 1.0

            if self.verbose2:
                print(f"        • Normalize tail risk: {normalized:.2f}")
            
            return normalized
            
        except Exception as e:
            print(f"      ⚠️ Simülasyon tail risk hesaplama hatası: {e}")
            return 0.0

    def optimize_material_parameters(self, material_code, ai_safety_stock=0):
        """Malzeme parametrelerini optimize et - EM_STOK PATTERN ÇARPANLARI İLE"""
        # Çok verbose -> performans için susturulabilir
        print = self._log
        if material_code not in self.material_data:
            return None
        
        material = self.material_data[material_code].copy()
        historical = material['historical_demand']
        
        if not historical or len(historical) < 4:
            return material
        
        print(f"\n   🔧 {material_code} OPTİMİZASYON BAŞLATILIYOR")
        print(f"   {'='*40}")
        
        # 1. Pattern belirle - EM_STOK ile uyumlu
        pattern = self._get_pattern_for_material_em_stok_compatible(material_code)
        
        # 2. Pattern çarpanını al
        print(f"\n   🎯 PATTERN VE ÇARPAN ANALİZİ:")
        print(f"      • Malzeme Kodu: {material_code}")
        print(f"      • Malzeme Grubu: '{material['group']}'")
        print(f"      • Belirlenen Pattern: {pattern}")

        pattern_multiplier = self._get_pattern_multiplier_from_ai(material['group'], pattern)
        
        print(f"      • Alınan Pattern Çarpanı: {pattern_multiplier}")

        # 3. Talep istatistikleri
        non_zero = [d for d in historical if d > 0]
        
        print(f"      📊 TALEP İSTATİSTİKLERİ:")
        print(f"        • Tarihsel veri: {len(historical)} hafta")
        print(f"        • Pozitif talep: {len(non_zero)} hafta")
        
        if len(non_zero) > 0:
            print(f"        • Ortalama talep: {np.mean(non_zero):.1f}")
            print(f"        • Std talep: {np.std(non_zero):.1f}")
            print(f"        • Min/Max: {min(non_zero):.1f}/{max(non_zero):.1f}")

        if len(non_zero) == 0:
            mean_demand = 0.1
            std_demand = 0.01
            cv = 0.1
            historical_tail_risk = 1.0
        else:
            mean_demand = np.mean(non_zero)
            std_demand = np.std(non_zero)
            cv = std_demand / (mean_demand + 1e-10)
            
            # Tail risk hesapla
            historical_tail_risk = self._calculate_historical_tail_risk(non_zero)
        
        print(f"\n   📊 TEMEL İSTATİSTİKLER:")
        print(f"      • Pattern: {pattern}")
        print(f"      • Pattern Çarpanı: {pattern_multiplier}")
        print(f"      • Ortalama Talep: {mean_demand:.2f}")
        print(f"      • Std Talep: {std_demand:.2f}")
        print(f"      • CV: {cv:.3f}")
        print(f"      • Tarihsel Tail Risk: {historical_tail_risk:.3f}")
        
        # 4. SERVİS SEVİYESİ ve RİSK FAKTÖRÜ
        service_level, z_score, tail_risk_factor, risk_level = self._determine_service_level(
            cv, historical_tail_risk, pattern_multiplier
        )
        
        print(f"\n   🎯 RİSK ANALİZİ:")
        print(f"      • Risk Seviyesi: {risk_level}")
        print(f"      • Servis Seviyesi: %{service_level*100:.0f} (z={z_score:.2f})")
        print(f"      • Tail Risk Faktörü: {tail_risk_factor:.1f}")
        
        # 5. SAFETY STOCK HESAPLA
        lead_time_days = material['lead_time_days']
        lead_time_weeks = lead_time_days / 6.0  # 1 hafta = 6 gün
        
        safety_stock = z_score * std_demand * np.sqrt(lead_time_weeks) * tail_risk_factor * pattern_multiplier
        
        # AI safety stock ile birleştir
        if ai_safety_stock > 0:
            # AI değeri pattern çarpanını içeriyor mu kontrol et
            safety_stock = max(safety_stock, float(ai_safety_stock))
        
        # Minimum güvenlik stoğu
        min_safety_stock = mean_demand * 2.0  # 2 haftalık talep
        safety_stock = max(safety_stock, min_safety_stock)
        
        # 6. DİĞER PARAMETRELER
        lead_time_demand = mean_demand * lead_time_weeks
        rop = lead_time_demand + safety_stock
        
        # EOQ hesapla
        optimal_eoq = self._calculate_optimal_eoq(material, mean_demand, rop, tail_risk_factor, pattern)
        
        # Başlangıç stok önerisi
        current_stock = material['initial_stock']
        recommended_stock = self._calculate_recommended_stock(rop, mean_demand, current_stock, pattern)

        # NEW: EOQ ve başlangıç stok - coverage bazlı limitler (tuning)
        try:
            if hasattr(self, "tuning") and self.tuning is not None and mean_demand > 0:
                eoq_max = float(mean_demand) * float(self.tuning.max_eoq_coverage_weeks)
                optimal_eoq = int(min(float(optimal_eoq), eoq_max))

                init_max = float(mean_demand) * float(self.tuning.max_initial_stock_coverage_weeks)
                recommended_stock = float(min(float(recommended_stock), init_max))
        except Exception as e:
            print(f"⚠️ Coverage clamp uygulanamadı: {e}")

        print(f"\n   📈 OPTİMİZASYON SONUÇLARI:")
        print(f"      • Safety Stock: {safety_stock:.0f} (AI: {ai_safety_stock:.2f})")
        print(f"      • Lead Time Demand: {lead_time_demand:.0f}")
        print(f"      • ROP: {rop:.0f}")
        print(f"      • EOQ: {material['eoq']} → {optimal_eoq}")
        print(f"      • Başlangıç Stok: {current_stock} → {recommended_stock:.0f}")
        
        material['optimized_params'] = {
            'optimal_eoq': optimal_eoq,
            'optimal_rop': rop,
            'recommended_initial_stock': recommended_stock,
            'safety_stock': safety_stock,
            'lead_time_demand': lead_time_demand,
            'mean_demand': mean_demand,
            'std_demand': std_demand,
            'cv': cv,
            'service_level': service_level,
            'historical_tail_risk': historical_tail_risk,
            'tail_risk_factor': tail_risk_factor,
            'pattern_multiplier': pattern_multiplier,
            'pattern': pattern,
            'risk_level': risk_level,
            'lead_time_weeks': lead_time_weeks,
            'z_score': z_score
        }
        
        return material

    def _determine_service_level(self, cv, historical_tail_risk, pattern_multiplier):
        """CV ve tail risk'e göre servis seviyesi belirle - DÜZELTİLMİŞ"""
        
        # Pattern çarpanını float'a çevir
        try:
            if isinstance(pattern_multiplier, dict):
                print(f"      ⚠️ Pattern çarpanı dict! Varsayılan 1.0")
                pattern_factor = 1.0
            else:
                pattern_factor = float(pattern_multiplier)
        except:
            print(f"      ⚠️ Pattern çarpanı geçersiz: {pattern_multiplier}")
            pattern_factor = 1.0
        
        # CV faktörü
        if cv > 1.5:
            cv_factor = 3.0
        elif cv > 1.0:
            cv_factor = 2.5
        elif cv > 0.8:
            cv_factor = 2.0
        elif cv > 0.6:
            cv_factor = 1.5
        elif cv > 0.4:
            cv_factor = 1.2
        else:
            cv_factor = 1.0
        
        # Tail risk faktörü
        if historical_tail_risk > 0.8:
            tail_factor = 2.0
        elif historical_tail_risk > 0.6:
            tail_factor = 1.5
        elif historical_tail_risk > 0.4:
            tail_factor = 1.2
        else:
            tail_factor = 1.0
        
        # Pattern faktörü
        pattern_factor = max(1.0, min(3.0, pattern_factor))
        
        # Toplam risk faktörü
        total_risk_factor = cv_factor * tail_factor * pattern_factor
        if self.verbose2:
            print(f"      ⚖️ Risk Faktörleri: CV={cv_factor:.1f}, Tail={tail_factor:.1f}, Pattern={pattern_factor:.3f}")
            print(f"      🎯 Toplam Risk Faktörü: {total_risk_factor:.2f}")
        
        # Risk seviyesine göre "ham" öneri (mevcut davranışı bozmayalım)
        if total_risk_factor > 4.0:
            risk_level = 'ÇOK YÜKSEK'
            service_level_raw = 0.99
            z_score = 2.33
            tail_risk_raw = 2.5
        elif total_risk_factor > 2.5:
            risk_level = 'YÜKSEK'
            service_level_raw = 0.98
            z_score = 2.05
            tail_risk_raw = 2.0
        elif total_risk_factor > 1.8:
            risk_level = 'ORTA-YÜKSEK'
            service_level_raw = 0.97
            z_score = 1.88
            tail_risk_raw = 1.7
        elif total_risk_factor > 1.4:
            risk_level = 'ORTA'
            service_level_raw = 0.96
            z_score = 1.75
            tail_risk_raw = 1.5
        elif total_risk_factor > 1.1:
            risk_level = 'ORTA-DÜŞÜK'
            service_level_raw = 0.95
            z_score = 1.65
            tail_risk_raw = 1.3
        else:
            risk_level = 'DÜŞÜK'
            service_level_raw = 0.94
            z_score = 1.56
            tail_risk_raw = 1.0

        # --- NEW: tuning clamp (kullanıcı yanlış girmesin diye güvenlik freni) ---
        # tuning yoksa eski değerler geçerli
        if hasattr(self, "tuning") and self.tuning is not None:
            # Service level:
            # - En az target_service_level olsun (altına düşmesin)
            # - En fazla max_service_level olsun (0.99 gibi patlatmasın)
            service_level = max(float(self.tuning.target_service_level), float(service_level_raw))
            service_level = min(float(self.tuning.max_service_level), service_level)

            # Tail risk:
            # - ham risk önerisini al
            # - tuning min/max ile clamp et (2.5 gibi agresif değerleri frenler)
            tail_risk_factor = float(tail_risk_raw)
            tail_risk_factor = max(float(self.tuning.tail_risk_min), tail_risk_factor)
            tail_risk_factor = min(float(self.tuning.tail_risk_max), tail_risk_factor)

            # (İsteğe bağlı) kullanıcı "tail_risk_factor sabit olsun" isterse:
            # tail_risk_factor = float(self.tuning.tail_risk_factor)

        else:
            service_level = service_level_raw
            tail_risk_factor = tail_risk_raw

        return service_level, z_score, tail_risk_factor, risk_level

    def _calculate_optimal_eoq(self, material, mean_demand, rop, tail_risk_factor, pattern):
        """Optimal EOQ hesapla"""
        # Temel EOQ formülü (Wilson formülü)
        unit_cost = material.get('unit_cost', 100)
        holding_rate = material.get('holding_rate', 0.2)
        shortage_cost = material.get('shortage_cost', 500)
        
        # Yıllık talep (haftada 6 gün, yılda 52 hafta)
        annual_demand = mean_demand * (52 * 6 / 7)
        
        # Sipariş verme maliyeti (tahmini)
        order_cost = 50  # Varsayılan sipariş maliyeti
        
        # Klasik EOQ formülü
        try:
            eoq_classic = np.sqrt((2 * annual_demand * order_cost) / 
                                (unit_cost * holding_rate))
        except:
            eoq_classic = rop * 2  # Fallback
        
        # Risk faktörü ile ayarla
        eoq_risk_adjusted = eoq_classic * tail_risk_factor
        
        # Pattern'e göre ayarla
        if pattern in ['YUKSEK_DEGISKEN', 'ASIRI_DEGISKEN']:
            pattern_factor = 1.5
        elif pattern in ['ARALIKLI_YUKSEK', 'SIFIR_TALEP']:
            pattern_factor = 2.0
        else:
            pattern_factor = 1.0
        
        eoq_pattern_adjusted = eoq_risk_adjusted * pattern_factor
        
        # Minimum ve maksimum sınırlar
        min_eoq = max(mean_demand, rop * 0.5)  # En az yarım ROP
        max_eoq = mean_demand * 26  # En fazla 6 aylık talep
        
        optimal_eoq = max(min_eoq, min(eoq_pattern_adjusted, max_eoq))
        
        # Tam sayı yap
        optimal_eoq = int(np.round(optimal_eoq))
        
        return optimal_eoq

    def _calculate_recommended_stock(self, rop, mean_demand, current_stock, pattern):
        """Önerilen başlangıç stok seviyesini hesapla"""
        
        # Temel öneri: ROP + 1 haftalık talep
        base_recommendation = rop + mean_demand
        
        # Pattern'e göre ayarla
        if pattern in ['YUKSEK_DEGISKEN', 'ASIRI_DEGISKEN']:
            pattern_multiplier = 1.5
        elif pattern in ['ARALIKLI_YUKSEK', 'SIFIR_TALEP']:
            pattern_multiplier = 2.0
        else:
            pattern_multiplier = 1.2
        
        adjusted_recommendation = base_recommendation * pattern_multiplier
        
        # Minimum öneri: Mevcut stok 0 ise, en az 2 haftalık talep kadar olmalı
        if current_stock == 0:
            min_recommendation = mean_demand * 2
        else:
            min_recommendation = current_stock * 1.5
        
        recommended = max(adjusted_recommendation, min_recommendation)
        
        return recommended

    def _calculate_historical_tail_risk(self, historical_data):
        """Tarihsel talep verisinden tail risk hesapla - GELİŞMİŞ VERSİYON"""
        if not historical_data or len(historical_data) < 8:
            return 0.3  # Yeterli veri yoksa orta risk
        
        try:
            # Sadece pozitif değerleri al
            positive_data = [d for d in historical_data if d > 0]
            
            if len(positive_data) < 5:
                return 0.3  # Çok az pozitif veri
            
            # Debug için veri istatistikleri
            if self.verbose2:
                print(f"      📊 Tarihsel Tail Risk Analizi:")
                print(f"        • Toplam veri: {len(historical_data)} hafta")
                print(f"        • Pozitif talep: {len(positive_data)} hafta")
                print(f"        • Min: {min(positive_data):.1f}, Max: {max(positive_data):.1f}")
            
            # Değerleri sırala
            sorted_data = np.sort(positive_data)
            n = len(sorted_data)
            
            # En kötü %10'luk dilim için indeks (90. persentil ve üstü)
            worst_index = int(np.ceil(0.90 * n))
            worst_index = min(worst_index, n - 1)  # Sınırla
            
            # En kötü %10'luk dilimi al
            worst_10_percent = sorted_data[worst_index:]
            
            # Genel ortalama
            overall_mean = np.mean(positive_data)
            
            # En kötü %10'luk dilimin ortalaması
            if len(worst_10_percent) > 0:
                worst_mean = np.mean(worst_10_percent)
            else:
                worst_mean = sorted_data[-1]  # En kötü değer
            
            # Tail risk oranını hesapla
            if overall_mean > 0:
                tail_risk_ratio = worst_mean / overall_mean
            else:
                tail_risk_ratio = 2.0  # Ortalama 0 ise yüksek risk
            if self.verbose2:
                print(f"        • Genel ortalama: {overall_mean:.1f}")
                print(f"        • En kötü %10 ortalaması: {worst_mean:.1f}")
                print(f"        • Tail risk oranı: {tail_risk_ratio:.2f}")
            
            # Çarpıklık (skewness) etkisi
            if len(positive_data) > 2:
                try:
                    skewness = stats.skew(positive_data)
                    
                    if self.verbose2:
                        print(f"        • Çarpıklık (skewness): {skewness:.2f}")
                    
                    # Pozitif çarpıklık (sağa çarpık) tail risk'i artırır
                    if skewness > 0.5:
                        tail_risk_ratio *= (1 + skewness * 0.2)
                        if self.verbose2:
                            print(f"        • Çarpıklık etkisi ile yeni oran: {tail_risk_ratio:.2f}")
                except:
                    pass
            
            # Normalize et (0-1 arası)
            # Tail risk oranı genellikle 1.0-4.0 arasında olur
            if tail_risk_ratio <= 1.0:
                normalized = 0.0
                risk_desc = "Çok düşük"
            elif tail_risk_ratio <= 1.3:
                normalized = 0.2
                risk_desc = "Düşük"
            elif tail_risk_ratio <= 1.6:
                normalized = 0.4
                risk_desc = "Orta-düşük"
            elif tail_risk_ratio <= 2.0:
                normalized = 0.6
                risk_desc = "Orta"
            elif tail_risk_ratio <= 2.5:
                normalized = 0.7
                risk_desc = "Orta-yüksek"
            elif tail_risk_ratio <= 3.0:
                normalized = 0.8
                risk_desc = "Yüksek"
            else:
                normalized = 1.0
                risk_desc = "Çok yüksek"
            
            if self.verbose2:
                print(f"        • Normalize tail risk: {normalized:.2f} ({risk_desc})")
            
            return normalized
            
        except Exception as e:
            print(f"      ⚠️ Tarihsel tail risk hesaplama hatası: {e}")
            import traceback
            traceback.print_exc()
            return 0.5  # Varsayılan orta risk

    def _calculate_historical_tail_risk_advanced(self, historical_data):
        """Tarihsel talep verisinden gelişmiş tail risk hesapla"""
        if not historical_data or len(historical_data) < 8:
            return 0.3  # Yeterli veri yoksa orta risk
        
        try:
            # 1. Pozitif değerleri al
            positive_data = [d for d in historical_data if d > 0]
            
            if len(positive_data) < 5:
                return 0.3  # Çok az pozitif veri
            
            # 2. İstatistikleri hesapla
            sorted_data = np.sort(positive_data)
            n = len(sorted_data)
            
            # 3. Persentilleri hesapla
            p50 = np.percentile(sorted_data, 50)  # Medyan
            p90 = np.percentile(sorted_data, 90)  # 90. persentil
            p95 = np.percentile(sorted_data, 95)  # 95. persentil
            p99 = np.percentile(sorted_data, 99)  # 99. persentil
            
            # 4. Tail risk ölçütleri
            # a) Extreme value ratio (en kötü %5 / medyan)
            if p50 > 0:
                extreme_ratio = p95 / p50
            else:
                extreme_ratio = 3.0
            
            # b) Skewness (çarpıklık)
            if len(positive_data) > 2:
                skewness = stats.skew(positive_data)
            else:
                skewness = 0
            
            # c) Kurtosis (basıklık)
            if len(positive_data) > 3:
                kurt = stats.kurtosis(positive_data)
            else:
                kurt = 0
            
            # 5. Çok boyutlu tail risk skoru
            tail_risk_score = 0.0
            
            # Extreme ratio etkisi
            if extreme_ratio > 3.0:
                tail_risk_score += 0.4
            elif extreme_ratio > 2.5:
                tail_risk_score += 0.3
            elif extreme_ratio > 2.0:
                tail_risk_score += 0.2
            elif extreme_ratio > 1.5:
                tail_risk_score += 0.1
            
            # Skewness etkisi (pozitif çarpıklık riski artırır)
            if skewness > 1.0:
                tail_risk_score += 0.3
            elif skewness > 0.5:
                tail_risk_score += 0.2
            elif skewness > 0.2:
                tail_risk_score += 0.1
            
            # Kurtosis etkisi (yüksek basıklık "fat tails" demektir)
            if kurt > 3.0:
                tail_risk_score += 0.3
            elif kurt > 1.0:
                tail_risk_score += 0.2
            elif kurt > 0:
                tail_risk_score += 0.1
            
            # 6. CV (değişim katsayısı) etkisi
            cv = np.std(positive_data) / np.mean(positive_data)
            if cv > 1.5:
                tail_risk_score += 0.3
            elif cv > 1.0:
                tail_risk_score += 0.2
            elif cv > 0.5:
                tail_risk_score += 0.1
            
            # 7. Zero ratio etkisi
            zero_ratio = 1 - (len(positive_data) / len(historical_data))
            if zero_ratio > 0.5:
                tail_risk_score += 0.2  # Aralıklı talep tail risk'i artırır
            
            # 8. Tail risk skorunu normalize et (0-1 arası)
            tail_risk_score = min(1.0, max(0.0, tail_risk_score))
            
            if self.verbose2:
                # 9. Debug bilgisi
                print(f"      📊 GELİŞMİŞ TAİL RİSK ANALİZİ:")
                print(f"        • Veri: {n} pozitif, {len(historical_data)} toplam")
                print(f"        • Persentiller: P50={p50:.1f}, P90={p90:.1f}, P95={p95:.1f}")
                print(f"        • Extreme Ratio (P95/P50): {extreme_ratio:.2f}")
                print(f"        • Çarpıklık: {skewness:.2f}, Basıklık: {kurt:.2f}")
                print(f"        • CV: {cv:.2f}, Zero Ratio: {zero_ratio:.2f}")
                print(f"        • Tail Risk Skoru: {tail_risk_score:.2f}")
            
            return tail_risk_score
            
        except Exception as e:
            print(f"      ⚠️ Gelişmiş tail risk hatası: {e}")
            return 0.5

    def _get_pattern_multiplier_from_ai(self, material_group, pattern):
        """AI sisteminden pattern çarpanını al - EN GÜNCELLİ VERSİYON"""
        pattern_multiplier = 1.0
        
        try:
            if self.verbose2:
                print(f"\n   🔍 PATTERN ÇARPANI ARA: Grup='{material_group}', Pattern='{pattern}'")
            
            # Normalize et
            normalized_group = material_group.strip().upper()
            normalized_pattern = pattern.strip().upper()
            
            # 1. Öncelikle Em_Stok.py'den doğrudan al
            try:
                from Em_Stok import ComprehensiveAIEmniyetStoku
                em_ai = ComprehensiveAIEmniyetStoku()
                
                if hasattr(em_ai, 'learning_system') and hasattr(em_ai.learning_system, 'pattern_multipliers'):
                    pattern_data = em_ai.learning_system.pattern_multipliers
                    if self.verbose2:
                        print(f"   📊 Em_Stok'ta {len(pattern_data)} grup var")
                    
                    for group_key, group_dict in pattern_data.items():
                        if not isinstance(group_dict, dict):
                            continue
                        normalized_key = group_key.strip().upper()
                        
                        # Eşleşme kontrolü
                        if (normalized_group == normalized_key or 
                            normalized_group in normalized_key or 
                            normalized_key in normalized_group):
                            if self.verbose2:
                                print(f"   ✅ Grup eşleşti: '{group_key}' -> '{material_group}'")
                            
                            for pattern_key, multiplier in group_dict.items():
                                if normalized_pattern == pattern_key.strip().upper():
                                    pattern_multiplier = float(multiplier)
                                    if self.verbose2:
                                        print(f"   🎯 Pattern çarpanı bulundu (Em_Stok): {group_key}.{pattern_key} = {pattern_multiplier}")
                                    return pattern_multiplier
                            if self.verbose2:
                                print(f"   ⚠️ Pattern '{pattern}' grup '{group_key}' içinde bulunamadı")
                            return 1.0
            except Exception as e:
                print(f"   ⚠️ Em_Stok'tan doğrudan alma hatası: {e}")
            
            # 2. Dosyadan yükle (Em_Stok'tan alınamazsa)
            pattern_files = [
                "em_stok_pattern_multipliers.json",
                "pattern_multipliers.json",
                "simulation_pattern_multipliers.json"
            ]
            
            for pattern_file in pattern_files:
                if os.path.exists(pattern_file):
                    with open(pattern_file, 'r', encoding='utf-8') as f:
                        pattern_data = json.load(f)
                    if self.verbose2:
                        print(f"   📂 {pattern_file} dosyasında {len(pattern_data)} grup var")
                    
                    for group_key, group_dict in pattern_data.items():
                        if not isinstance(group_dict, dict):
                            continue
                        normalized_key = group_key.strip().upper()
                        
                        if (normalized_group == normalized_key or 
                            normalized_group in normalized_key or 
                            normalized_key in normalized_group):
                            
                            if self.verbose2:
                                print(f"   ✅ Dosyada grup eşleşti: '{group_key}' -> '{material_group}'")
                            
                            for pattern_key, multiplier in group_dict.items():
                                if normalized_pattern == pattern_key.strip().upper():
                                    pattern_multiplier = float(multiplier)
                                    if self.verbose2:
                                        print(f"   🎯 Dosyadan pattern çarpanı: {group_key}.{pattern_key} = {pattern_multiplier}")
                                    return pattern_multiplier
                            
                            if self.verbose2:
                                print(f"   ⚠️ Pattern '{pattern}' dosyada bulunamadı")
                            return 1.0
            if self.verbose2:
                print(f"   ❌ Pattern çarpanı bulunamadı. Varsayılan: 1.0")
            return 1.0
            
        except Exception as e:
            print(f"   ❌ Pattern çarpanı hatası: {e}")
            import traceback
            traceback.print_exc()
            return 1.0

    def _get_pattern_for_material_em_stok_compatible(self, material_code):
        """Em_Stok.py ile TAM AYNI pattern belirleme mantığı"""
        if material_code not in self.material_data:
            return 'STANDART'
        
        material = self.material_data[material_code]
        historical = material['historical_demand']
        
        if not historical or len(historical) < 4:
            return 'STANDART'
        
        try:
            # CV hesapla
            cv = np.std(historical) / (np.mean(historical) + 1e-10)
            
            # Zero ratio hesapla
            zero_ratio = sum(1 for d in historical if d == 0) / len(historical)
            
            # Trend hesapla - Em_Stok.py ile AYNI mantık
            trend = 0
            if len(historical) >= 2:
                # Doğrusal regresyon ile trend
                x = np.arange(len(historical))
                y = np.array(historical)
                slope, _ = np.polyfit(x, y, 1)
                # Trend yüzdesi: slope / ortalamaya böl
                trend = (slope / (np.mean(y) + 1e-10)) * 100  # % cinsinden
            
            if self.verbose2:
                print(f"      📊 Pattern Analiz: CV={cv:.4f}, Zero={zero_ratio:.4f}, Trend=%{trend:.2f}")
            
            # Em_Stok.py'deki _determine_pattern ile AYNI mantık
            # 1. Sıfır talep kontrolü
            if zero_ratio >= 0.875:  # 7/8 veya daha fazla sıfır
                return "SIFIR_TALEP"
            
            # 2. Aralıklı talep
            if zero_ratio > 0.5:
                if cv > 1.5:
                    return "ARALIKLI_YUKSEK"
                else:
                    return "ARALIKLI_DUSUK"
            
            # 3. Düzenli talep
            if cv < 0.3:
                if abs(trend) > 20:  # Em_Stok.py'de 20% eşik
                    if trend > 0:
                        return "DUZENLI_ARTS"
                    else:
                        return "DUZENLI_AZALIS"
                else:
                    return "DUZENLI_SABIT"
            
            # 4. Değişken talep
            if cv < 0.7:
                return "DEGISKEN"
            
            # 5. Yüksek değişkenlik
            if cv < 1.5:
                return "YUKSEK_DEGISKEN"
            
            # 6. Çok yüksek değişkenlik
            return "ASIRI_DEGISKEN"
            
        except Exception as e:
            print(f"      ⚠️ Pattern analiz hatası: {e}")
            # Fallback: basit pattern belirle
            return self._get_pattern_for_material_fallback(material_code)

    def _calculate_trend(self, demand_series):
        """Trend hesapla"""
        if len(demand_series) < 2:
            return 0
        
        x = np.arange(len(demand_series))
        y = np.array(demand_series)
        
        try:
            # Doğrusal regresyon
            slope, _ = np.polyfit(x, y, 1)
            trend = slope / (np.mean(y) + 1e-10)
            return trend
        except:
            return 0

    def _get_pattern_for_material_fallback(self, material_code):
        """Fallback pattern belirleme"""
        material = self.material_data[material_code]
        historical = material['historical_demand']
        
        if not historical:
            return 'STANDART'
        
        # Em_Stok.py mantığına uygun
        cv = np.std(historical) / (np.mean(historical) + 1e-10)
        zero_ratio = sum(1 for d in historical if d == 0) / len(historical)
        
        if zero_ratio > 0.875:
            return 'SIFIR_TALEP'
        elif zero_ratio > 0.75:
            return 'ARALIKLI_DUSUK'
        elif zero_ratio > 0.5:
            return 'ARALIKLI_YUKSEK'
        elif cv > 0.8:
            return 'ASIRI_DEGISKEN'
        elif cv > 0.6:
            return 'YUKSEK_DEGISKEN'
        elif cv > 0.4:
            return 'DEGISKEN'
        else:
            # Trend analizi
            trend = self._calculate_trend(historical)
            if trend > 0.1:
                return 'DUZENLI_ARTS'
            elif trend < -0.1:
                return 'DUZENLI_AZALIS'
            elif np.mean(historical) > 1000:
                return 'DUZENLI_YUKSEK'
            else:
                return 'DUZENLI_SABIT'
#
    def load_material_data(self, excel_path):
        """Malzeme verilerini yükle - GÜNCELLENDİ"""
        try:
            print(f"📂 Excel dosyası okunuyor: {excel_path}")
            
            # Excel'i çok-sheet oku
            try:
                sheets = pd.read_excel(excel_path, sheet_name=None)
            except Exception as e:
                print(f"❌ Excel okuma hatası: {e}")
                return False

            # Sheet seçimleri (isimler yoksa ilk sheet)
            def _pick_sheet(names):
                for n in names:
                    if n in sheets:
                        return sheets[n]
                # fallback: ilk sheet
                return next(iter(sheets.values()))

            df = _pick_sheet(["Materials", "Temel_Veriler", "Temel_Veriler (2)"])
            df_mat_sup = sheets.get("MaterialSuppliers") or sheets.get("Malzeme_Tedarikciler")
            df_suppliers = sheets.get("Suppliers") or sheets.get("Tedarikciler")

            
            print(f"✅ Excel yüklendi: {len(df)} satır, {len(df.columns)} sütun")
            print(f"📋 Sütunlar: {list(df.columns)}")
            
            # Gerekli sütunları kontrol et
            required_cols = [
                'Malzeme_Kodu', 'Malzeme_Aciklama', 'Mal_Grubu',
                'Dönem_Başı_Stok', 'Termin_Süresi', 'Tedarik_Parti_Büyüklüğü'
            ]
            
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                print(f"❌ Eksik zorunlu sütunlar: {missing_cols}")
                return False
            
            # Opsiyonel sütunları kontrol et
            optional_cols = {
                'Açık_Sipariş_Miktarı': 0,
                'Açık_Sipariş_Termin': [],
                'Tedarikçi_Kodu': 'SUP001',  # Varsayılan tedarikçi
                'Birim_Maliyet': 100.0,
                'Stok_Tutma_Oranı': 0.2,
                'Stok_Tükenme_Maliyeti': 500.0
            }
            
            # Haftalık talep sütunlarını bul (W1, W2, ...)
            week_cols = []
            for col in df.columns:
                col_str = str(col).strip().upper()

                # W ile başlayan sütunlar
                if col_str.startswith('W'):

                    # W'nun ardından gelen kısmı al
                    num_part = col_str[1:]

                    if num_part.isdigit():
                        week_number = int(num_part)
                        if 1 <= week_number <= 104:  # 104 haftaya kadar destek
                            week_cols.append(col)
            
            # W sütunlarını sırala
            def get_week_number(col_name):
                try:
                    col_str = str(col_name).upper()
                    if col_str.startswith('W'):
                        num_str = col_str[1:].strip()
                        return int(num_str) if num_str.isdigit() else 999
                    return 999
                except:
                    return 999
            
            week_cols = sorted(week_cols, key=get_week_number)
            
            print(f"📅 Haftalık talep sütunları bulundu: {len(week_cols)} adet")
            print(f"   İlk hafta: {week_cols[0] if week_cols else 'Yok'}")
            print(f"   Son hafta: {week_cols[-1] if week_cols else 'Yok'}")
            
            # Eğer 104'ten fazla hafta varsa uyar
            if len(week_cols) > 104:
                print(f"⚠️  UYARI: {len(week_cols)} hafta bulundu, ilk 104 hafta kullanılacak")
                week_cols = week_cols[:104]
            
            # Veriyi işle
            material_count = 0
            error_count = 0

            # --- NEW: Suppliers master yükle ---
            if df_suppliers is not None and isinstance(df_suppliers, pd.DataFrame) and len(df_suppliers) > 0:
                try:
                    for _, srow in df_suppliers.iterrows():
                        sid = str(srow.get("Tedarikçi_Kodu", "")).strip()
                        if not sid or sid.lower() in ["nan", "null"]:
                            continue

                        # LT mean/std
                        lt_mean = srow.get("LT_Ortalama_Gün", None)
                        lt_std = srow.get("LT_Std_Gün", None)

                        # Factor
                        sf = srow.get("Supplier_Factor", 1.0)
                        try:
                            sf = float(sf)
                        except:
                            sf = 1.0
                        sf = max(0.5, min(2.5, sf))

                        # Eğer lt_mean yoksa factor ile base'e uygulanacak, burada None kalsın
                        try:
                            lt_mean = float(lt_mean) if pd.notna(lt_mean) else None
                        except:
                            lt_mean = None
                        try:
                            lt_std = float(lt_std) if pd.notna(lt_std) else None
                        except:
                            lt_std = None

                        # supplier_analyzer data inject
                        # supplier_analyzer.supplier_data[sid] yapısını kullanıyoruz
                        base = self.supplier_analyzer.supplier_data[sid]
                        if lt_mean is not None:
                            base["lead_times"].append(lt_mean)
                        if lt_std is not None:
                            base["lead_time_std"] = lt_std
                        base["performance_score"] = float(srow.get("OnTimeRate", base.get("performance_score", 0.7)) or 0.7)
                        base["risk_score"] = 1.0 - base["performance_score"]
                        base["supplier_factor"] = sf
                except Exception as e:
                    print(f"⚠️ Suppliers sheet yüklenemedi: {e}")

            
            # --- NEW: MaterialSuppliers map ---
            mat_sup_map = {}

            if df_mat_sup is not None and isinstance(df_mat_sup, pd.DataFrame) and len(df_mat_sup) > 0:
                for _, ms in df_mat_sup.iterrows():
                    mcode = str(ms.get("Malzeme_Kodu", "")).strip()
                    sid = str(ms.get("Tedarikçi_Kodu", "")).strip()
                    if not mcode or not sid or mcode.lower() in ["nan","null"] or sid.lower() in ["nan","null"]:
                        continue

                    try:
                        share = float(ms.get("Pay", 1.0))
                    except:
                        share = 1.0
                    share = max(0.0, share)

                    try:
                        open_qty = float(ms.get("Açık_Bakiye", 0.0) or 0.0)
                    except:
                        open_qty = 0.0

                    planned_due = ms.get("Planlı_Termin", None)

                    # unit_cost olası kolon adları
                    unit_cost = None
                    for k in ["Birim_Maliyet", "Unit_Cost", "UnitCost", "Maliyet", "Cost"]:
                        if k in df_mat_sup.columns:
                            unit_cost = ms.get(k, None)
                            break
                    try:
                        unit_cost = float(unit_cost) if pd.notna(unit_cost) else None
                    except:
                        unit_cost = None

                    mat_sup_map.setdefault(mcode, []).append({
                        "supplier_id": sid,
                        "share": share,
                        "open_qty": open_qty,
                        "planned_due": planned_due,
                        "unit_cost": unit_cost
                    })
            
            # normalize share per material
            for mcode, lst in mat_sup_map.items():
                s = sum(x["share"] for x in lst)
                if s > 0:
                    for x in lst:
                        x["share"] = x["share"] / s
                else:
                    # hepsi 0 ise eşit dağıt
                    k = len(lst)
                    for x in lst:
                        x["share"] = 1.0 / k

            for idx, row in df.iterrows():
                try:
                    material_code = str(row['Malzeme_Kodu']).strip()
                    
                    # Eğer boşsa atla
                    if not material_code or material_code.lower() in ['nan', 'null', '']:
                        continue
                    
                    # Haftalık talepleri al
                    weekly_demands = []
                    for week_col in week_cols:
                        val = row[week_col]
                        demand = self.parse_excel_number(val)
                        
                        # Talep değerini kontrol et
                        if np.isinf(demand) or np.isnan(demand):
                            print(f"⚠️ {material_code} için {week_col} talep değeri geçersiz: {val}")
                            demand = 0.0
                        
                        # Talep değerini sınırla
                        demand = min(1000000, max(0, demand))
                        
                        weekly_demands.append(demand)
                    
                    # Diğer sayısal alanları parse_excel_number ile oku
                    initial_stock = self.parse_excel_number(row['Dönem_Başı_Stok'])

                    # NEW: Outlier cap (winsorize) - tuning ile seçimli
                    try:
                        if hasattr(self, "tuning") and self.tuning is not None and self.tuning.use_outlier_cap:
                            vals = [float(x) for x in weekly_demands if x is not None and not np.isnan(x)]
                            if len(vals) >= 4:
                                cap = float(np.quantile(np.array(vals, dtype=float), float(self.tuning.winsorize_p)))
                                weekly_demands = [min(float(x), cap) if x is not None and not np.isnan(x) else x for x in weekly_demands]
                    except Exception as e:
                        print(f"⚠️ Outlier cap uygulanamadı: {e}")

                    lead_time = self.parse_excel_number(row['Termin_Süresi'])
                    eoq = self.parse_excel_number(row['Tedarik_Parti_Büyüklüğü'])
                    
                    # Opsiyonel alanlar
                    open_po_qty = self.parse_excel_number(row['Açık_Sipariş_Miktarı']) if 'Açık_Sipariş_Miktarı' in df.columns else 0
                    
                    # Açık sipariş termin tarihi
                    open_po_due = []
                    if 'Açık_Sipariş_Termin' in df.columns:
                        open_po_due = self._parse_due_dates(row['Açık_Sipariş_Termin'])
                    
                    # Tedarikçi kodu
                    supplier_id = 'SUP001'  # Varsayılan
                    if 'Tedarikçi_Kodu' in df.columns:
                        supplier_val = row['Tedarikçi_Kodu']
                        if pd.notna(supplier_val):
                            supplier_id = str(supplier_val).strip()
                            if not supplier_id:
                                supplier_id = 'SUP001'
                    
                    # Birim maliyet
                    unit_cost = 100.0
                    if 'Birim_Maliyet' in df.columns:
                        unit_cost = self.parse_excel_number(row['Birim_Maliyet'])
                    
                    # Stok tutma oranı
                    holding_rate = 0.2
                    if 'Stok_Tutma_Oranı' in df.columns:
                        holding_rate = min(1.0, max(0.01, self.parse_excel_number(row['Stok_Tutma_Oranı'])))
                    
                    # Stok tükenme maliyeti
                    shortage_cost = 500.0
                    if 'Stok_Tükenme_Maliyeti' in df.columns:
                        shortage_cost = max(0, self.parse_excel_number(row['Stok_Tükenme_Maliyeti']))
                    
                    # --- NEW: Çoklu tedarikçi seti ---
                    suppliers_list = mat_sup_map.get(material_code, None)

                    supplier_primary = supplier_id
                    supplier_factor_eff = 1.0

                    if suppliers_list:
                        # primary = max share
                        supplier_primary = max(suppliers_list, key=lambda x: x.get("share", 0)).get("supplier_id", supplier_id)

                        # factor_eff = ağırlıklı supplier_factor (Suppliers sheet varsa oradan, yoksa 1.0)
                        eff = 0.0
                        for x in suppliers_list:
                            sid = x["supplier_id"]
                            sf = 1.0
                            try:
                                sf = float(self.supplier_analyzer.supplier_data[sid].get("supplier_factor", 1.0))
                            except:
                                sf = 1.0
                            eff += x["share"] * sf
                        supplier_factor_eff = max(0.5, min(2.5, eff))
                    else:
                        # tek supplier: Suppliers sheet factor varsa al
                        try:
                            supplier_factor_eff = float(self.supplier_analyzer.supplier_data[supplier_id].get("supplier_factor", 1.0))
                        except:
                            supplier_factor_eff = 1.0
                        supplier_factor_eff = max(0.5, min(2.5, supplier_factor_eff))


                    # Malzeme verisini kaydet
                    self.material_data[material_code] = {
                        'code': material_code,
                        'description': str(row.get('Malzeme_Aciklama', material_code)),
                        'group': str(row.get('Mal_Grubu', 'GENEL')),
                        'initial_stock': int(max(0, initial_stock)),
                        'lead_time_days': int(max(1, lead_time)),
                        'eoq': int(max(1, eoq)),
                        'open_po_qty': int(max(0, open_po_qty)),
                        'open_po_due': open_po_due,
                        'supplier_id': supplier_id,
                        'unit_cost': float(unit_cost),
                        'holding_rate': float(holding_rate),
                        'shortage_cost': float(shortage_cost),
                        'historical_demand': [float(d) for d in weekly_demands],
                        'suppliers': suppliers_list or [{"supplier_id": supplier_primary, "share": 1.0, "open_qty": open_po_qty, "planned_due": None}],
                        'supplier_factor_eff': supplier_factor_eff,
                    }
                    
                    material_count += 1
                    
                    # DEBUG: İlk 3 malzemeyi göster
                    if material_count <= 3:
                        if self.verbose2:
                            print(f"   Örnek {material_count}: {material_code}")
                            print(f"     Stok: {initial_stock}, Termin: {lead_time}, EOQ: {eoq}")
                            print(f"     Tedarikçi: {supplier_id}")
                            print(f"     Maliyet: {unit_cost}, Tutma Oranı: {holding_rate}")
                            print(f"     W1: {weekly_demands[0] if weekly_demands else 0}, ...")
                        
                except Exception as e:
                    error_count += 1
                    print(f"   ❌ Satır {idx+2} işlenirken hata: {str(e)[:100]}")
                    continue
            
            if self.verbose2:
                print(f"✅ {material_count} malzeme başarıyla yüklendi")
                if error_count > 0:
                    print(f"⚠️  {error_count} satırda hata oluştu")
                
                if material_count == 0:
                    print("❌ Hiç malzeme yüklenemedi!")
                    return False
            
                # Tedarikçi istatistikleri
                if material_count > 0:
                    suppliers = set()
                    for data in self.material_data.values():
                        suppliers.add(data['supplier_id'])                
                        
                    print(f"🏭 {len(suppliers)} farklı tedarikçi tespit edildi:")

                    for supplier in list(suppliers)[:10]:  # İlk 10'u göster
                        count = sum(1 for d in self.material_data.values() if d['supplier_id'] == supplier)
                        print(f"   • {supplier}: {count} malzeme")
                    
                    if len(suppliers) > 10:
                        print(f"   ... ve {len(suppliers) - 10} tedarikçi daha")

            
                print("DEBUG supplier ids:", list(self.supplier_analyzer.supplier_data.keys())[:10])
                some = next(iter(self.material_data.values()))
           
                print("DEBUG sample material suppliers:", some.get("suppliers"))
                print("DEBUG sample supplier_factor_eff:", some.get("supplier_factor_eff"))

            return True
                
        except Exception as e:
            print(f"❌ Veri yükleme hatası: {e}")
            import traceback
            traceback.print_exc()
            return False

    def _parse_money(self, v, default=0.0):
        """₺, TL, virgül/nokta gibi formatlardan güvenli float çevirir."""
        try:
            if v is None:
                return default
            if isinstance(v, (int, float)):
                return float(v)

            s = str(v).strip()
            if not s:
                return default

            # Para sembol/metin temizle
            for ch in ["₺", "TL", "TRY", "try", "tl"]:
                s = s.replace(ch, "")
            s = s.replace(" ", "")

            # 1.234,56 -> 1234.56
            if "," in s and "." in s:
                s = s.replace(".", "").replace(",", ".")
            else:
                s = s.replace(",", ".")

            return float(s)
        except Exception:
            return default

    def _pick_first_present(self, row_dict: dict, keys: list):
        """Row dict içinde ilk bulunan anahtarın değerini döndürür."""
        for k in keys:
            if k in row_dict and row_dict.get(k) not in (None, ""):
                return row_dict.get(k)
        return None

    def _pick_unit_cost(self, row_dict: dict) -> float:
        """Excel satırından birim maliyet kolonunu yakalar (farklı adlar dahil)."""
        candidates = [
            "unit_cost", "Unit_Cost", "UNIT_COST",
            "unit price", "Unit Price", "UNIT_PRICE",
            "Birim_Fiyat", "Birim Fiyat", "BIRIM_FIYAT",
            "Birim_Maliyet", "Birim Maliyet",
            "Malzeme Maliyeti", "malzeme_maliyeti",
            "std_cost", "Std_Cost", "Standard_Cost", "Standard Cost",
            "cost", "Cost", "price", "Price"
        ]
        v = self._pick_first_present(row_dict, candidates)
        x = self._parse_money(v, 0.0)
        return x if x > 0 else 0.0

    def _pick_holding_rate(self, row_dict: dict, default=0.01) -> float:
        """Holding rate kolonu varsa alır, yoksa default döner."""
        candidates = [
            "holding_rate", "Holding_Rate", "HOLDING_RATE",
            "Holding Rate", "Elde_Tutma_Orani", "Elde Tutma Oranı"
        ]
        v = self._pick_first_present(row_dict, candidates)
        x = self._parse_money(v, default)
        # oran 0 olmasın diye
        if x <= 0:
            x = default
        # %1 yazıldıysa 1.0 gelirse 0.01'e çevir
        if x > 1.0:
            x = x / 100.0
        return float(x)

    def _parse_due_dates(self, due_date_str):
        """Termin tarihlerini işle"""
        if pd.isna(due_date_str):
            return []
        
        try:
            if isinstance(due_date_str, str):
                dates = due_date_str.split(',')
                parsed_dates = []
                for d in dates:
                    if d.strip():
                        parsed_date = self._parse_single_date(d.strip())
                        if parsed_date:
                            parsed_dates.append(parsed_date)
                return parsed_dates
            elif isinstance(due_date_str, (datetime, pd.Timestamp)):
                return [due_date_str]
            else:
                return []
        except Exception as e:
            print(f"Tarih parse hatası: {e}, değer: {due_date_str}")
            return []

    def _parse_single_date(self, date_str):
        """Tek tarihi parse et"""
        try:
            if isinstance(date_str, (datetime, pd.Timestamp)):
                return date_str
            
            if isinstance(date_str, (int, float)):
                try:
                    return pd.to_datetime(date_str, unit='D', origin='1899-12-30')
                except:
                    return datetime.now() + timedelta(days=30)
            
            if isinstance(date_str, str):
                date_str = date_str.strip()
                
                if not date_str:
                    return datetime.now() + timedelta(days=30)
                
                date_formats = [
                    '%d.%m.%Y', '%d/%m/%Y', '%d-%m-%Y',
                    '%Y.%m.%d', '%Y/%m/%d', '%Y-%m-%d',
                    '%d.%m.%y', '%d/%m/%y', '%d-%m-%y',
                    '%d %b %Y', '%d %B %Y'
                ]
                
                for fmt in date_formats:
                    try:
                        return datetime.strptime(date_str, fmt)
                    except:
                        continue
                
                try:
                    return pd.to_datetime(date_str, dayfirst=True)
                except:
                    pass
            
            return datetime.now() + timedelta(days=30)
            
        except Exception as e:
            print(f"Tek tarih parse hatası: {e}, değer: {date_str}")
            return datetime.now() + timedelta(days=30)

    def parse_excel_number(self, value):
        """Excel'den gelen sayıları parse et"""
        try:
            if pd.isna(value):
                return 0.0
            
            if isinstance(value, (int, float)):
                result = float(value)
                if np.isinf(result) or np.isnan(result):
                    print(f"⚠️ Infinity/NaN tespit edildi: {value} -> 0.0 yapıldı")
                    return 0.0
                return result
            
            value_str = str(value).strip()
            
            if not value_str or value_str.lower() in ['nan', 'null', 'none', '']:
                return 0.0
            
            temp = value_str.replace('.', '')
            temp = temp.replace(',', '.')
            
            if temp.count('.') > 1:
                parts = temp.split('.')
                temp = ''.join(parts[:-1]) + '.' + parts[-1]
            
            result = float(temp)
            
            if np.isinf(result) or np.isnan(result):
                print(f"⚠️ Parse sonrası infinity/NaN tespit edildi: '{value_str}' -> 0.0 yapıldı")
                return 0.0
            
            if result < 0:
                print(f"⚠️ Negatif değer: {value_str} -> 0.0 yapıldı")
                return 0.0
                
            return result
            
        except Exception as e:
            print(f"⚠️ Sayı parse hatası: '{value}' -> 0.0 yapıldı. Hata: {str(e)[:50]}")
            return 0.0

    # AI SİSTEMİ METODLARI
    def _create_basic_ai_system(self):
        """Basit AI sistemi oluştur (Em_Stok yoksa)"""
        class BasicAI:
            def calculate_comprehensive_safety_stock(self, weekly_data, lead_time_days, material_info=None):
                return {
                    'ai_ss': np.mean(weekly_data) * lead_time_days * 0.3 if weekly_data else 0,
                    'pattern': 'STANDART',
                    'ai_multiplier': 1.0,
                    'zero_ratio': 0,
                    'cv': 0
                }
        return BasicAI()

    # SİMÜLASYON METODLARI
    def set_simulation_parameters(self, n_simulations, weeks_to_simulate, advanced_models=None, tuning=None):
        # Bu fonksiyonda çok print olabiliyor; verbose kapalıysa sessiz olsun
        print = self._log
        self.n_simulations = int(n_simulations)
        self.weeks_to_simulate = int(weeks_to_simulate)

        # NEW: tek kaynak olsun
        self.simulation_weeks = int(weeks_to_simulate)

        if advanced_models:
            self.advanced_models.update(advanced_models)

        if tuning is not None:
            tuning.clamp()
            self.tuning = tuning

        # Monte Carlo simülatörüne aktar
        if hasattr(self, "monte_carlo") and self.monte_carlo is not None:
            self.monte_carlo.n_simulations = int(n_simulations)

            # advanced modelleri de aktar
            if hasattr(self.monte_carlo, 'advanced_models'):
                self.monte_carlo.advanced_models = self.advanced_models

            # tuning'i de aktar
            if hasattr(self, "tuning") and self.tuning is not None:
                self.monte_carlo.tuning = self.tuning

        print(f"⚙️ Simülasyon parametreleri ayarlandı:")
        print(f"   • Hafta: {weeks_to_simulate}")
        print(f"   • Simülasyon sayısı: {n_simulations}")
        print(f"   • Gelişmiş modeller: {self.advanced_models}")

    def run_simulation_for_material(self, material_code, weeks_to_simulate=None):
        """Tek malzeme için gelişmiş simülasyon - GÜNCELLENDİ"""
        # Bu fonksiyon aşırı print üretiyor -> UI'yı ve thread'i yavaşlatıyor.
        # print'i _log'a yönlendiriyoruz (verbose=False iken sessiz).
        print = self._log
        
        
        
        if material_code not in self.material_data:
            print(f"❌ Malzeme bulunamadı: {material_code}")
            return None
        
        # Zaman ölçümü
        start_time = datetime.now()
        
        if weeks_to_simulate is None:
            weeks_to_simulate = self.simulation_weeks
        
        print(f"\n{'='*60}")
        print(f"🚀 GELİŞMİŞ SIMÜLASYON BAŞLATILIYOR: {material_code}")
        print(f"{'='*60}")
        
        material = self.material_data[material_code]
        historical_data = material['historical_demand']
        
        # 1. AI analizi
        print(f"\n   🤖 AI ANALİZİ...")
        try:
            ai_result = self._get_ai_analysis(material, historical_data)
            ai_ss = ai_result.get('ai_ss', 0)
            pattern = ai_result.get('pattern', 'STANDART')
            print(f"     ✅ Pattern: {pattern}, SS: {ai_ss:.2f}")
        except Exception as e:
            print(f"     ⚠️ AI analiz hatası: {e}")
            ai_result = {'pattern': 'STANDART', 'ai_ss': 0, 'ai_multiplier': 1.0}
            ai_ss = 0
            pattern = 'STANDART'
        
        # 2. Optimize edilmiş parametreler
        print(f"   ⚙️ PARAMETRE OPTİMİZASYONU...")

        # Malzeme parametrelerini optimize et
        optimized_material = self.optimize_material_parameters(material_code, ai_ss)

        # Optimize edilmiş parametrelerle simülasyon hazırla
        sim_params = self._prepare_simulation_params_optimized(
            optimized_material, historical_data, ai_result, {'name': 'Normal'}
        )
        
        # 3. Simülasyon
        print(f"   🎲 MONTE CARLO SIMÜLASYONU...")
        
        mc_results = self.monte_carlo.simulate_inventory_path_enhanced(
            sim_params, weeks_to_simulate, self.advanced_models
        )
        
        mc_usage = mc_results.get("model_usage", {}) if isinstance(mc_results, dict) else {}

        sim_duration = (datetime.now() - start_time).total_seconds()
        
        # 4. Sonuç analizi
        service_level = mc_results.get('service_level_actual', 0)
        stockout_prob = np.mean(mc_results.get('stockout_probability', [0]))
        cvar = mc_results.get('cvar_95', 0)
        
        print(f"\n   📊 SIMÜLASYON SONUÇLARI:")
        print(f"      • Servis Seviyesi: {service_level:.3f} (%{service_level*100:.1f})")
        print(f"      • Stok Tükenme Olasılığı: {stockout_prob:.3f}")
        print(f"      • CVaR (95%): {cvar:.1f}")
        print(f"      • Süre: {sim_duration:.2f} saniye")
        
        # 5. AI öğrenme
        ai_learning_update = None
        if self.advanced_models.get('use_ai_learning', True):
            print(f"   🧠 AI ÖĞRENME...")
            ai_learning_update = self._update_ai_learning(material, ai_result, mc_results)
        
        # 6. Sonuçları birleştir
        result = self._compile_results(
        optimized_material,
        ai_result, 
        {'name': 'Normal'}, 
        mc_results, 
        ai_learning_update, 
        weeks_to_simulate,
        mc_usage  # NEW
    )
        
        total_duration = (datetime.now() - start_time).total_seconds()
        
        print(f"\n✅ SIMÜLASYON TAMAMLANDI: {material_code}")
        print(f"   ⏱️ Toplam süre: {total_duration:.2f} saniye")
        print(f"   🎯 Hedef Servis: %95")
        print(f"   📊 Gerçekleşen Servis: %{service_level*100:.1f}")
        print(f"   📈 Fark: %{(service_level-0.95)*100:.1f}")
        print(f"{'='*60}\n")
        
        self.simulation_results[material_code] = result
        return result

    def check_initial_stock_adequacy(self, material_code):
        """Başlangıç stok yeterliliğini kontrol et - GÜNCELLENDİ"""
        if material_code not in self.material_data:
            return None
        
        material = self.material_data[material_code]
        historical = material['historical_demand']
        
        if not historical:
            return {'adequate': True, 'message': 'Yetersiz veri'}
        
        mean_demand = np.mean(historical)
        std_demand = np.std(historical)
        cv = std_demand / (mean_demand + 1e-10)
        
        initial_stock = material['initial_stock']
        eoq = material['eoq']
        lead_time_days = material['lead_time_days']
        lead_time_weeks = lead_time_days / 6.0
        
        # CV'ye göre safety stock
        if cv > 0.7:
            z_score = stats.norm.ppf(0.99)
            safety_factor = 1.5
        elif cv > 0.4:
            z_score = stats.norm.ppf(0.95)
            safety_factor = 1.2
        else:
            z_score = stats.norm.ppf(0.90)
            safety_factor = 1.0
        
        safety_stock = z_score * std_demand * np.sqrt(lead_time_weeks) * safety_factor
        
        # Kritik eşikler
        # 1. MUTLAK MINIMUM: 1 haftalık talep + safety stock
        absolute_min = mean_demand + safety_stock
        
        # 2. ÖNERİLEN: ROP (Lead time demand + safety stock)
        lead_time_demand = mean_demand * lead_time_weeks
        recommended = lead_time_demand + safety_stock
        
        # 3. İDEAL: ROP + 1 haftalık talep
        ideal = recommended + mean_demand
        
        adequate = initial_stock >= absolute_min
        status = "YETERLİ" if adequate else "KRİTİK EKSİK"
        
        result = {
            'adequate': adequate,
            'status': status,
            'current': initial_stock,
            'absolute_min': absolute_min,
            'recommended': recommended,
            'ideal': ideal,
            'cv': cv,
            'safety_stock': safety_stock,
            'lead_time_demand': lead_time_demand,
            'message': f"Mevcut: {initial_stock}, Mutlak Min: {absolute_min:.0f}, Önerilen: {recommended:.0f}"
        }
        
        if not adequate:
            shortage = absolute_min - initial_stock
            result['critical_shortage'] = shortage
            result['action'] = f"ACİL: Stok {shortage:.0f} birim artırılmalı!"
            result['risk_level'] = "YÜKSEK"
        elif initial_stock < recommended:
            result['action'] = f"Stok {recommended - initial_stock:.0f} birim artırılmalı"
            result['risk_level'] = "ORTA"
        else:
            result['action'] = "Stok seviyesi uygun"
            result['risk_level'] = "DÜŞÜK"
        
        return result

    def pre_simulation_check(self, material_code):
        """Simülasyon öncesi kritik kontroller"""
        print(f"\n🔍 SIMÜLASYON ÖNCESİ KONTROLLER: {material_code}")
        print("="*50)
        
        material = self.material_data[material_code]
        
        # 1. Başlangıç stok kontrolü
        stock_check = self.check_initial_stock_adequacy(material_code)
        if stock_check:
            print(f"📦 BAŞLANGIÇ STOK DURUMU: {stock_check['status']}")
            print(f"   • Mevcut: {stock_check['current']}")
            print(f"   • Minimum Gerekli: {stock_check['min_required']:.0f}")
            print(f"   • Önerilen: {stock_check['recommended']:.0f}")
            if not stock_check['adequate']:
                print(f"   ⚠️ UYARI: {stock_check['message']}")
                print(f"   💡 ÖNERİ: {stock_check.get('action', 'Stok artırılmalı')}")
        
        # 2. EOQ-ROP uyumu
        historical = material['historical_demand']
        mean_demand = np.mean(historical) if historical else 0
        eoq = material['eoq']
        rop_estimate = mean_demand * (material['lead_time_days'] / 6.0) * 1.5
        
        print(f"\n📊 EOQ-ROP UYUM ANALİZİ:")
        print(f"   • EOQ: {eoq}")
        print(f"   • Tahmini ROP: {rop_estimate:.0f}")
        
        eoq_ratio = eoq / (rop_estimate + 1e-10)
        if eoq_ratio < 0.5:
            print(f"   ⚠️ UYARI: EOQ çok küçük (ROP'un %{eoq_ratio*100:.0f}'i)")
            print(f"   💡 ÖNERİ: EOQ en az {rop_estimate * 0.8:.0f} olmalı")
        elif eoq_ratio > 3:
            print(f"   ⚠️ UYARI: EOQ çok büyük (ROP'un %{eoq_ratio*100:.0f}'i)")
            print(f"   💡 ÖNERİ: EOQ en fazla {rop_estimate * 2:.0f} olmalı")
        else:
            print(f"   ✅ EOQ-ROP uyumu iyi")
        
        # 3. Talep değişkenliği
        if historical and len(historical) > 1:
            cv = np.std(historical) / (np.mean(historical) + 1e-10)
            print(f"\n📈 TALEP DEĞİŞKENLİĞİ:")
            print(f"   • CV: {cv:.2f}")
            if cv > 0.7:
                print(f"   ⚠️ UYARI: Yüksek talep değişkenliği (CV > 0.7)")
                print(f"   💡 ÖNERİ: Safety stock artırılmalı")
            elif cv < 0.3:
                print(f"   ✅ Düşük talep değişkenliği")
        
        print("="*50)
        
        return stock_check['adequate'] if stock_check else True

    # DİĞER YARDIMCI METODLAR
    def _get_ai_analysis(self, material, historical_data):
        """AI analizi yap - CV değerini düzelt"""
        try:
            ai_result = self.ai_system.calculate_comprehensive_safety_stock(
                weekly_data=historical_data[-8:] if len(historical_data) >= 8 else historical_data,
                lead_time_days=material['lead_time_days'],
                material_info={
                    'group': material['group'],
                    'code': material['code'],
                    'desc': material['description']
                }
            )
            
            # CV değerini kontrol et ve düzelt
            if 'cv' not in ai_result or ai_result['cv'] == 0:
                if historical_data and len(historical_data) > 1:
                    # Sıfır olmayan değerleri al
                    non_zero = [d for d in historical_data if d > 0]
                    if non_zero and len(non_zero) > 1:
                        mean_val = np.mean(non_zero)
                        if mean_val > 0:
                            cv = np.std(non_zero) / mean_val
                            ai_result['cv'] = cv
                        else:
                            ai_result['cv'] = 0
                    else:
                        ai_result['cv'] = 0.1  # Varsayılan düşük CV
            
            # Zero ratio'yu da kontrol et
            if 'zero_ratio' not in ai_result:
                if historical_data:
                    zero_count = sum(1 for d in historical_data if d == 0)
                    ai_result['zero_ratio'] = zero_count / len(historical_data)
                else:
                    ai_result['zero_ratio'] = 0
            
            # Pattern'i kontrol et
            if 'pattern' not in ai_result:
                # Pattern hesapla
                cv = ai_result.get('cv', 0)
                zero_ratio = ai_result.get('zero_ratio', 0)
                
                if zero_ratio > 0.875:
                    pattern = 'SIFIR_TALEP'
                elif zero_ratio > 0.75:
                    pattern = 'ARALIKLI_DUSUK'
                elif zero_ratio > 0.5:
                    pattern = 'ARALIKLI_YUKSEK'
                elif cv > 0.8:
                    pattern = 'ASIRI_DEGISKEN'
                elif cv > 0.6:
                    pattern = 'YUKSEK_DEGISKEN'
                elif cv > 0.4:
                    pattern = 'DEGISKEN'
                else:
                    pattern = 'STANDART'
                
                ai_result['pattern'] = pattern
            
            return ai_result
            
        except Exception as e:
            print(f"AI analiz hatası: {e}")
            return {
                'pattern': 'STANDART', 
                'ai_ss': 0, 
                'ai_multiplier': 1.0,
                'cv': 0.1,
                'zero_ratio': 0
            }

    def _prepare_simulation_params(self, material, historical_data, ai_result, regime_params):
        """Simülasyon parametrelerini hazırla - DÜZELTİLDİ"""
        
        # TALEP ANALİZİ
        if historical_data:
            non_zero = [d for d in historical_data if d > 0]
            mean_demand = np.mean(historical_data) if historical_data else 100
            std_demand = np.std(historical_data) if len(historical_data) > 1 else mean_demand * 0.5
        else:
            mean_demand = 100
            std_demand = 20
        
        std_demand = max(std_demand, mean_demand * 0.1)  # Minimum varyasyon
        
        # REJİM ÇARPANI
        regime_mult = regime_params.get('demand_multiplier', 1.0)
        vol_mult = regime_params.get('volatility_multiplier', 1.0)
        
        adjusted_mean = mean_demand * regime_mult
        adjusted_std = std_demand * vol_mult
        
        # GÜVENLİK STOĞU
        safety_stock = ai_result.get('ai_ss', 0)
        
        # LEAD TIME HESABI (Günü haftaya çevir: 10 gün = 1.67 hafta)
        lead_time_days = material['lead_time_days']
        lead_time_weeks = lead_time_days / 7.0  # Normalde 7 günlük hafta
        
        # Lead Time Demand (haftalık ortalama talep * lead time hafta)
        lead_time_demand = adjusted_mean * lead_time_weeks
        
        # ROP = Lead Time Demand + Safety Stock
        rop = lead_time_demand + safety_stock
        
        # EOQ'yu malzeme verisinden al
        eoq = material['eoq']
        
        # KRİTİK DÜZELTME: EOQ minimum ROP'un %30'u kadar olmalı
        if eoq < rop * 0.3:
            eoq = max(eoq * 2, rop * 0.5)
            print(f"   ⚠️ EOQ çok küçük, {eoq:.0f} yapıldı")
        
        # BAŞLANGIÇ STOĞU - KRİTİK!
        initial_stock = material['initial_stock']
        
        # Eğer başlangıç stoku 0 ise, en az ROP kadar stok olmalı
        # Fakat gerçekçi olmak için mevcut değeri kullan
        if initial_stock < rop:
            # Gerçek hayatta başlangıç stoku düşük olabilir
            # Bu durumda ilk sipariş hemen verilir
            pass
        
        print(f"   📊 Talep: Ort={mean_demand:.1f}, Std={std_demand:.1f}, CV={std_demand/(mean_demand+1e-10):.2f}")
        print(f"   ⏱️ Lead Time: {lead_time_days} gün = {lead_time_weeks:.2f} hafta")
        print(f"   🎯 ROP: {lead_time_demand:.1f} (LT) + {safety_stock:.1f} (SS) = {rop:.1f}")
        print(f"   📦 EOQ: {eoq:.0f}")
        print(f"   🏁 Başlangıç Stok: {initial_stock:.0f}")
        
        return {
            'initial_stock': initial_stock,
            'lead_time_dist': {
                'mean': lead_time_days,  # Gün cinsinden tutuyoruz
                'std': max(1, lead_time_days * 0.3)
            },
            'demand_dist': {
                'mean': adjusted_mean,
                'std': adjusted_std
            },
            'historical_demand': historical_data,
            'eoq': eoq,
            'rop': rop,
            'safety_stock': safety_stock,
            'service_level': 0.95,
            'unit_cost': material.get('unit_cost', 100),
            'material_group': material['group']
        }

    def _prepare_simulation_params_optimized(self, material, historical_data, ai_result, regime_params):
        """Optimize edilmiş simülasyon parametrelerini hazırla - GÜNCELLENDİ"""
        
        # AI Safety Stock'u al
        ai_safety_stock = ai_result.get('ai_ss', 0)
        
        # Malzeme parametrelerini AI safety stock ile optimize et
        optimized_material = self.optimize_material_parameters(material['code'], ai_safety_stock)
        
        # TALEP ANALİZİ
        if historical_data:
            mean_demand = np.mean(historical_data)
            std_demand = np.std(historical_data)
        else:
            mean_demand = 100
            std_demand = 20
        
        # REJİM ÇARPANI
        regime_mult = regime_params.get('demand_multiplier', 1.0)
        vol_mult = regime_params.get('volatility_multiplier', 1.0)
        
        adjusted_mean = mean_demand * regime_mult
        adjusted_std = std_demand * vol_mult
        
        # Optimize edilmiş parametreleri kullan
        if 'optimized_params' in optimized_material:
            opt = optimized_material['optimized_params']
            
            # ROP ve EOQ'yu optimize edilmiş değerlerden al
            rop = opt['optimal_rop']
            eoq = opt['optimal_eoq']
            safety_stock = opt['safety_stock']
            if self.verbose2:
                print(f"   ✅ OPTİMİZE EDİLMİŞ PARAMETRELER:")
                print(f"      • Servis Seviyesi: %{opt['service_level']*100:.0f}")
                print(f"      • Safety Stock: {safety_stock:.0f}")
                print(f"      • ROP: {rop:.0f}")
                print(f"      • EOQ: {eoq}")
        else:
            # Fallback
            lead_time_days = material['lead_time_days']
            lead_time_weeks = lead_time_days / 6.0
            lead_time_demand = adjusted_mean * lead_time_weeks
            
            # Safety Stock
            z_score = stats.norm.ppf(0.95)
            safety_stock = z_score * adjusted_std * np.sqrt(lead_time_weeks)
            safety_stock = max(safety_stock, ai_safety_stock)
            
            rop = lead_time_demand + safety_stock
            eoq = material['eoq']
        
        # BAŞLANGIÇ STOĞU - KRİTİK DÜZELTME!
        initial_stock = material['initial_stock']
        
        # Simülasyon için ideal başlangıç stoku:
        # 1. En az ROP + 1 haftalık talep kadar olmalı
        # 2. Veya mevcut başlangıç stok + ilk sipariş miktarı
        
        target_initial_stock = max(
            rop + mean_demand,  # ROP + 1 haftalık talep
            initial_stock + eoq  # Mevcut stok + ilk sipariş
        )
        
        # Eğer mevcut başlangıç stoku yeterli değilse uyar
        if initial_stock < target_initial_stock * 0.5:
            if self.verbose2:
                print(f"   ⚠️ BAŞLANGIÇ STOK DÜŞÜK: {initial_stock} < {target_initial_stock:.0f}")
                print(f"   💡 ÖNERİ: İlk sipariş öne alınmalı veya başlangıç stoku artırılmalı")
        
        # Simülasyon için başlangıç stoku ayarla
        # Gerçekçi olması için mevcut değeri koru, ama ilk hafta sipariş verilsin
        simulation_initial_stock = initial_stock
        if self.verbose2:
            print(f"   📊 TALEP ANALİZİ:")
            print(f"      • Ortalama: {mean_demand:.1f}")
            print(f"      • Standart Sapma: {std_demand:.1f}")
            print(f"      • CV: {std_demand/(mean_demand+1e-10):.2f}")
            print(f"   ⏱️ LEAD TIME:")
            print(f"      • {material['lead_time_days']} gün = {material['lead_time_days']/6.0:.2f} hafta")
            print(f"   🎯 STOK PARAMETRELERİ:")
            print(f"      • ROP: {rop:.0f}")
            print(f"      • EOQ: {eoq}")
            print(f"      • Safety Stock: {safety_stock:.0f}")
            print(f"   🏁 BAŞLANGIÇ:")
            print(f"      • Stok: {initial_stock}")
        
        use_supplier_perf = self.advanced_models.get('use_supplier_perf', False)

        lt_dist_name = "lognormal"
        lt_mean = material['lead_time_days']
        lt_std = max(1, material['lead_time_days'] * 0.3)

        if use_supplier_perf:
            suppliers = material.get("suppliers", None)

            # demand_level: basit kural (mevcut kodun)
            demand_level = None
            if adjusted_mean > 0 and adjusted_mean >= np.mean([d for d in historical_data if d > 0] or [adjusted_mean]) * 1.2:
                demand_level = "high"
            elif adjusted_mean > 0 and adjusted_mean <= np.mean([d for d in historical_data if d > 0] or [adjusted_mean]) * 0.8:
                demand_level = "low"

            if suppliers and isinstance(suppliers, list) and len(suppliers) > 1:
                # --- MIX: ağırlıklı efektif LT dağılımı ---
                means = []
                vars_ = []
                weights = []

                for s in suppliers:
                    sid = s.get("supplier_id")
                    w = float(s.get("share", 0) or 0)
                    if not sid or w <= 0:
                        continue

                    sup_lt = self.supplier_analyzer.get_supplier_lead_time_distribution(sid, demand_level=demand_level)
                    m = float(sup_lt.get("mean", lt_mean))
                    sd = float(sup_lt.get("std", lt_std))
                    means.append(m)
                    vars_.append(sd * sd)
                    weights.append(w)

                if weights:
                    # normalize
                    sw = sum(weights)
                    weights = [w / sw for w in weights]

                    # mixture mean
                    m_eff = sum(w * m for w, m in zip(weights, means))
                    # mixture var = sum(w*(var + (m - m_eff)^2))
                    v_eff = sum(w * (v + (m - m_eff) ** 2) for w, v, m in zip(weights, vars_, means))
                    sd_eff = max(1.0, v_eff ** 0.5)

                    lt_mean = m_eff
                    lt_std = sd_eff
                    lt_dist_name = "lognormal"  # karışımlar için stabil seçim
            else:
                # --- SINGLE supplier ---
                supplier_id = material.get('supplier_id', None)
                if supplier_id:
                    sup_lt = self.supplier_analyzer.get_supplier_lead_time_distribution(supplier_id, demand_level=demand_level)
                    lt_mean = sup_lt.get("mean", lt_mean)
                    lt_std = sup_lt.get("std", lt_std)
                    lt_dist_name = sup_lt.get("distribution", lt_dist_name)


        return {
            'initial_stock': simulation_initial_stock,
            'lead_time_dist': {
                 'mean': lt_mean,
                 'std': lt_std,
                 'distribution': lt_dist_name
             },
            'demand_dist': {
                'mean': adjusted_mean,
                'std': adjusted_std
            },
            'historical_demand': historical_data,
            'eoq': eoq,
            'rop': rop,
            'safety_stock': safety_stock,
            'service_level': 0.95,
            'unit_cost': material.get('unit_cost', 100),
            'material_group': material['group'],
            'initial_stock_warning': initial_stock < target_initial_stock * 0.5
        }

    def _update_ai_learning(self, material, ai_result, mc_results):
        """AI öğrenmeyi güncelle - Daha hassas ayarlarla"""
        try:
            service_level = mc_results.get('service_level_actual', 0)
            target_service = 0.95
            service_gap = target_service - service_level
            
            current_multiplier = ai_result.get('ai_multiplier', 1.0)
            ai_ss = ai_result.get('ai_ss', 0)
            
            # Hedefe göre ayarlama yüzdesi - daha kademeli
            if service_gap > 0.10:      # %10'dan fazla eksik
                adjustment = 0.20
                reason = f"Servis seviyesi hedefin %{service_gap*100:.0f} altında, acil iyileştirme"
            elif service_gap > 0.05:    # %5-10 arası eksik
                adjustment = 0.12
                reason = f"Servis seviyesi hedefin %{service_gap*100:.0f} altında"
            elif service_gap > 0.02:    # %2-5 arası eksik
                adjustment = 0.06
                reason = f"Servis seviyesi hedefe yakın, küçük artış"
            elif service_gap > 0:       # %0-2 arası eksik
                adjustment = 0.03
                reason = f"Servis seviyesi hedefe çok yakın, ince ayar"
            elif service_gap < -0.05:   # %5 fazla
                adjustment = -0.08
                reason = f"Servis seviyesi hedefin %{abs(service_gap)*100:.0f} üzerinde, aşırı stok"
            elif service_gap < -0.02:   # %2-5 fazla
                adjustment = -0.04
                reason = f"Servis seviyesi hedefin hafif üzerinde"
            else:                       # Hedefe çok yakın
                adjustment = 0.01
                reason = f"Servis seviyesi hedefte, koruyucu artış"
            
            # Yeni çarpanı hesapla
            new_multiplier = current_multiplier * (1 + adjustment)
            new_multiplier = max(0.5, min(3.0, new_multiplier))
            
            # Yeni safety stock
            new_ss = ai_ss * (new_multiplier / current_multiplier) if current_multiplier > 0 else ai_ss * new_multiplier
            
            multiplier_change = ((new_multiplier - current_multiplier) / (current_multiplier + 1e-10)) * 100
            if self.verbose2:
                print(f"   🧠 AI ÖĞRENME GÜNCELLEMESİ:")
                print(f"      • Mevcut Servis: %{service_level*100:.1f}")
                print(f"      • Hedef Servis: %{target_service*100:.0f}")
                print(f"      • Fark: %{service_gap*100:+.1f}")
                print(f"      • Mevcut Çarpan: {current_multiplier:.3f}")
                print(f"      • Yeni Çarpan: {new_multiplier:.3f}")
                print(f"      • Değişim: {multiplier_change:+.1f}%")
                print(f"      • Nedeni: {reason}")
            
            return {
                'old_multiplier': current_multiplier,
                'new_multiplier': new_multiplier,
                'adjustment': multiplier_change,
                'reason': reason,
                'current_ss': ai_ss,
                'recommended_ss': new_ss
            }
            
        except Exception as e:
            print(f"   ❌ AI ÖĞRENME HATASI: {e}")
            import traceback
            traceback.print_exc()
            return None

    def _save_learning_record(self, record):
        """Öğrenme kaydını dosyaya kaydet"""
        try:
            filename = f"ai_learning_history_{datetime.now().strftime('%Y%m')}.json"
            
            # Mevcut kayıtları yükle
            if os.path.exists(filename):
                with open(filename, 'r', encoding='utf-8') as f:
                    history = json.load(f)
            else:
                history = []
            
            # Yeni kaydı ekle
            history.append(record)
            
            # Kaydet
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(history, f, indent=2, ensure_ascii=False)
                
            print(f"   📝 Learning record kaydedildi: {filename}")
            
        except Exception as e:
            print(f"   ⚠️ Learning record kaydetme hatası: {e}")

    def _compile_results(self, material, ai_result, regime_params, mc_results, 
                        ai_learning_update, weeks_to_simulate=13, mc_usage=None):
        """Simülasyon sonuçlarını birleştir - optimized_params ekle"""
        
        # weeks_to_simulate parametresini kontrol et
        if weeks_to_simulate is None:
            weeks_to_simulate = len(mc_results.get('avg_stock', []))
        
        # Tail risk hesapla - yeni metodla
        tail_risk = 0
        if 'shortage_paths' in mc_results:
            tail_risk = self.monte_carlo.calculate_tail_risk_from_simulation(
                mc_results['shortage_paths']
            )
        
        # CV değerini AI analizinden al veya hesapla
        cv = ai_result.get('cv', 0)
        if cv == 0 and material['historical_demand']:
            non_zero = [d for d in material['historical_demand'] if d > 0]
            if non_zero and len(non_zero) > 1:
                mean_val = np.mean(non_zero)
                if mean_val > 0:
                    cv = np.std(non_zero) / mean_val
        
        # AI analizini güncelle
        ai_result['cv'] = cv
        if 'zero_ratio' not in ai_result:
            if material['historical_demand']:
                zero_count = sum(1 for d in material['historical_demand'] if d == 0)
                ai_result['zero_ratio'] = zero_count / len(material['historical_demand'])
            else:
                ai_result['zero_ratio'] = 0
        
        # Copula analizi
        copula_analysis = {
            'correlation': self.copula_model.correlation_matrix[0, 1] 
            if hasattr(self.copula_model, 'correlation_matrix') and self.copula_model.correlation_matrix is not None 
            else 0.7,
            'fitted': hasattr(self.copula_model, 'correlation_matrix') and self.copula_model.correlation_matrix is not None
        }
        
        # Haftalık simülasyon detayları
        weekly_simulation = []
        for week in range(min(weeks_to_simulate, len(mc_results.get('avg_stock', [])))):
            weekly_data = {
                'week': week + 1,
                'avg_stock': mc_results['avg_stock'][week] if week < len(mc_results['avg_stock']) else 0,
                'std_stock': mc_results['std_stock'][week] if week < len(mc_results['std_stock']) else 0,
                'stockout_probability': mc_results['stockout_probability'][week] if week < len(mc_results['stockout_probability']) else 0,
                'expected_shortage': mc_results['expected_shortage'][week] if week < len(mc_results['expected_shortage']) else 0,
                'avg_order': mc_results['avg_orders'][week] if week < len(mc_results['avg_orders']) else 0,
            }
            weekly_simulation.append(weekly_data)
        
        # KRİTİK: material içinde optimized_params varsa al
        optimized_params = material.get('optimized_params', {})

        result = {
            'material_info': material,
            'ai_analysis': ai_result,
            'regime_analysis': regime_params,
            'copula_analysis': copula_analysis,
            'simulation_results': mc_results,
            'ai_learning_update': ai_learning_update,
            'weekly_simulation': weekly_simulation,
            'tail_risk': tail_risk,
            'optimized_params': optimized_params,  # EKLENDİ
            'timestamp': datetime.now().isoformat()
        }

        # --- NEW: Supplier özet alanları (result oluşturulduktan sonra!) ---
        try:
            result["material_info"]["supplier_primary"] = material.get("supplier_id")
            result["material_info"]["supplier_factor_eff"] = float(material.get("supplier_factor_eff", 1.0) or 1.0)
            result["material_info"]["supplier_mix_count"] = len(material.get("suppliers", []) or [])
        except Exception:
            # material_info dict olmayabilir ihtimaline karşı
            pass


        mc_usage = mc_usage or {}
        result["Model_use_copula"] = mc_usage.get("use_copula", False)
        result["Model_copula_orders"] = mc_usage.get("copula_orders", 0)
        result["Model_fallback_lt_orders"] = mc_usage.get("fallback_lt_orders", 0)

        result["Model_use_regime"] = mc_usage.get("use_regime", False)

        result["Model_use_adaptive_ss"] = mc_usage.get("use_adaptive_ss", False)
        result["Model_adaptive_updates"] = mc_usage.get("adaptive_updates", 0)
        
        return result

    def create_excel_template(self, output_path):
        """Excel şablonu oluştur"""
        try:
            import pandas as pd
            from datetime import datetime
            
            # Örnek veri oluştur
            data = {
                'Malzeme_Kodu': ['014090100000000014', '014090100000000015'],
                'Malzeme_Aciklama': ['POLIETILEN KASA L 65CM', 'POLIETILEN KASA M 50CM'],
                'Mal_Grubu': ['Ambalaj Malzemeleri', 'Ambalaj Malzemeleri'],
                'Dönem_Başı_Stok': [427, 210],
                'Termin_Süresi': [10, 8],
                'Tedarik_Parti_Büyüklüğü': [200, 150],
                'Açık_Sipariş_Miktarı': [0, 500],
                'Açık_Sipariş_Termin': ['', '20.02.2024'],
                'Tedarikçi_Kodu': ['TED001', 'TED001'],
                'Birim_Maliyet': [45.50, 38.75],
                'Stok_Tutma_Oranı': [0.20, 0.20],
                'Stok_Tükenme_Maliyeti': [500, 450],
                'W1': [840, 420],
                'W2': [1102, 380],
                'W3': [0, 410],
                'W4': [498, 390],
                'W5': [428, 400],
                'W6': [136, 350],
                'W7': [244, 320],
                'W8': [168, 280],
                'W9': [320, 310],
                'W10': [410, 290],
                'W11': [280, 300],
                'W12': [350, 280],
                'W13': [290, 270],
                'W14': [310, 260],
                'W15': [275, 250],
                'W16': [330, 240]
            }
            
            df = pd.DataFrame(data)
            
            # Excel'e yaz
            df.to_excel(output_path, index=False)
            
            print(f"✅ Excel şablonu oluşturuldu: {output_path}")
            print(f"📋 Toplam {len(df)} örnek satır")
            
            return True
            
        except Exception as e:
            print(f"❌ Şablon oluşturma hatası: {e}")
            return False

    def _get_pattern_for_material(self, material_code):
        """Malzeme için pattern belirle - EM_STOK.PY İLE UYUMLU"""
        if material_code not in self.material_data:
            return 'STANDART'
        
        material = self.material_data[material_code]
        historical = material['historical_demand']
        
        if not historical or len(historical) < 8:
            return 'STANDART'
        
        # Em_Stok.py'deki AdvancedDemandAnalyzer ile UYUMLU pattern belirleme
        # Em_Stok.py'den gerekli istatistikleri hesapla
        cv = np.std(historical) / (np.mean(historical) + 1e-10)
        zero_ratio = sum(1 for d in historical if d == 0) / len(historical)
        
        # Em_Stok.py'deki _determine_pattern mantığına uygun
        if zero_ratio > 0.875:
            return 'SIFIR_TALEP'
        elif zero_ratio > 0.75:
            return 'ARALIKLI_DUSUK'
        elif zero_ratio > 0.5:
            return 'ARALIKLI_YUKSEK'
        elif cv > 0.8:
            return 'ASIRI_DEGISKEN'
        elif cv > 0.6:
            return 'YUKSEK_DEGISKEN'
        elif cv > 0.4:
            return 'DEGISKEN'
        else:
            # Trend analizi yapalım
            if len(historical) >= 4:
                first_half = np.mean(historical[:len(historical)//2])
                second_half = np.mean(historical[len(historical)//2:])
                trend = (second_half - first_half) / (first_half + 1e-10)
                
                if trend > 0.1:
                    return 'DUZENLI_ARTS'
                elif trend < -0.1:
                    return 'DUZENLI_AZALIS'
                elif np.mean(historical) > 1000:
                    return 'DUZENLI_YUKSEK'
                else:
                    return 'DUZENLI_SABIT'
            else:
                return 'STANDART'

    def calculate_financial_impact(self, material_code, old_result, new_result):
        """
        Apply öncesi ve sonrası finansal farkı hesaplar.
        old_result / new_result = simulation_results dict
        """
        try:
            mat = self.material_data.get(material_code, {})
            unit_cost = float(mat.get("unit_cost", 0))
            holding_rate = float(getattr(self.tuning, "holding_cost_rate", 0.20))

            old_stock = float(old_result.get("average_inventory", 0))
            new_stock = float(new_result.get("average_inventory", 0))

            delta_inventory = new_stock - old_stock

            delta_holding = delta_inventory * unit_cost * holding_rate

            return {
                "delta_inventory": delta_inventory,
                "delta_holding_cost": delta_holding
            }
        except Exception:
            return {"delta_inventory": 0, "delta_holding_cost": 0}

    def calculate_risk_service_delta(self, material_code, old_result, new_result):
        try:
            return {
                "delta_cvar": float(new_result.get("cvar95", 0)) - float(old_result.get("cvar95", 0)),
                "delta_service": float(new_result.get("service_level", 0)) - float(old_result.get("service_level", 0))
            }
        except:
            return {"delta_cvar": 0, "delta_service": 0}

    def _get_unit_cost(self, code: str) -> float:
        md = getattr(self, "material_data", {}) or {}
        m = md.get(str(code), {}) if isinstance(md, dict) else {}
        if not isinstance(m, dict):
            return 0.0

        # Yaygın alan adları (sende hangisi varsa onu alacak)
        candidates = [
            "unit_cost", "Unit_Cost", "Birim_Maliyet", "Birim_Fiyat",
            "cost", "price", "std_cost", "Standard_Cost", "malzeme_maliyeti"
        ]
        for k in candidates:
            v = m.get(k, None)
            try:
                if v is None: 
                    continue
                v = float(str(v).replace(",", "."))
                if v > 0:
                    return v
            except:
                pass
        return 0.0

    # Göselleri oluşturma
    def create_visualizations(self, material_code, output_dir):
        """Malzeme için görselleştirmeler oluştur"""
        if material_code not in self.simulation_results:
            print(f"⚠️ {material_code} için simülasyon sonuçları bulunamadı")
            return False
        
        result = self.simulation_results[material_code]
        
        try:
            import matplotlib.pyplot as plt
            import os
            
            # 9 grafik oluştur
            fig = plt.figure(figsize=(18, 12))
            
            # 1. Stok Yolu Dağılımı
            ax1 = plt.subplot(3, 3, 1)
            stock_paths = result['simulation_results']['stock_paths']
            
            # İlk 10 simülasyonu göster
            for i in range(min(10, len(stock_paths))):
                ax1.plot(stock_paths[i], alpha=0.1, linewidth=0.5, color='blue')
            
            # Ortalama ve standart sapma
            avg_stock = result['simulation_results']['avg_stock']
            std_stock = result['simulation_results']['std_stock']
            
            ax1.plot(avg_stock, 'r-', linewidth=2, label='Ortalama')
            ax1.fill_between(range(len(avg_stock)),
                            avg_stock - std_stock,
                            avg_stock + std_stock,
                            alpha=0.2, color='red', label='±1 Std')
            
            ax1.set_title(f'{material_code} - Stok Yolu Dağılımı')
            ax1.set_xlabel('Hafta')
            ax1.set_ylabel('Stok Seviyesi')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 2. Stok Tükenme Olasılığı
            ax2 = plt.subplot(3, 3, 2)
            stockout_prob = result['simulation_results']['stockout_probability']
            weeks = range(1, len(stockout_prob) + 1)
            ax2.plot(weeks, stockout_prob, 'r-', linewidth=2)
            ax2.fill_between(weeks, 0, stockout_prob, alpha=0.3, color='red')
            ax2.axhline(y=0.05, color='g', linestyle='--', label='Hedef (%5)')
            ax2.set_title('Stok Tükenme Olasılığı (Haftalık)')
            ax2.set_xlabel('Hafta')
            ax2.set_ylabel('Olasılık')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # 3. AI Öğrenme Güncellemesi
            ax3 = plt.subplot(3, 3, 3)
            ai_update = result.get('ai_learning_update', {})
            
            if ai_update:
                multipliers = [ai_update.get('old_multiplier', 1.0), 
                            ai_update.get('new_multiplier', 1.0)]
                labels = ['Önceki', 'Yeni']
                colors = ['blue', 'green']
                
                bars = ax3.bar(labels, multipliers, color=colors, alpha=0.7)
                ax3.set_title(f'AI Öğrenme: {material_code}')
                ax3.set_ylabel('SS Çarpanı')
                
                for bar in bars:
                    height = bar.get_height()
                    ax3.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                            f'{height:.3f}', ha='center', va='bottom')
            else:
                ax3.text(0.5, 0.5, 'AI öğrenme güncellemesi yok', 
                        ha='center', va='center', transform=ax3.transAxes)
                ax3.set_title('AI Öğrenme Güncellemesi')
            
            # 4. Talep Dağılımı
            ax4 = plt.subplot(3, 3, 4)
            historical = result['material_info']['historical_demand']
            if historical:
                ax4.hist(historical, bins=15, alpha=0.7, color='orange', edgecolor='black')
                ax4.axvline(x=np.mean(historical), color='red', linestyle='--',
                        label=f'Ort: {np.mean(historical):.1f}')
                ax4.set_title('Tarihsel Talep Dağılımı')
                ax4.set_xlabel('Talep Miktarı')
                ax4.set_ylabel('Frekans')
                ax4.legend()
            
            # 5. Beklenen Açık Miktarı
            ax5 = plt.subplot(3, 3, 5)
            expected_shortage = result['simulation_results']['expected_shortage']
            ax5.plot(weeks, expected_shortage, 'r-', linewidth=2)
            ax5.fill_between(weeks, 0, expected_shortage, alpha=0.3, color='red')
            ax5.set_title('Beklenen Açık Miktarı')
            ax5.set_xlabel('Hafta')
            ax5.set_ylabel('Birim')
            ax5.grid(True, alpha=0.3)
            
            # 6. Servis Seviyesi Trendi
            ax6 = plt.subplot(3, 3, 6)
            # Kümülatif servis seviyesi
            stockout_cumulative = np.cumsum(stockout_prob) / np.arange(1, len(stockout_prob) + 1)
            service_cumulative = 1 - stockout_cumulative
            
            ax6.plot(weeks, service_cumulative, 'g-', linewidth=2)
            ax6.axhline(y=0.95, color='r', linestyle='--', label='Hedef (%95)')
            ax6.set_title('Kümülatif Servis Seviyesi')
            ax6.set_xlabel('Hafta')
            ax6.set_ylabel('Servis Seviyesi')
            ax6.legend()
            ax6.grid(True, alpha=0.3)
            
            # 7. Sipariş Dağılımı
            ax7 = plt.subplot(3, 3, 7)
            if 'order_paths' in result['simulation_results']:
                order_paths = result['simulation_results']['order_paths']
                avg_orders = np.mean(order_paths, axis=0)
                ax7.bar(weeks, avg_orders[:len(weeks)], alpha=0.7, color='purple')
                ax7.set_title('Ortalama Sipariş Miktarı')
                ax7.set_xlabel('Hafta')
                ax7.set_ylabel('Sipariş Miktarı')
                ax7.grid(True, alpha=0.3)
            
            # 8. Risk Göstergeleri
            ax8 = plt.subplot(3, 3, 8)
            risk_metrics = [
                ('Servis', result['simulation_results'].get('service_level_actual', 0)),
                ('Stok Tükenme', np.mean(stockout_prob)),
                ('Tail Risk', result.get('tail_risk', 0)),
                ('CVaR', result['simulation_results'].get('cvar_95', 0))
            ]
            
            names = [m[0] for m in risk_metrics]
            values = [m[1] for m in risk_metrics]
            colors = ['green', 'red', 'orange', 'purple']
            
            bars = ax8.bar(names, values, color=colors, alpha=0.7)
            ax8.set_title('Risk Göstergeleri')
            ax8.set_ylabel('Değer')
            
            for bar in bars:
                height = bar.get_height()
                ax8.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{height:.3f}', ha='center', va='bottom', fontsize=9)
            
            # 9. Optimizasyon Önerileri
            ax9 = plt.subplot(3, 3, 9)
            ai_update = result.get('ai_learning_update', {})
            
            if ai_update:
                current_ss = ai_update.get('current_ss', 0)
                recommended_ss = ai_update.get('recommended_ss', 0)
                
                ss_values = [current_ss, recommended_ss]
                ss_labels = ['Mevcut SS', 'Önerilen SS']
                ss_colors = ['blue', 'green']
                
                bars = ax9.bar(ss_labels, ss_values, color=ss_colors, alpha=0.7)
                ax9.set_title(f'Safety Stock Optimizasyonu')
                ax9.set_ylabel('SS Miktarı')
                
                for bar in bars:
                    height = bar.get_height()
                    ax9.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                            f'{height:.1f}', ha='center', va='bottom')
            else:
                ax9.text(0.5, 0.5, 'Optimizasyon verisi yok', 
                        ha='center', va='center', transform=ax9.transAxes)
                ax9.set_title('Safety Stock Optimizasyonu')
            
            plt.suptitle(f'Malzeme: {material_code} - {result["material_info"]["description"]}', 
                        fontsize=16, fontweight='bold')
            plt.tight_layout()
            
            # Kaydet
            output_path = os.path.join(output_dir, f'{material_code}_viz.png')
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"✅ Görselleştirme kaydedildi: {output_path}")
            return True
            
        except Exception as e:
            print(f"❌ Görselleştirme hatası: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def create_analytical_dashboard(self, output_dir):
        """Tüm malzemeler için analitik dashboard oluştur"""
        if not self.simulation_results:
            print("⚠️ Simülasyon sonuçları bulunamadı")
            return False
        
        try:
            import matplotlib.pyplot as plt
            import os
            
            # Verileri topla
            material_codes = []
            service_levels = []
            stockout_probs = []
            tail_risks = []
            cvar_values = []
            ss_values = []
            cv_values = []
            groups = []
            
            for material_code, result in self.simulation_results.items():
                if not result:
                    continue
                
                material_codes.append(material_code)
                service_levels.append(result['simulation_results'].get('service_level_actual', 0))
                stockout_probs.append(np.mean(result['simulation_results'].get('stockout_probability', [0])))
                tail_risks.append(result.get('tail_risk', 0))
                cvar_values.append(result['simulation_results'].get('cvar_95', 0))
                ss_values.append(result['ai_analysis'].get('ai_ss', 0))
                cv_values.append(result['ai_analysis'].get('cv', 0))
                groups.append(result['material_info'].get('group', 'GENEL'))
            
            if not material_codes:
                print("⚠️ Analiz edilecek veri bulunamadı")
                return False
            
            # 2x3 grafik grid'i
            fig = plt.figure(figsize=(18, 12))
            
            # 1. Servis Seviyesi Dağılımı
            ax1 = plt.subplot(2, 3, 1)
            ax1.hist(service_levels, bins=15, alpha=0.7, color='green', edgecolor='black')
            ax1.axvline(x=0.95, color='red', linestyle='--', label='Hedef (%95)')
            ax1.axvline(x=np.mean(service_levels), color='blue', linestyle=':', 
                    label=f'Ort: {np.mean(service_levels):.3f}')
            ax1.set_title('Servis Seviyesi Dağılımı (Tüm Malzemeler)')
            ax1.set_xlabel('Servis Seviyesi')
            ax1.set_ylabel('Malzeme Sayısı')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # 2. Stok Tükenme Olasılığı Dağılımı
            ax2 = plt.subplot(2, 3, 2)
            ax2.hist(stockout_probs, bins=15, alpha=0.7, color='red', edgecolor='black')
            ax2.axvline(x=0.05, color='green', linestyle='--', label='Hedef (%5)')
            ax2.axvline(x=np.mean(stockout_probs), color='blue', linestyle=':', 
                    label=f'Ort: {np.mean(stockout_probs):.3f}')
            ax2.set_title('Stok Tükenme Olasılığı Dağılımı')
            ax2.set_xlabel('Stok Tükenme Olasılığı')
            ax2.set_ylabel('Malzeme Sayısı')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # 3. Tail Risk Dağılımı
            ax3 = plt.subplot(2, 3, 3)
            ax3.hist(tail_risks, bins=15, alpha=0.7, color='orange', edgecolor='black')
            ax3.axvline(x=np.mean(tail_risks), color='blue', linestyle=':', 
                    label=f'Ort: {np.mean(tail_risks):.3f}')
            ax3.set_title('Tail Risk Dağılımı')
            ax3.set_xlabel('Tail Risk')
            ax3.set_ylabel('Malzeme Sayısı')
            ax3.legend()
            ax3.grid(True, alpha=0.3)
            
            # 4. Safety Stock Dağılımı
            ax4 = plt.subplot(2, 3, 4)
            ax4.hist(ss_values, bins=15, alpha=0.7, color='blue', edgecolor='black')
            ax4.axvline(x=np.mean(ss_values), color='red', linestyle=':', 
                    label=f'Ort: {np.mean(ss_values):.1f}')
            ax4.set_title('Safety Stock Dağılımı')
            ax4.set_xlabel('Safety Stock')
            ax4.set_ylabel('Malzeme Sayısı')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
            
            # 5. CV (Değişim Katsayısı) Dağılımı
            ax5 = plt.subplot(2, 3, 5)
            ax5.hist(cv_values, bins=15, alpha=0.7, color='purple', edgecolor='black')
            ax5.axvline(x=np.mean(cv_values), color='red', linestyle=':', 
                    label=f'Ort: {np.mean(cv_values):.3f}')
            ax5.set_title('Talep CV Dağılımı')
            ax5.set_xlabel('CV (Değişim Katsayısı)')
            ax5.set_ylabel('Malzeme Sayısı')
            ax5.legend()
            ax5.grid(True, alpha=0.3)
            
            # 6. Risk Matrisi (Servis vs Stok Tükenme)
            ax6 = plt.subplot(2, 3, 6)
            scatter = ax6.scatter(service_levels, stockout_probs, c=tail_risks, 
                                cmap='RdYlGn_r', alpha=0.6, s=50)
            ax6.set_title('Risk Matrisi: Servis vs Stok Tükenme')
            ax6.set_xlabel('Servis Seviyesi')
            ax6.set_ylabel('Stok Tükenme Olasılığı')
            ax6.axhline(y=0.05, color='green', linestyle=':', alpha=0.5, label='Hedef Stok Tükenme')
            ax6.axvline(x=0.95, color='blue', linestyle=':', alpha=0.5, label='Hedef Servis')
            ax6.grid(True, alpha=0.3)
            
            # Renk bar'ı ekle
            plt.colorbar(scatter, ax=ax6, label='Tail Risk')
            
            # Grup bazlı analiz
            fig2 = plt.figure(figsize=(16, 10))
            
            # Grup bazlı ortalama servis seviyesi
            unique_groups = list(set(groups))
            group_avg_service = []
            group_avg_stockout = []
            
            for group in unique_groups:
                group_indices = [i for i, g in enumerate(groups) if g == group]
                if group_indices:
                    group_services = [service_levels[i] for i in group_indices]
                    group_stockouts = [stockout_probs[i] for i in group_indices]
                    group_avg_service.append(np.mean(group_services))
                    group_avg_stockout.append(np.mean(group_stockouts))
            
            # 1. Grup bazlı servis seviyesi
            ax7 = plt.subplot(2, 2, 1)
            if group_avg_service:
                bars = ax7.bar(range(len(unique_groups)), group_avg_service, alpha=0.7)
                ax7.set_title('Malzeme Gruplarına Göre Servis Seviyesi')
                ax7.set_xlabel('Malzeme Grubu')
                ax7.set_ylabel('Ortalama Servis Seviyesi')
                ax7.set_xticks(range(len(unique_groups)))
                ax7.set_xticklabels(unique_groups, rotation=45, ha='right')
                
                for i, (bar, avg) in enumerate(zip(bars, group_avg_service)):
                    ax7.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                            f'{avg:.3f}', ha='center', va='bottom', fontsize=9)
            
            # 2. Top 10 en düşük servis
            ax8 = plt.subplot(2, 2, 2)
            # Servis seviyesine göre sırala
            service_with_codes = list(zip(material_codes, service_levels))
            service_with_codes.sort(key=lambda x: x[1])  # En düşük servis önce
            
            top10_lowest = service_with_codes[:10]
            codes = [code[:10] + '...' if len(code) > 10 else code for code, _ in top10_lowest]
            values = [value for _, value in top10_lowest]
            
            bars = ax8.barh(range(len(codes)), values, alpha=0.7, color='red')
            ax8.set_title('En Düşük Servis Seviyesine Sahip 10 Malzeme')
            ax8.set_xlabel('Servis Seviyesi')
            ax8.set_yticks(range(len(codes)))
            ax8.set_yticklabels(codes)
            
            for i, (bar, value) in enumerate(zip(bars, values)):
                ax8.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                        f'{value:.3f}', va='center', fontsize=9)
            
            # 3. Top 10 en yüksek stok tükenme
            ax9 = plt.subplot(2, 2, 3)
            stockout_with_codes = list(zip(material_codes, stockout_probs))
            stockout_with_codes.sort(key=lambda x: x[1], reverse=True)  # En yüksek önce
            
            top10_high_risk = stockout_with_codes[:10]
            codes = [code[:10] + '...' if len(code) > 10 else code for code, _ in top10_high_risk]
            values = [value for _, value in top10_high_risk]
            
            bars = ax9.barh(range(len(codes)), values, alpha=0.7, color='orange')
            ax9.set_title('En Yüksek Stok Tükenme Riskine Sahip 10 Malzeme')
            ax9.set_xlabel('Stok Tükenme Olasılığı')
            ax9.set_yticks(range(len(codes)))
            ax9.set_yticklabels(codes)
            
            for i, (bar, value) in enumerate(zip(bars, values)):
                ax9.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                        f'{value:.3f}', va='center', fontsize=9)
            
            # 4. CV vs Safety Stock korelasyonu
            ax10 = plt.subplot(2, 2, 4)
            scatter2 = ax10.scatter(cv_values, ss_values, c=service_levels, 
                                cmap='RdYlGn', alpha=0.6, s=50)
            ax10.set_title('CV vs Safety Stock (Renk: Servis Seviyesi)')
            ax10.set_xlabel('Talep CV')
            ax10.set_ylabel('Safety Stock')
            ax10.grid(True, alpha=0.3)
            
            plt.colorbar(scatter2, ax=ax10, label='Servis Seviyesi')
            
            plt.suptitle(f'ANALİTİK DASHBOARD - Toplam {len(material_codes)} Malzeme', 
                        fontsize=16, fontweight='bold')
            plt.tight_layout()
            
            # Kaydet
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            dashboard_path = os.path.join(output_dir, f'analytical_dashboard_{timestamp}.png')
            plt.savefig(dashboard_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"✅ Analitik dashboard kaydedildi: {dashboard_path}")
            return True
            
        except Exception as e:
            print(f"❌ Analitik dashboard hatası: {e}")
            import traceback
            traceback.print_exc()
            return False

    # -----------------------------
    # Faz 2.2: Scenario Optimizer
    # -----------------------------
    def _get_supplier_unit_cost(self, material: dict, supplier_id: str, default_cost: float = 0.0) -> float:
        """
        Unit cost için öncelik:
          1) material['suppliers'][].unit_cost
          2) supplier_analyzer.supplier_data[supplier_id].unit_cost (varsa)
          3) material['unit_cost'] / material['Birim_Maliyet'] vb (varsa)
        """
        try:
            for s in (material.get("suppliers") or []):
                if str(s.get("supplier_id")) == str(supplier_id):
                    uc = s.get("unit_cost", None)
                    if uc is not None and not (isinstance(uc, float) and np.isnan(uc)):
                        return float(uc)
        except:
            pass

        try:
            if hasattr(self, "supplier_analyzer") and supplier_id in getattr(self.supplier_analyzer, "supplier_data", {}):
                sd = self.supplier_analyzer.supplier_data[supplier_id]
                uc = sd.get("unit_cost", None)
                if uc is not None:
                    return float(uc)
        except:
            pass

        # fallback: material seviyesinde birim maliyet
        for k in ["Birim_Maliyet", "unit_cost", "Unit_Cost", "Maliyet"]:
            if k in material and material[k] is not None:
                try:
                    return float(material[k])
                except:
                    pass

        return float(default_cost or 0.0)

    def _snapshot_material_suppliers(self, material_code: str):
        mat = self.material_data.get(material_code, {})
        return copy.deepcopy(mat.get("suppliers", []))

    def _restore_material_suppliers(self, material_code: str, snapshot):
        if material_code in self.material_data:
            self.material_data[material_code]["suppliers"] = snapshot

    def _apply_share_map(self, material_code: str, share_map: dict):
        """material_data[code]['suppliers'] içindeki share alanlarını share_map'e göre günceller."""
        mat = self.material_data.get(material_code, {})
        sups = mat.get("suppliers") or []
        for s in sups:
            sid = s.get("supplier_id")
            if sid in share_map:
                s["share"] = float(share_map[sid])

    def _generate_candidates_delta_transfer(
        self,
        suppliers: list,
        current_share_map: dict,
        delta_min: float = 0.02,
        delta_max: float = 0.15,
        delta_step: float = 0.01,
        min_share: float = 0.10,
        max_share: float = 0.90
    ):
        """
        i -> j transfer: share_i -= d, share_j += d
        Clamp + feasibility kontrolü.
        """
        sids = [s.get("supplier_id") for s in suppliers if s.get("supplier_id")]
        sids = [str(x) for x in sids]
        cands = []

        deltas = np.arange(delta_min, delta_max + 1e-9, delta_step)
        for i in sids:
            for j in sids:
                if i == j:
                    continue
                si = float(current_share_map.get(i, 0.0))
                sj = float(current_share_map.get(j, 0.0))
                for d in deltas:
                    ni = si - d
                    nj = sj + d
                    if ni < min_share - 1e-9 or ni > max_share + 1e-9:
                        continue
                    if nj < min_share - 1e-9 or nj > max_share + 1e-9:
                        continue

                    sm = dict(current_share_map)
                    sm[i] = ni
                    sm[j] = nj

                    # sayısal stabilite: ufak sapma olursa normalize (opsiyonel)
                    total = sum(sm.values())
                    if total > 0:
                        for k in sm:
                            sm[k] = sm[k] / total

                    cands.append(sm)

        # baseline aday: mevcut
        cands.insert(0, dict(current_share_map))
        return cands

    def _score_candidate_objective(
        self,
        material_code: str,
        sim_result: dict,
        share_map: dict,
        weights: dict = None
    ):
        """
        Objective = wr*Risk + wc*Cost + wh*Holding + ws*ServicePenalty
        Risk: stockout + tail + service gap (proxy)
        Cost: Σ share*unit_cost
        Holding: holding_rate * unit_cost_weighted * AvgStock
        ServicePenalty: max(0, target_sl - actual_sl)^2
        """
        if weights is None:
            weights = {"wr": 0.45, "wc": 0.25, "wh": 0.15, "ws": 0.15}

        mat = self.material_data.get(material_code, {}) or {}
        tuning = getattr(self, "tuning", None)
        target_sl = float(getattr(tuning, "target_service_level", 0.95)) if tuning else 0.95

        sr = sim_result.get("simulation_results", {}) if isinstance(sim_result, dict) else {}
        stockout_arr = sr.get("stockout_probability", [])
        stockout = float(np.mean(stockout_arr)) if hasattr(stockout_arr, "__len__") else float(stockout_arr or 0.0)

        tail = float(sim_result.get("tail_risk", 0.0) or 0.0)
        service = float(sr.get("service_level_actual", 0.0) or 0.0)
        service_gap = max(0.0, target_sl - service)

        # Risk proxy (tuning’e bağlayabilirsin)
        risk = (0.70 * stockout) + (0.30 * min(1.0, tail)) + (0.50 * service_gap)

        # Cost
        unit_cost_weighted = 0.0
        purchase_cost = 0.0
        for sid, sh in share_map.items():
            uc = self._get_supplier_unit_cost(mat, sid, default_cost=float(mat.get("Birim_Maliyet", 0.0) or 0.0))
            purchase_cost += float(sh) * float(uc)
            unit_cost_weighted += float(sh) * float(uc)

        # Holding
        holding_rate = float(mat.get("Stok_Tutma_Oranı", mat.get("holding_rate", 0.0)) or 0.0)
        avg_stock_arr = sr.get("avg_stock", None)
        avg_stock = float(np.mean(avg_stock_arr)) if hasattr(avg_stock_arr, "__len__") else float(avg_stock_arr or 0.0)
        holding_cost = holding_rate * unit_cost_weighted * avg_stock

        # Service penalty
        service_pen = service_gap ** 2

        J = (weights["wr"] * risk) + (weights["wc"] * purchase_cost) + (weights["wh"] * holding_cost) + (weights["ws"] * service_pen)

        return {
            "J": float(J),
            "risk": float(risk),
            "purchase_cost": float(purchase_cost),
            "holding_cost": float(holding_cost),
            "service": float(service),
            "service_gap": float(service_gap),
            "stockout": float(stockout),
            "tail": float(tail),
            "avg_stock": float(avg_stock),
            "unit_cost_weighted": float(unit_cost_weighted),
        }

    def optimize_supplier_shares_for_material_scenario(
        self,
        material_code: str,
        min_share: float = 0.10,
        max_share: float = 0.90,
        delta_min: float = 0.02,
        delta_max: float = 0.15,
        delta_step: float = 0.01,
        weights: dict = None
    ):
        """
        Tek malzeme için scenario optimizer.
        Return: best_share_map, best_score, baseline_score
        """
        mat = self.material_data.get(material_code, {})
        sups = mat.get("suppliers") or []
        if not (isinstance(sups, list) and len(sups) >= 2):
            return None, None, None

        # current shares
        current = {}
        for s in sups:
            sid = str(s.get("supplier_id"))
            sh = float(s.get("share", 0.0) or 0.0)
            if sid and sh > 0:
                current[sid] = sh
        if len(current) < 2:
            return None, None, None

        # snapshot for restore
        snap = self._snapshot_material_suppliers(material_code)

        try:
            # baseline evaluation
            self._apply_share_map(material_code, current)
            base_res = self.run_simulation_for_material(material_code)
            base_score = self._score_candidate_objective(material_code, base_res, current, weights)

            # candidates
            cands = self._generate_candidates_delta_transfer(
                suppliers=sups,
                current_share_map=current,
                delta_min=delta_min, delta_max=delta_max, delta_step=delta_step,
                min_share=min_share, max_share=max_share
            )

            best = {"share_map": current, "score": base_score, "res": base_res}

            for sm in cands[1:]:
                self._apply_share_map(material_code, sm)
                res = self.run_simulation_for_material(material_code)
                sc = self._score_candidate_objective(material_code, res, sm, weights)
                if sc["J"] < best["score"]["J"]:
                    best = {"share_map": sm, "score": sc, "res": res}

            return best["share_map"], best["score"], base_score

        finally:
            # restore original suppliers list exactly
            self._restore_material_suppliers(material_code, snap)    
# Em_Stok_AI_v18_final.py
import pandas as pd
import numpy as np
from scipy import stats
import warnings
import traceback
warnings.filterwarnings('ignore')

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import threading
from datetime import datetime
import json
import os
from collections import defaultdict
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

verbose = False

# ========== 1. TEMEL PATTERN ANALİZ SINIFI ==========
class AdvancedDemandAnalyzer:
    """Gelişmiş Talep Paterni Analiz Sınıfı"""
    
    def __init__(self, days_per_week=6):
        self.days_per_week = days_per_week
        self.patterns = {}
        
    def analyze_demand_pattern(self, weekly_data):
        """Talep paternini detaylı analiz et"""
        if not weekly_data:
            return "STANDART", {'cv': 0, 'zero_ratio': 0, 'trend': 0, 'mean': 0, 'std': 0}
        
        # Zero_Ratio'yu her durumda hesapla
        zero_count = weekly_data.count(0)
        total_count = len(weekly_data)
        zero_ratio = zero_count / total_count if total_count > 0 else 0
        
        # TÜM DEĞERLERİ (0'lar dahil) kullanarak CV hesapla
        mean_val = np.mean(weekly_data)
        std_val = np.std(weekly_data)
        
        # CV hesaplama (mean 0 ise 0)
        if mean_val > 0:
            cv = std_val / mean_val
        else:
            cv = 0
        
        # Eğer tüm değerler sıfırsa
        if mean_val == 0:
            pattern = "SIFIR_TALEP"
            pattern_stats = {
                'cv': 0,
                'zero_ratio': zero_ratio,
                'trend': 0,
                'mean': 0,
                'std': 0,
                'median': 0
            }
            return pattern, pattern_stats
        
        # Trend analizi
        if len(weekly_data) >= 4:
            trend = self._calculate_trend(weekly_data)
        else:
            trend = 0
        
        # Pattern belirleme - TÜRKÇE
        pattern = self._determine_pattern(cv, zero_ratio, trend)
        
        pattern_stats = {
            'cv': cv,
            'zero_ratio': zero_ratio,
            'trend': trend,
            'mean': mean_val,
            'std': std_val,
            'median': np.median(weekly_data)
        }
        
        return pattern, pattern_stats
    
    def _calculate_trend(self, data):
        """Trend analizi"""
        if len(data) < 2:
            return 0
        
        x = np.arange(len(data))
        y = np.array(data)
        
        try:
            slope, intercept = np.polyfit(x, y, 1)
        except:
            return 0
        
        if np.mean(y) > 0:
            trend_percentage = (slope * len(data)) / np.mean(y) * 100
        else:
            trend_percentage = 0
        
        return trend_percentage
    
    def _determine_pattern(self, cv, zero_ratio, trend):
        """Pattern belirleme - TÜRKÇE"""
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
            if abs(trend) > 20:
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

# ========== 2. EMMİYET STOKU OPTİMİZASYON ==========

class ComprehensiveSafetyStockOptimizer:
    """Kapsamlı Emniyet Stoku Optimizasyon Sınıfı"""
    
    def __init__(self, days_per_week=6):
        self.days_per_week = days_per_week
        
    def calculate_daily_stats(self, weekly_data):
            """Günlük istatistikleri hesapla"""
            daily_demands = []
            for week_demand in weekly_data:
                daily_demand = week_demand / self.days_per_week
                daily_demands.extend([daily_demand] * self.days_per_week)
            
            if len(daily_demands) < 2:
                return 0, 0
            
            daily_mean = np.mean(daily_demands)
            daily_std = np.std(daily_demands)
            
            return daily_mean, daily_std
    
    def classic_safety_stock(self, weekly_data, lead_time_days, service_level=0.95):
        """Klasik emniyet stoku formülü"""
        daily_mean, daily_std = self.calculate_daily_stats(weekly_data)
        
        if daily_mean <= 0:
            return 0
        
        z_score = stats.norm.ppf(service_level)
        ss = z_score * daily_std * np.sqrt(lead_time_days)
        
        min_ss = daily_mean * 1
        max_ss = daily_mean * lead_time_days
        
        return max(min_ss, min(ss, max_ss))
    
    def croston_method(self, weekly_data, lead_time_days, service_level=0.95):
        """Croston metodu (intermittent demand)"""
        # SIFIR_TALEP için özel işlem
        zero_count = weekly_data.count(0)
        if zero_count / len(weekly_data) > 0.875:
            # SIFIR_TALEP ise minimum SS döndür
            daily_mean, _ = self.calculate_daily_stats(weekly_data)
            return daily_mean * 2
        
        positive_count = len([x for x in weekly_data if x > 0])
        total_count = len(weekly_data)
        
        if positive_count / total_count > 0.7:
            return self.classic_safety_stock(weekly_data, lead_time_days, service_level)
        
        positive_weeks = [x for x in weekly_data if x > 0]
        
        if len(positive_weeks) == 0:
            return 0
        
        avg_demand_size = np.mean(positive_weeks)
        
        intervals = []
        last_positive = -1
        
        for i, demand in enumerate(weekly_data):
            if demand > 0:
                if last_positive != -1:
                    intervals.append(i - last_positive)
                last_positive = i
        
        if intervals:
            avg_interval_weeks = np.mean(intervals)
        else:
            avg_interval_weeks = len(weekly_data) / len(positive_weeks)
        
        weekly_demand_avg = avg_demand_size / avg_interval_weeks if avg_interval_weeks > 0 else 0
        daily_demand_avg = weekly_demand_avg / self.days_per_week
        daily_std = np.std([x/self.days_per_week for x in weekly_data])
        
        z_score = stats.norm.ppf(service_level)
        ss = z_score * daily_std * np.sqrt(lead_time_days)
        
        min_ss = daily_demand_avg * 1
        max_ss = daily_demand_avg * lead_time_days
        
        return max(min_ss, min(ss, max_ss))
    
    def syntetos_boylan_method(self, weekly_data, lead_time_days, service_level=0.95):
        """Syntetos-Boylan metodu"""
        # SIFIR_TALEP için özel işlem
        zero_count = weekly_data.count(0)
        if zero_count / len(weekly_data) > 0.875:
            daily_mean, _ = self.calculate_daily_stats(weekly_data)
            return daily_mean * 2
        
        positive_count = len([x for x in weekly_data if x > 0])
        total_count = len(weekly_data)
        
        if positive_count / total_count > 0.7:
            return self.classic_safety_stock(weekly_data, lead_time_days, service_level)
        
        croston_ss = self.croston_method(weekly_data, lead_time_days, service_level)
        
        positive_weeks = [x for x in weekly_data if x > 0]
        n = len(positive_weeks)
        
        if n == 0:
            return 0
        
        correction_factor = 1 - (0.18 * (1 / n))
        sb_ss = croston_ss * correction_factor
        
        daily_mean, _ = self.calculate_daily_stats(weekly_data)
        min_ss = daily_mean * 1 if daily_mean > 0 else 0
        max_ss = daily_mean * lead_time_days if daily_mean > 0 else 0
        
        return max(min_ss, min(sb_ss, max_ss))
    
    def bootstrapping_method(self, weekly_data, lead_time_days, service_level=0.95, n_iterations=5000):
        """Bootstrap simülasyonu"""
        # lead_time_days'ı integer'a çevir
        try:
            lead_time_days_int = int(lead_time_days)
        except:
            lead_time_days_int = 14
        
        daily_demands = []
        for week_demand in weekly_data:
            daily_demand = week_demand / self.days_per_week
            daily_demands.extend([daily_demand] * self.days_per_week)
        
        # SIFIR_TALEP için özel işlem
        if daily_demands.count(0) / len(daily_demands) > 0.875:
            daily_mean = np.mean(daily_demands)
            return daily_mean * 2
        
        if len(daily_demands) < lead_time_days_int * 2:
            return self.classic_safety_stock(weekly_data, lead_time_days, service_level)
        
        if len(daily_demands) < 4:
            return self.classic_safety_stock(weekly_data, lead_time_days, service_level)
        
        simulations = []
        
        for _ in range(n_iterations):
            sample = np.random.choice(daily_demands, size=lead_time_days_int, replace=True)
            total_demand = np.sum(sample)
            simulations.append(total_demand)
        
        simulations.sort()
        index = int((1 - service_level) * n_iterations)
        safety_stock = max(0, simulations[index] - np.mean(simulations))
        
        daily_mean, _ = self.calculate_daily_stats(weekly_data)
        min_ss = daily_mean * 1 if daily_mean > 0 else 0
        max_ss = daily_mean * lead_time_days if daily_mean > 0 else 0
        
        return max(min_ss, min(safety_stock, max_ss))

    def ml_based_safety_stock(self, weekly_data, lead_time_days, service_level=0.95):
        """Makine öğrenmesi tabanlı emniyet stoku"""
        if len(weekly_data) < 8:
            return self.classic_safety_stock(weekly_data, lead_time_days, service_level)
        
        features = self.extract_features(weekly_data)
        
        if not features:
            return self.classic_safety_stock(weekly_data, lead_time_days, service_level)
        
        daily_mean, daily_std = self.calculate_daily_stats(weekly_data)
        
        if daily_mean <= 0:
            return 0
        
        cv = features.get('cv', 0)
        zero_ratio = features.get('zero_ratio', 0)
        trend = features.get('trend', 0)
        
        base_ss = daily_mean * lead_time_days * 0.3
        cv_factor = 1 + cv * 1.5
        zero_factor = 1 + zero_ratio * 2
        trend_factor = 1 + abs(trend) / 200
        service_factor = stats.norm.ppf(service_level) / 1.645
        
        ml_ss = base_ss * cv_factor * zero_factor * trend_factor * service_factor
        
        min_ss = daily_mean * 1
        max_ss = daily_mean * lead_time_days
        
        return max(min_ss, min(ml_ss, max_ss))
    
    def extract_features(self, weekly_data):
        """Talep özellikleri çıkarımı"""
        if len(weekly_data) < 4:
            zero_ratio = weekly_data.count(0) / len(weekly_data) if weekly_data else 0
            return {
                'cv': 0,
                'zero_ratio': zero_ratio,
                'trend': 0,
                'mean': 0,
                'std': 0
            }
        
        non_zero = [x for x in weekly_data if x > 0]
        
        if len(non_zero) == 0:
            zero_ratio = 1.0
            return {
                'cv': 0,
                'zero_ratio': zero_ratio,
                'trend': 0,
                'mean': 0,
                'std': 0
            }
        
        if len(non_zero) == 1:
            zero_ratio = weekly_data.count(0) / len(weekly_data)
            mean_val = non_zero[0]
            return {
                'cv': 0,
                'zero_ratio': zero_ratio,
                'trend': 0,
                'mean': mean_val,
                'std': 0
            }
        
        mean_val = np.mean(non_zero)
        std_val = np.std(non_zero)
        cv = std_val / mean_val if mean_val > 0 else 0
        zero_ratio = weekly_data.count(0) / len(weekly_data)
        
        if len(weekly_data) >= 4:
            x = np.arange(len(weekly_data))
            y = np.array(weekly_data)
            try:
                slope, _ = np.polyfit(x, y, 1)
                trend = (slope * len(weekly_data)) / mean_val * 100 if mean_val > 0 else 0
            except:
                trend = 0
        else:
            trend = 0
        
        return {
            'cv': cv,
            'zero_ratio': zero_ratio,
            'trend': trend,
            'mean': mean_val,
            'std': std_val
        }
    
    def hybrid_safety_stock(self, weekly_data, lead_time_days, service_level=0.95):
        """Hibrit emniyet stoku hesaplama - DEBUG EKLENDİ"""
                
        zero_ratio = weekly_data.count(0) / len(weekly_data) if weekly_data else 0
              
        # SIFIR_TALEP için özel işlem
        if zero_ratio > 0.875:
            daily_mean, _ = self.calculate_daily_stats(weekly_data)
            result = daily_mean * 1
                   
        positive_count = len([x for x in weekly_data if x > 0])
        positive_ratio = positive_count / len(weekly_data) if weekly_data else 0
        
        daily_mean, _ = self.calculate_daily_stats(weekly_data)
        
       
        if positive_ratio < 0.3:
                           
            results = {
                'classic': self.classic_safety_stock(weekly_data, lead_time_days, service_level),
                'croston': self.croston_method(weekly_data, lead_time_days, service_level),
                'syntetos_boylan': self.syntetos_boylan_method(weekly_data, lead_time_days, service_level)
            }
            weights = {'classic': 0.3, 'croston': 0.4, 'syntetos_boylan': 0.3}
        elif positive_ratio < 0.7:
            
            results = {
                'classic': self.classic_safety_stock(weekly_data, lead_time_days, service_level),
                'ml': self.ml_based_safety_stock(weekly_data, lead_time_days, service_level),
                'bootstrapping': self.bootstrapping_method(weekly_data, lead_time_days, service_level)
            }
            weights = {'classic': 0.4, 'ml': 0.3, 'bootstrapping': 0.3}
        else:
           
            results = {
                'classic': self.classic_safety_stock(weekly_data, lead_time_days, service_level),
                'ml': self.ml_based_safety_stock(weekly_data, lead_time_days, service_level),
                'bootstrapping': self.bootstrapping_method(weekly_data, lead_time_days, service_level)
            }
            weights = {'classic': 0.5, 'ml': 0.3, 'bootstrapping': 0.2}
        
        total_ss = 0
        total_weight = 0
        
        for method, ss in results.items():
            if method in weights:
                total_ss += ss * weights[method]
                total_weight += weights[method]
        
        if total_weight > 0:
            hybrid_ss = total_ss / total_weight
        else:
            hybrid_ss = results.get('classic', 0)
        
        min_ss = daily_mean * 1 if daily_mean > 0 else 0
        max_ss = daily_mean * lead_time_days * 0.7 if daily_mean > 0 else 0
        
        result = max(min_ss, min(max_ss, hybrid_ss))
        return result

    def calculate_all_methods(self, weekly_data, lead_time_days, service_level=0.95):
        """Tüm metodları hesapla - DEBUG EKLENDİ"""
        try:
            # DEBUG: Giriş verilerini kontrol et
            #print(f"[DEBUG_SS] Weekly data: {weekly_data}")
            #print(f"[DEBUG_SS] Lead time: {lead_time_days}")
            
            classic_ss = self.classic_safety_stock(weekly_data, lead_time_days, service_level)
            croston_ss = self.croston_method(weekly_data, lead_time_days, service_level)
            syntetos_boylan_ss = self.syntetos_boylan_method(weekly_data, lead_time_days, service_level)
            bootstrapping_ss = self.bootstrapping_method(weekly_data, lead_time_days, service_level)
            ml_ss = self.ml_based_safety_stock(weekly_data, lead_time_days, service_level)
            hybrid_ss = self.hybrid_safety_stock(weekly_data, lead_time_days, service_level)
            
                        
            return {
                'classic_ss': classic_ss,
                'croston_ss': croston_ss,
                'syntetos_boylan_ss': syntetos_boylan_ss,
                'bootstrapping_ss': bootstrapping_ss,
                'ml_ss': ml_ss,
                'hybrid_ss': hybrid_ss
            }
        except Exception as e:
            print(f"[ERROR] calculate_all_methods hatası: {e}")
            # Hata durumunda sıfır değerler döndür
            return {
                'classic_ss': 0,
                'croston_ss': 0,
                'syntetos_boylan_ss': 0,
                'bootstrapping_ss': 0,
                'ml_ss': 0,
                'hybrid_ss': 0
            }
    
# ========== 3. TARİHSEL VERİ ÖĞRENME SİSTEMİ ==========

class HistoricalLearningSystem:
    """Tarihsel verilerden otomatik öğrenme sistemi - SADECE W FORMATI"""
    
    def __init__(self, ai_system):
        self.ai_system = ai_system
        self.historical_knowledge = defaultdict(dict)
        self.seasonal_multipliers = defaultdict(list)  # Anahtar: f"{material_group}_AY{month:02d}_{pattern}"
        
        # Uygulama açılışında verileri yükle
        self.load_historical_knowledge()
    
    def learn_from_historical_data(self, historical_df, progress_callback=None):
        """Tarihsel veri dosyasından öğren - SADECE W FORMATI (W1, W2, ...)"""
        try:
            feedback_count = 0
            error_count = 0
            error_details = []
            
            total_rows = len(historical_df)
            
            if progress_callback:
                progress_callback(30, "W sütunları analiz ediliyor...")
            
            print(f"[DEBUG_LEARN] Toplam satır: {total_rows}")
            print(f"[DEBUG_LEARN] Sütunlar: {list(historical_df.columns)}")
            
            # 1. W FORMATINDAKİ SÜTUNLARI BUL
            week_columns = []
            for col in historical_df.columns:
                col_str = str(col).strip()
                
                # W ile başlayan sütunlar (W1, W2, ...)
                if col_str.startswith('W') and len(col_str) > 1 and col_str[1:].isdigit():
                    week_columns.append(col_str)
            
            # Hafta sütunlarını sayısal sıraya göre sırala
            week_columns.sort(key=lambda x: int(x[1:]) if x[1:].isdigit() else 0)
            
            print(f"[DEBUG_LEARN] Bulunan W sütunları: {week_columns} (toplam {len(week_columns)})")
            
            if progress_callback:
                progress_callback(35, f"{len(week_columns)} W sütun bulundu")
            
            if len(week_columns) < 12:
                return False, f"Yetersiz W sütunu: {len(week_columns)} (en az 12 gerekli)"
            
            # 2. HER SATIR İÇİN ÖĞRENME DÖNGÜSÜ
            for idx, row in historical_df.iterrows():
                try:
                    # Her 10 satırda bir ilerlemeyi güncelle
                    if progress_callback and idx % 10 == 0:
                        progress = 35 + (idx / total_rows * 55)
                        progress_callback(progress, f"Satır {idx+1}/{total_rows} işleniyor...")
                    
                    # DEBUG: İlk 2 satır için detaylı bilgi
                    if idx < 2:
                        print(f"[DEBUG_LEARN] --- Satır {idx} işleniyor ---")
                    
                    # Haftalık verileri al
                    all_weekly_data = []
                    for col in week_columns:
                        val = row[col]
                        if pd.isna(val):
                            all_weekly_data.append(0.0)
                        else:
                            try:
                                if isinstance(val, str):
                                    val = val.replace(',', '.')
                                all_weekly_data.append(float(val))
                            except:
                                all_weekly_data.append(0.0)
                    
                    if idx < 2:
                        print(f"[DEBUG_LEARN] İlk 8 W verisi: {all_weekly_data[:8]}")
                    
                    # Veri kontrolü
                    if len(all_weekly_data) < 12:
                        error_details.append(f"Satır {idx}: Yetersiz veri ({len(all_weekly_data)} hafta)")
                        error_count += 1
                        continue
                    
                    # Malzeme bilgilerini al
                    material_group = str(row.get('Mal_Grubu', 'GENEL')).strip()
                    material_code = str(row.get('Malzeme_Kodu', f'ROW_{idx}')).strip()
                    
                    # Lead Time değerini al ve float'a çevir
                    lead_time = row.get('Tedarik_Suresi', 14)
                    try:
                        if isinstance(lead_time, str):
                            lead_time = lead_time.replace(',', '.')
                        lead_time = float(lead_time)
                    except:
                        lead_time = 14.0
                    
                    if idx < 2:
                        print(f"[DEBUG_LEARN] Malzeme: {material_code}, Grup: {material_group}, Lead Time: {lead_time}")
                    
                    # 3. KAYAN PENCERE İLE ÖĞREN
                    # Tüm pencereleri işle
                    for start_idx in range(0, len(all_weekly_data) - 11):
                        # 8 hafta eğitim, 4 hafta test
                        train_data = all_weekly_data[start_idx:start_idx+8]
                        test_data = all_weekly_data[start_idx+8:start_idx+12]
                        
                        # DEBUG: İlk satırın ilk penceresi için
                        if idx == 0 and start_idx == 0:
                            print(f"[DEBUG_LEARN] İlk pencere:")
                            print(f"  Train data (W{start_idx+1}-W{start_idx+8}): {train_data}")
                            print(f"  Test data (W{start_idx+9}-W{start_idx+12}): {test_data}")
                        
                        # Pencerenin başlangıç haftasından ayı hesapla
                        start_week_num = int(week_columns[start_idx][1:]) if start_idx < len(week_columns) else start_idx + 1
                        window_month = self._get_month_from_week_number(start_week_num)
                        
                        # Pattern belirle
                        try:
                            pattern, pattern_stats = self.ai_system.demand_analyzer.analyze_demand_pattern(train_data)
                        except Exception as e:
                            error_details.append(f"Satır {idx}, Pencere {start_idx}: Pattern analiz hatası - {str(e)[:50]}")
                            continue
                        
                        # AI SS hesapla
                        try:
                            all_methods = self.ai_system.ss_optimizer.calculate_all_methods(
                                train_data, lead_time, 0.95
                            )
                            ai_ss = all_methods['hybrid_ss']
                        except Exception as e:
                            error_details.append(f"Satır {idx}, Pencere {start_idx}: AI SS hesaplama hatası - {str(e)[:50]}")
                            continue
                        
                        # Gerçek ihtiyaç
                        try:
                            actual_need = self._calculate_actual_need(test_data, lead_time, idx, start_idx)
                        except Exception as e:
                            error_details.append(f"Satır {idx}, Pencere {start_idx}: Actual need hesaplama hatası - {str(e)[:50]}")
                            continue
                        
                        # Çarpan hesapla ve öğren
                        if ai_ss > 0 and actual_need > 0:
                            multiplier = actual_need / ai_ss
                            multiplier = max(0.2, min(3.0, multiplier))
                            
                            # DEBUG: İlk pencere için
                            if idx == 0 and start_idx == 0:
                                print(f"[DEBUG_LEARN]   AI SS: {ai_ss:.2f}")
                                print(f"[DEBUG_LEARN]   Actual Need: {actual_need:.2f}")
                                print(f"[DEBUG_LEARN]   Çarpan: {multiplier:.3f}")
                                print(f"[DEBUG_LEARN]   Pattern: {pattern}")
                                print(f"[DEBUG_LEARN]   Başlangıç W: W{start_week_num} -> Ay: {window_month}")
                            
                            # AI sistemine feedback ekle
                            success = self.ai_system.learning_system.add_feedback(
                                material_group=material_group,
                                pattern=pattern,
                                ai_ss=ai_ss,
                                user_ss=actual_need,
                                material_code=f"{material_code}_W{start_idx}"
                            )
                            
                            # MEVSİMSEL ÇARPANI GÜNCELLE
                            seasonal_key = f"{material_group}_AY{window_month:02d}_{pattern}"
                            
                            # Çarpanı listeye ekle
                            self.seasonal_multipliers[seasonal_key].append(multiplier)
                            
                            # DEBUG
                            if idx == 0 and start_idx == 0:
                                print(f"[DEBUG_LEARN]   Seasonal key: {seasonal_key}")
                            
                            # Liste çok uzunsa kırp (son 10 değeri tut)
                            if len(self.seasonal_multipliers[seasonal_key]) > 10:
                                self.seasonal_multipliers[seasonal_key] = self.seasonal_multipliers[seasonal_key][-10:]
                            
                            if success:
                                feedback_count += 1
                        else:
                            if idx == 0 and start_idx == 0:
                                print(f"[DEBUG_LEARN]   Çarpan hesaplanamadı: ai_ss={ai_ss}, actual_need={actual_need}")
                
                except Exception as e:
                    error_count += 1
                    error_details.append(f"Satır {idx}: {str(e)[:50]}")
                    continue
            
            # 4. BİLGİLERİ KAYDET
            if progress_callback:
                progress_callback(95, "Veriler kaydediliyor...")
            
            print(f"[DEBUG_LEARN] Kaydedilen seasonal çarpan sayısı: {len(self.seasonal_multipliers)}")
            
            # Ay dağılımını analiz et
            month_dist = {}
            for key in self.seasonal_multipliers.keys():
                if "_AY" in key:
                    # "AY07" formatını bul
                    import re
                    match = re.search(r'_AY(\d{2})_', key)
                    if match:
                        month_num = int(match.group(1))
                        month_dist[month_num] = month_dist.get(month_num, 0) + 1
            
            print(f"[DEBUG_LEARN] Ay dağılımı: {month_dist}")
            
            self._save_historical_knowledge()
            
            # 5. MESAJ OLUŞTUR
            message = f"Tarihsel öğrenme tamamlandı: {feedback_count} feedback, {error_count} hata\n"
            message += f"Mevsimsel çarpanlar: {len(self.seasonal_multipliers)} anahtar\n"
            message += f"Ay dağılımı: {month_dist}\n"
            
            if feedback_count == 0:
                message += "\n⚠️ Hiç feedback eklenemedi!\n"
            
            if progress_callback:
                progress_callback(100, f"✅ Öğrenme tamamlandı: {feedback_count} feedback")
            
            return True, message
            
        except Exception as e:
            print(f"[DEBUG_LEARN] Öğrenme hatası: {e}")
            import traceback
            traceback.print_exc()
            if progress_callback:
                progress_callback(0, f"❌ Hata: {str(e)[:50]}")
            return False, f"Tarihsel öğrenme hatası: {str(e)}"
    
    def _get_month_name(self, month_num):
        """Ay numarasından ay ismi getir"""
        months = {
            1: 'Ocak', 2: 'Şubat', 3: 'Mart', 4: 'Nisan',
            5: 'Mayıs', 6: 'Haziran', 7: 'Temmuz', 8: 'Ağustos',
            9: 'Eylül', 10: 'Ekim', 11: 'Kasım', 12: 'Aralık'
        }
        return months.get(month_num, f"Ay {month_num}")
    
    def _get_month_from_week_number(self, week_number):
        """Hafta numarasından ay numarasını hesapla (1-52 hafta)"""
        # Hafta numarasını mod 52 al (yıllık döngü)
        week_number = week_number % 52
        if week_number == 0:
            week_number = 52
        
        # 52 haftayı 12 aya böl
        if week_number <= 4:
            return 1  # Ocak
        elif week_number <= 8:
            return 2  # Şubat
        elif week_number <= 13:
            return 3  # Mart
        elif week_number <= 17:
            return 4  # Nisan
        elif week_number <= 21:
            return 5  # Mayıs
        elif week_number <= 26:
            return 6  # Haziran
        elif week_number <= 30:
            return 7  # Temmuz
        elif week_number <= 35:
            return 8  # Ağustos
        elif week_number <= 39:
            return 9  # Eylül
        elif week_number <= 43:
            return 10  # Ekim
        elif week_number <= 47:
            return 11  # Kasım
        else:
            return 12  # Aralık
    
    def _calculate_actual_need(self, test_data, lead_time_days, idx=None, window_idx=None):
        """Test dönemindeki gerçek ihtiyacı hesapla"""
        if not test_data:
            return 0
        
        # lead_time_days'ı integer'a çevir
        try:
            lead_time_days_int = int(float(lead_time_days))
        except:
            lead_time_days_int = 14
        
        if lead_time_days_int <= 0:
            return 0
        
        daily_demands = []
        for week_demand in test_data:
            try:
                daily_demand = float(week_demand) / 6  # 6 iş günü
                daily_demands.extend([daily_demand] * 6)
            except:
                daily_demands.extend([0] * 6)
        
        # Eğer yeterli gün yoksa, mevcut günlerin toplamını döndür
        if len(daily_demands) < lead_time_days_int:
            result = sum(daily_demands)
            return result
        
        max_lead_time_demand = 0
        max_window_start = 0
        
        # range için integer kullan
        for i in range(0, len(daily_demands) - lead_time_days_int + 1):
            window_sum = sum(daily_demands[i:i+lead_time_days_int])
            if window_sum > max_lead_time_demand:
                max_lead_time_demand = window_sum
                max_window_start = i
        
        return max_lead_time_demand
    
    def get_seasonal_multiplier(self, material_group, pattern, month=None):
        """Mevsimsel çarpanı getir"""
        if month is None:
            month = datetime.now().month
        
        # Anahtarı oluştur
        key = f"{material_group}_AY{month:02d}_{pattern}"
        
        # Önce mal grubu ve pattern için ara
        if key in self.seasonal_multipliers and self.seasonal_multipliers[key]:
            return np.mean(self.seasonal_multipliers[key])
        
        # Bulunamazsa, pattern için genel ara
        pattern_key = f"GENEL_AY{month:02d}_{pattern}"
        if pattern_key in self.seasonal_multipliers and self.seasonal_multipliers[pattern_key]:
            return np.mean(self.seasonal_multipliers[pattern_key])
        
        # Hala bulunamazsa, ay için genel ara
        month_key = f"GENEL_AY{month:02d}_GENEL"
        if month_key in self.seasonal_multipliers and self.seasonal_multipliers[month_key]:
            return np.mean(self.seasonal_multipliers[month_key])
        
        # Hiçbiri yoksa 1.0 döndür
        return 1.0
    
    def load_historical_knowledge(self):
        """Tarihsel bilgiyi yükle"""
        try:
            if os.path.exists('historical_knowledge.json'):
                with open('historical_knowledge.json', 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    
                    loaded_multipliers = data.get('seasonal_multipliers', {})
                    if loaded_multipliers:
                        self.seasonal_multipliers = defaultdict(list, loaded_multipliers)
                        if verbose:
                            print(f"[LOAD] Seasonal multipliers yüklendi: {len(self.seasonal_multipliers)} anahtar")
                    else:
                        if verbose:
                            print(f"[LOAD] Seasonal multipliers boş")
                    
        except json.JSONDecodeError as e:
            print(f"⚠️ JSON dosyası bozuk: {e}")
            self.seasonal_multipliers = defaultdict(list)
        except Exception as e:
            print(f"Tarihsel bilgi yükleme hatası: {e}")
            self.seasonal_multipliers = defaultdict(list)
    
    def _save_historical_knowledge(self):
        """Tarihsel bilgiyi kaydet"""
        try:
            # seasonal_multipliers'ı dict'e çevir
            seasonal_dict = dict(self.seasonal_multipliers)
            
            data = {
                'seasonal_multipliers': seasonal_dict,
                'last_updated': datetime.now().isoformat()
            }
            
            with open('historical_knowledge.json', 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=4, ensure_ascii=False)
            
            print(f"[SAVE] Seasonal multipliers kaydedildi: {len(seasonal_dict)} anahtar")
            
            # Ay dağılımını kontrol et
            month_counts = {}
            for key in seasonal_dict.keys():
                if "_AY" in key:
                    import re
                    match = re.search(r'_AY(\d{2})_', key)
                    if match:
                        month_num = int(match.group(1))
                        month_counts[month_num] = month_counts.get(month_num, 0) + 1
            
            print(f"[SAVE] Kaydedilen ay dağılımı: {month_counts}")
                
        except Exception as e:
            print(f"Tarihsel bilgi kaydetme hatası: {e}")

#Sim_Stok Entegre

    # LearningSystem sınıfına bu fonksiyonları ekleyin

    def update_pattern_multiplier_from_feedback(self, material_group, pattern, multiplier):
        """Feedback'ten gelen çarpanı güncelle (mal grubu bazlı)"""
        self.update_pattern_multiplier_aggressive(material_group, pattern, multiplier)

    def update_pattern_multiplier(self, material_group, pattern, new_multiplier):
        """Pattern çarpanını güncelle (mal grubu bazlı)"""
        self.update_pattern_multiplier_aggressive(material_group, pattern, new_multiplier)

    def get_confidence(self, material_group, pattern):
        """Pattern için güven skoru getir"""
        key = f"{material_group}_{pattern}"
        if key in self.pattern_multipliers:
            data = self.pattern_multipliers[key]
            feedback_count = len(self.feedback_history.get(material_group, {}).get(pattern, []))
            return min(1.0, feedback_count / 20.0)  # 20 feedback'ten sonra maksimum güven
        return 0.1

# ========== 4. GÜNCELLENMİŞ AI ÖĞRENME SİSTEMİ ==========
class AILearningSystem:
    """AI Öğrenme Sistemi - MAL GRUBU ve TARİHSEL DESTEKLİ"""
    
    def __init__(self):
        self.feedback_history = defaultdict(lambda: defaultdict(list))
        self.pattern_multipliers = defaultdict(self.initialize_multipliers)
        self.pattern_confidence = defaultdict(lambda: defaultdict(float))
        self.learning_rate = 0.3
        
        # TÜRKÇE Pattern listesi
        self.patterns = [
            "DUZENLI_SABIT", "DUZENLI_YUKSEK", "DUZENLI_ARTS", "DUZENLI_AZALIS",
            "DEGISKEN", "YUKSEK_DEGISKEN", "ASIRI_DEGISKEN",
            "ARALIKLI_DUSUK", "ARALIKLI_YUKSEK",
            "SIFIR_TALEP", "STANDART"
        ]
        
        self.model_files = {
            'feedback_data': 'ai_learning_data.json',
            'multipliers': 'pattern_multipliers.json',
            'material_groups': 'material_groups.json'
        }
        
        self.material_groups = set()
        self.load_saved_data()
    
    def initialize_multipliers(self):
        """Pattern çarpanlarını başlat - TÜRKÇE"""
        return {
            "SIFIR_TALEP": 0.3,
            "ARALIKLI_DUSUK": 0.5,
            "ARALIKLI_YUKSEK": 0.7,
            "DUZENLI_SABIT": 0.8,
            "DUZENLI_ARTS": 0.9,
            "DUZENLI_AZALIS": 0.9,
            "DUZENLI_YUKSEK": 1.0,
            "DEGISKEN": 1.2,
            "YUKSEK_DEGISKEN": 1.5,  # Bu bizim patternimiz
            "ASIRI_DEGISKEN": 1.8,
            "STANDART": 1.0
        }
    
    def load_saved_data(self):
        """Kaydedilmiş verileri yükle"""
        try:
            # Pattern çarpanları (mal grubu bazlı)
            if os.path.exists(self.model_files['multipliers']):
                try:
                    with open(self.model_files['multipliers'], 'r', encoding='utf-8') as f:
                        multipliers = json.load(f)
                        for group, patterns in multipliers.items():
                            self.pattern_multipliers[group] = patterns
                            self.material_groups.add(group)
                except json.JSONDecodeError:
                    print(f"⚠️ {self.model_files['multipliers']} dosyası bozuk, yeni bir tane oluşturulacak")
            
            # Feedback verisi (mal grubu bazlı)
            if os.path.exists(self.model_files['feedback_data']):
                try:
                    with open(self.model_files['feedback_data'], 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        for group, patterns in data.get('feedback_history', {}).items():
                            self.feedback_history[group] = defaultdict(list, patterns)
                            self.material_groups.add(group)
                except json.JSONDecodeError:
                    print(f"⚠️ {self.model_files['feedback_data']} dosyası bozuk, yeni bir tane oluşturulacak")
            
            # Mal grubu listesi
            if os.path.exists(self.model_files['material_groups']):
                try:
                    with open(self.model_files['material_groups'], 'r', encoding='utf-8') as f:
                        groups = json.load(f)
                        self.material_groups.update(groups)
                except json.JSONDecodeError:
                    print(f"⚠️ {self.model_files['material_groups']} dosyası bozuk, yeni bir tane oluşturulacak")
            
            self.calculate_pattern_confidence()
            
        except Exception as e:
            print(f"Veri yükleme hatası: {e}")

    def save_data(self):
        """Verileri kaydet"""
        try:
            # Feedback verisi
            feedback_data = {
                'feedback_history': {
                    group: dict(patterns) 
                    for group, patterns in self.feedback_history.items()
                },
                'last_saved': datetime.now().isoformat(),
                'version': 'v19_mal_grubu'
            }
            
            with open(self.model_files['feedback_data'], 'w', encoding='utf-8') as f:
                json.dump(feedback_data, f, indent=4, ensure_ascii=False)
            
            # Pattern çarpanları
            multipliers_dict = {
                group: dict(patterns) 
                for group, patterns in self.pattern_multipliers.items()
            }
            
            with open(self.model_files['multipliers'], 'w', encoding='utf-8') as f:
                json.dump(multipliers_dict, f, indent=4, ensure_ascii=False)
            
            # Mal grupları
            with open(self.model_files['material_groups'], 'w', encoding='utf-8') as f:
                json.dump(list(self.material_groups), f, indent=4, ensure_ascii=False)
            
        except Exception as e:
            print(f"Veri kaydetme hatası: {e}")
    
    def add_feedback(self, material_group, pattern, ai_ss, user_ss, material_code=None, 
                    success_rate=None, tail_risk=None, feedback_type='user_feedback'):
        """Kullanıcı feedback'ini ekle ve öğren (mal grubu bazlı) - GÜNCELLENDİ"""
        material_group = str(material_group).strip()
        pattern = str(pattern).strip().upper()
        
        if not material_group:
            material_group = "GENEL"
        
        if ai_ss <= 0 or user_ss <= 0:
            return False
        
        # Mal grubunu kaydet
        self.material_groups.add(material_group)
        
        # Çarpan hesapla
        multiplier = user_ss / ai_ss
        
        # Feedback kaydı oluştur
        feedback = {
            'timestamp': datetime.now().isoformat(),
            'pattern': pattern,
            'ai_ss': ai_ss,
            'user_ss': user_ss,
            'multiplier': multiplier,
            'material_code': material_code,
            'material_group': material_group,
            'success_rate': success_rate,
            'tail_risk': tail_risk,
            'feedback_type': feedback_type
        }
        
        # Feedback'i ekle
        if material_group not in self.feedback_history:
            self.feedback_history[material_group] = {}
        if pattern not in self.feedback_history[material_group]:
            self.feedback_history[material_group][pattern] = []
        
        self.feedback_history[material_group][pattern].append(feedback)
        
        # Pattern çarpanını GÜNCELLE (mal grubu bazlı)
        self.update_pattern_multiplier_aggressive(material_group, pattern, multiplier)
        
        # Hemen kaydet
        self.save_data()
        
        return True

    def update_pattern_multiplier_aggressive(self, material_group, pattern, new_multiplier):
        """Pattern çarpanını agresif güncelle - MAL GRUBU BAZLI"""
        if material_group not in self.pattern_multipliers:
            self.pattern_multipliers[material_group] = self.initialize_multipliers()
        
        if pattern not in self.pattern_multipliers[material_group]:
            self.pattern_multipliers[material_group][pattern] = 1.0
        
        current_mult = self.pattern_multipliers[material_group][pattern]
        feedback_count = len(self.feedback_history[material_group].get(pattern, []))
        
        # Feedback sayısına göre öğrenme oranı
        if feedback_count <= 3:
            learning_rate = 0.3      # Eskiden 0.7
        elif feedback_count <= 10:
            learning_rate = 0.2      # Eskiden 0.5
        else:
            learning_rate = 0.1      # Eskiden 0.3
        
        # Yeni çarpan
        new_mult = (1 - learning_rate) * current_mult + learning_rate * new_multiplier
        
        # Limitler (0.2 - 3.0 arası)
        new_mult = max(0.2, min(3.0, new_mult))
        
        # Güncelle
        self.pattern_multipliers[material_group][pattern] = round(new_mult, 3)
        
        # Confidence güncelle
        self.calculate_pattern_confidence()
        
    
    def calculate_pattern_confidence(self):
        """Pattern güven seviyesini hesapla (mal grubu bazlı)"""
        for material_group in self.material_groups:
            for pattern in self.patterns:
                feedbacks = self.feedback_history.get(material_group, {}).get(pattern, [])
                
                if len(feedbacks) == 0:
                    self.pattern_confidence[material_group][pattern] = 0.1
                elif len(feedbacks) < 3:
                    self.pattern_confidence[material_group][pattern] = 0.3
                elif len(feedbacks) < 10:
                    self.pattern_confidence[material_group][pattern] = 0.7
                else:
                    self.pattern_confidence[material_group][pattern] = 0.9
    
    def get_pattern_multiplier(self, material_group, pattern):
        """Pattern çarpanını getir (mal grubu bazlı)"""
        material_group = str(material_group).strip()
        pattern = str(pattern).strip().upper()
        
        # Önce mal grubuna özel çarpan
        if material_group in self.pattern_multipliers:
            if pattern in self.pattern_multipliers[material_group]:
                multiplier = self.pattern_multipliers[material_group][pattern]
                if verbose:
                    print(f"[AI HESAP] {material_group}/{pattern} için çarpan: {multiplier}")
                return multiplier
        
        # Mal grubu yoksa GENEL gruba bak
        if "GENEL" in self.pattern_multipliers and pattern in self.pattern_multipliers["GENEL"]:
            multiplier = self.pattern_multipliers["GENEL"][pattern]
            if verbose:
                print(f"[AI HESAP] GENEL/{pattern} için çarpan: {multiplier}")
            return multiplier
        
        # Hiçbiri yoksa 1.0
        if verbose:
            print(f"[AI HESAP] {material_group}/{pattern} için çarpan bulunamadı, 1.0 kullanılıyor")
        return 1.0
    
    def get_confidence(self, material_group, pattern):
        """Pattern güven seviyesini getir"""
        material_group = str(material_group).strip()
        pattern = str(pattern).strip().upper()
        
        if material_group in self.pattern_confidence:
            return self.pattern_confidence[material_group].get(pattern, 0.1)
        
        return self.pattern_confidence.get("GENEL", {}).get(pattern, 0.1)
    
    def get_feedback_stats(self):
        """Feedback istatistiklerini getir"""
        stats = {
            'total_feedbacks': 0,
            'material_groups': list(self.material_groups),
            'group_stats': {},
            'learning_rate': self.learning_rate
        }
        
        for material_group in self.material_groups:
            group_feedbacks = 0
            group_stats = {}
            
            for pattern in self.patterns:
                feedbacks = self.feedback_history.get(material_group, {}).get(pattern, [])
                group_feedbacks += len(feedbacks)
                
                if feedbacks:
                    multipliers = [fb['multiplier'] for fb in feedbacks]
                    group_stats[pattern] = {
                        'count': len(feedbacks),
                        'multiplier': self.pattern_multipliers.get(material_group, {}).get(pattern, 1.0),
                        'confidence': self.pattern_confidence.get(material_group, {}).get(pattern, 0.1),
                        'mean': float(np.mean(multipliers)) if multipliers else 1.0,
                        'std': float(np.std(multipliers)) if len(multipliers) > 1 else 0.0
                    }
            
            stats['total_feedbacks'] += group_feedbacks
            stats['group_stats'][material_group] = {
                'total_feedbacks': group_feedbacks,
                'patterns': group_stats
            }
        
        return stats
    
    def learn_from_excel(self, excel_path):
        """Excel'den feedback yükle ve öğren"""
        try:
            df = pd.read_excel(excel_path)
            
            required_columns = ['Mal_Grubu', 'Malzeme_Kodu', 'AI_Pattern', 'AI_SS', 'Kullanıcı_SS']
            missing_columns = [col for col in required_columns if col not in df.columns]
            
            if missing_columns:
                return False, f"Eksik kolonlar: {', '.join(missing_columns)}"
            
            feedback_count = 0
            error_count = 0
            
            for idx, row in df.iterrows():
                try:
                    if pd.notna(row['Kullanıcı_SS']):
                        ai_ss = float(row['AI_SS'])
                        user_ss = float(row['Kullanıcı_SS'])
                        pattern = str(row['AI_Pattern']).strip().upper()
                        material_group = str(row['Mal_Grubu']).strip()
                        
                        if ai_ss > 0 and user_ss > 0:
                            success = self.add_feedback(
                                material_group,
                                pattern,
                                ai_ss,
                                user_ss,
                                str(row['Malzeme_Kodu'])
                            )
                            
                            if success:
                                feedback_count += 1
                except Exception as e:
                    print(f"Feedback hatası satır {idx}: {e}")
                    error_count += 1
            
            if feedback_count > 0:
                return True, f"{feedback_count} adet feedback öğrenildi. {error_count} hata."
            else:
                return False, "Geçerli feedback bulunamadı."
                
        except Exception as e:
            return False, f"Excel okuma hatası: {str(e)}"
    
    def reset_learning(self):
        """Tüm öğrenmeyi sıfırla"""
        try:
            # Belleği temizle
            self.feedback_history = defaultdict(lambda: defaultdict(list))
            self.pattern_multipliers = defaultdict(self.initialize_multipliers)
            self.pattern_confidence = defaultdict(lambda: defaultdict(float))
            self.material_groups = set()
            
            # Dosyaları sil
            for file_path in self.model_files.values():
                if os.path.exists(file_path):
                    os.remove(file_path)
            return True
            
        except Exception as e:
            print(f"Öğrenme sıfırlama hatası: {e}")
            return False

    def debug_historical_learning(self, filepath):
        """Tarihsel öğrenmeyi debug et"""
        try:
            historical_df = pd.read_excel(filepath)
            print(f"📊 EXCEL DOSYASI BİLGİLERİ:")
            print(f"  Satır sayısı: {len(historical_df)}")
            print(f"  Sütun sayısı: {len(historical_df.columns)}")
            print(f"  Sütun isimleri: {list(historical_df.columns)}")
            
           
            
            return True, "Debug tamamlandı, konsola bakın"
            
        except Exception as e:
            return False, f"Debug hatası: {str(e)}"

# ========== GÜNCELLENMİŞ ANA AI SİSTEMİ (EKSİK METODLAR EKLENDİ) ==========
class ComprehensiveAIEmniyetStoku:
    """Kapsamlı AI Emniyet Stoku Sistemi - MAL GRUBU BAZLI"""
    
    def __init__(self, days_per_week=6):
        self.days_per_week = days_per_week
        self.demand_analyzer = AdvancedDemandAnalyzer(days_per_week)
        self.ss_optimizer = ComprehensiveSafetyStockOptimizer(days_per_week)
        self.learning_system = AILearningSystem()
        self.historical_learner = HistoricalLearningSystem(self)
        
        self.service_level = 0.95
        
        self.stats = {
            'total_calculations': 0,
            'pattern_distribution': {},
            'feedback_learning_count': 0,
            'material_group_distribution': {},
            'historical_learning_count': 0
        }
    
    def calculate_comprehensive_safety_stock(self, weekly_data, lead_time_days, material_info=None):
        """Kapsamlı emniyet stoku hesaplama - CV BAZLI GÜNCELLEME"""
        self.stats['total_calculations'] += 1
        
        # Mal grubu bilgisini al
        material_group = material_info.get('group', '') if material_info else ''
        
        # 1. Pattern analizi
        pattern, pattern_stats = self.demand_analyzer.analyze_demand_pattern(weekly_data)
        
        # CV değerini kontrol et
        cv = pattern_stats.get('cv', 0)
        zero_ratio = pattern_stats.get('zero_ratio', 0)
        
        if verbose:
            print(f"[HESAP] Malzeme: {material_info.get('code', '')}, Grup: {material_group}, Pattern: {pattern}, CV: {cv:.2f}, Zero_Ratio: {zero_ratio:.2f}")
        
        # 2. Tüm metodları hesapla
        all_methods = self.ss_optimizer.calculate_all_methods(
            weekly_data, 
            lead_time_days, 
            self.service_level
        )
        
        # 3. Günlük istatistikler
        daily_mean, daily_std = self.ss_optimizer.calculate_daily_stats(weekly_data)
        daily_avg_demand = daily_mean if daily_mean > 0 else 0
        lead_time_demand = daily_avg_demand * lead_time_days
        
        # 4. AI çarpanını al (MAL GRUBU BAZLI)
        ai_multiplier = self.learning_system.get_pattern_multiplier(material_group, pattern)
        ai_confidence = self.learning_system.get_confidence(material_group, pattern)
        
        # 5. CV'ye göre çarpanı ayarla
        #Silindi ai_multiplier = self.adjust_pattern_multiplier_for_cv(material_group, pattern, cv, ai_multiplier)
        
        if verbose:
            print(f"[HESAP] Grup: {material_group}, Pattern: {pattern}, CV: {cv:.2f}, AI Çarpan: {ai_multiplier:.3f}")
        
        # 6. Hybrid SS'yi temel al
        base_ss = all_methods['hybrid_ss']
        
        # CV'ye göre ek çarpan uygula
        cv_multiplier = 1.0
        if cv > 0.7:
            cv_multiplier = 1.2 + (cv - 0.7) * 0.5  # CV 0.7'den sonra her 0.1 için %5 ek
        elif cv > 0.4:
            cv_multiplier = 1.1
        
        
        ai_ss = base_ss * ai_multiplier
        
        # 7. Limitler - DAHA GENİŞ SINIRLAR
        if daily_avg_demand > 0:
            min_ss = daily_avg_demand * 1  # 1 günlük talep (arttırıldı)
            max_ss = lead_time_demand * 1  # %0 daha yüksek
            
            ai_ss = max(min_ss, min(max_ss, ai_ss))
            
            # Diğer SS'leri de sınırla
            for method in all_methods:
                all_methods[method] = max(min_ss, min(max_ss, all_methods[method]))
        
        # 8. Mal grubu dağılımını güncelle
        if material_group:
            if material_group in self.stats['material_group_distribution']:
                self.stats['material_group_distribution'][material_group] += 1
            else:
                self.stats['material_group_distribution'][material_group] = 1
        
        # 9. Sonuçları hazırla
        result = {
            'material_group': material_group,
            'material_code': material_info.get('code', '') if material_info else '',
            'material_desc': material_info.get('desc', '') if material_info else '',
            'pattern': pattern,
            'daily_avg_demand': round(daily_avg_demand, 2),
            'lead_time_demand': round(lead_time_demand, 2),
            'base_ss': round(base_ss, 2),
            'ai_ss': round(ai_ss, 2),
            'ai_multiplier': round(ai_multiplier, 3),
            'ai_confidence': round(ai_confidence, 2),
            'lead_time_days': lead_time_days,
            'lead_time_weeks': round(lead_time_days / self.days_per_week, 2),
            'cv': round(pattern_stats.get('cv', 0), 4),
            'zero_ratio': round(pattern_stats.get('zero_ratio', 0), 4),
            'classic_ss': round(all_methods['classic_ss'], 2),
            'croston_ss': round(all_methods['croston_ss'], 2),
            'syntetos_boylan_ss': round(all_methods['syntetos_boylan_ss'], 2),
            'bootstrapping_ss': round(all_methods['bootstrapping_ss'], 2),
            'ml_ss': round(all_methods['ml_ss'], 2),
            'hybrid_ss': round(all_methods['hybrid_ss'], 2),
            'W1': weekly_data[0] if len(weekly_data) > 0 else 0,
            'W2': weekly_data[1] if len(weekly_data) > 1 else 0,
            'W3': weekly_data[2] if len(weekly_data) > 2 else 0,
            'W4': weekly_data[3] if len(weekly_data) > 3 else 0,
            'W5': weekly_data[4] if len(weekly_data) > 4 else 0,
            'W6': weekly_data[5] if len(weekly_data) > 5 else 0,
            'W7': weekly_data[6] if len(weekly_data) > 6 else 0,
            'W8': weekly_data[7] if len(weekly_data) > 7 else 0
        }
        
        return result
      
    def calculate_with_historical_knowledge(self, weekly_data_8, lead_time_days, material_info, 
                                           historical_data_104=None, use_seasonal=False):
        """Tarihsel bilgi ile gelişmiş hesaplama"""
        # Eğer tarihsel veri yoksa veya kullanma seçeneği False ise normal hesaplama yap
        if historical_data_104 is None or not use_seasonal or len(historical_data_104) < 8:
            return self.calculate_comprehensive_safety_stock(
                weekly_data_8, lead_time_days, material_info
            )
        
        self.stats['total_calculations'] += 1
        
        # Mal grubu bilgisini al
        material_group = material_info.get('group', '') if material_info else ''
        
        # 1. Pattern analizi (8 hafta)
        pattern_8weeks, pattern_stats_8 = self.demand_analyzer.analyze_demand_pattern(weekly_data_8)
        
        # 2. Tarihsel pattern analizi (104 hafta)
        if len(historical_data_104) >= 52:  # En az 1 yıl veri varsa
            # Son 52 haftayı al (1 yıl)
            last_year_data = historical_data_104[-52:] if len(historical_data_104) >= 52 else historical_data_104
            pattern_historical, pattern_stats_hist = self.demand_analyzer.analyze_demand_pattern(last_year_data)
            
            # Tüm tarihsel veriyi analiz et
            pattern_all_historical, pattern_stats_all = self.demand_analyzer.analyze_demand_pattern(historical_data_104)
            
            # Pattern birleştirme
            final_pattern = self._merge_patterns(pattern_8weeks, pattern_historical, pattern_all_historical)
        else:
            final_pattern = pattern_8weeks
        
        # 3. Tüm metodları hesapla
        all_methods = self.ss_optimizer.calculate_all_methods(
            weekly_data_8, 
            lead_time_days, 
            self.service_level
        )
        
        # 4. Günlük istatistikler
        daily_mean, daily_std = self.ss_optimizer.calculate_daily_stats(weekly_data_8)
        daily_avg_demand = daily_mean if daily_mean > 0 else 0
        lead_time_demand = daily_avg_demand * lead_time_days
        
        # 5. AI çarpanını al (MAL GRUBU BAZLI)
        ai_multiplier = self.learning_system.get_pattern_multiplier(material_group, final_pattern)
        ai_confidence = self.learning_system.get_confidence(material_group, final_pattern)
        
        if verbose:
            print(f"[HESAP] Grup: {material_group}, AI Çarpan: {ai_multiplier}, Pattern: {final_pattern}")
        
        # 6. Tarihsel çarpan hesapla (varsa)
        historical_multiplier = 1.0
        if len(historical_data_104) >= 8:
            historical_multiplier = self._calculate_historical_multiplier(
                weekly_data_8, historical_data_104, lead_time_days
            )
        
        # 7. Mevsimsel çarpan (eğer use_seasonal True ise)
        seasonal_multiplier = 1.0
        if use_seasonal:
            current_month = datetime.now().month
            seasonal_multiplier = self.historical_learner.get_seasonal_multiplier(
                material_group, final_pattern, current_month
            )
        
        # 8. Combined çarpan
        combined_multiplier = ai_multiplier * historical_multiplier * seasonal_multiplier
        
        try:
            tuning = getattr(self, "tuning", None)
        except Exception:
            tuning = None

        if tuning is not None:
            # ai_multiplier clamp
            if 'ai_multiplier' in locals():
                ai_multiplier = max(float(tuning.ai_multiplier_min), min(float(tuning.ai_multiplier_max), float(ai_multiplier)))

            # combined_multiplier clamp
            combined_multiplier = max(float(tuning.combined_multiplier_min),
                                    min(float(tuning.combined_multiplier_max), float(combined_multiplier)))

        # 9. Hybrid SS'yi temel al
        base_ss = all_methods['hybrid_ss']
        
        ai_ss = base_ss * combined_multiplier
        
        

        # 10. Limitler
        if daily_avg_demand > 0:
            min_ss = daily_avg_demand * 1
            max_ss = lead_time_demand * 1.0
            
            ai_ss = max(min_ss, min(max_ss, ai_ss))
            
            # Diğer SS'leri de sınırla
            for method in all_methods:
                all_methods[method] = max(min_ss, min(max_ss, all_methods[method]))
        
        # 11. Pattern dağılımını güncelle
        if final_pattern in self.stats['pattern_distribution']:
            self.stats['pattern_distribution'][final_pattern] += 1
        else:
            self.stats['pattern_distribution'][final_pattern] = 1
        
        # 12. Mal grubu dağılımını güncelle
        if material_group:
            if material_group in self.stats['material_group_distribution']:
                self.stats['material_group_distribution'][material_group] += 1
            else:
                self.stats['material_group_distribution'][material_group] = 1
        
        # 13. Sonuçları hazırla
        result = {
            'material_group': material_group,
            'material_code': material_info.get('code', '') if material_info else '',
            'material_desc': material_info.get('desc', '') if material_info else '',
            'pattern': final_pattern,
            'pattern_8weeks': pattern_8weeks,
            'daily_avg_demand': round(daily_avg_demand, 2),
            'lead_time_demand': round(lead_time_demand, 2),
            'base_ss': round(base_ss, 2),
            'ai_ss': round(ai_ss, 2),
            'ai_multiplier': round(ai_multiplier, 3),
            'historical_multiplier': round(historical_multiplier, 3),
            'seasonal_multiplier': round(seasonal_multiplier, 3),
            'combined_multiplier': round(combined_multiplier, 3),
            'ai_confidence': round(ai_confidence, 2),
            'lead_time_days': lead_time_days,
            'lead_time_weeks': round(lead_time_days / self.days_per_week, 2),
            'cv': round(pattern_stats_8.get('cv', 0), 4),
            'zero_ratio': round(pattern_stats_8.get('zero_ratio', 0), 4),
            'classic_ss': round(all_methods['classic_ss'], 2),
            'croston_ss': round(all_methods['croston_ss'], 2),
            'syntetos_boylan_ss': round(all_methods['syntetos_boylan_ss'], 2),
            'bootstrapping_ss': round(all_methods['bootstrapping_ss'], 2),
            'ml_ss': round(all_methods['ml_ss'], 2),
            'hybrid_ss': round(all_methods['hybrid_ss'], 2),
            'historical_weeks': len(historical_data_104),
            'W1': weekly_data_8[0] if len(weekly_data_8) > 0 else 0,
            'W2': weekly_data_8[1] if len(weekly_data_8) > 1 else 0,
            'W3': weekly_data_8[2] if len(weekly_data_8) > 2 else 0,
            'W4': weekly_data_8[3] if len(weekly_data_8) > 3 else 0,
            'W5': weekly_data_8[4] if len(weekly_data_8) > 4 else 0,
            'W6': weekly_data_8[5] if len(weekly_data_8) > 5 else 0,
            'W7': weekly_data_8[6] if len(weekly_data_8) > 6 else 0,
            'W8': weekly_data_8[7] if len(weekly_data_8) > 7 else 0
        }
        
        return result
    
    def _merge_patterns(self, pattern_8weeks, pattern_historical, pattern_all_historical):
        """Pattern'leri birleştir"""
        # Pattern öncelik sırası
        pattern_priority = {
            "SIFIR_TALEP": 1,
            "ARALIKLI_YUKSEK": 2,
            "ARALIKLI_DUSUK": 3,
            "ASIRI_DEGISKEN": 4,
            "YUKSEK_DEGISKEN": 5,
            "DEGISKEN": 6,
            "DUZENLI_AZALIS": 7,
            "DUZENLI_ARTS": 8,
            "DUZENLI_YUKSEK": 9,
            "DUZENLI_SABIT": 10,
            "STANDART": 11
        }
        
        # Pattern listesi
        patterns = [pattern_8weeks, pattern_historical, pattern_all_historical]
        
        # Önceliği en yüksek olan pattern'i bul (en düşük sayı)
        best_pattern = pattern_8weeks
        best_priority = pattern_priority.get(pattern_8weeks, 99)
        
        for pattern in patterns:
            if pattern in pattern_priority:
                priority = pattern_priority[pattern]
                if priority < best_priority:
                    best_priority = priority
                    best_pattern = pattern
        
        return best_pattern
    
    def _calculate_historical_multiplier(self, weekly_data_8, historical_data_104, lead_time_days):
        """Tarihsel verilerden çarpan hesapla"""
        try:
            if len(historical_data_104) < 8:
                return 1.0
            
            # 1. Mevcut 8 hafta için SS hesapla
            current_ss = self.ss_optimizer.hybrid_safety_stock(
                weekly_data_8, lead_time_days, self.service_level
            )
            
            if current_ss <= 0:
                return 1.0
            
            # 2. Tarihsel verilerden pencere analizi
            multipliers = []
            
            # 8 haftalık pencerelerle tarihi tarayalım
            window_size = 8
            step_size = 4  # 4 haftada bir
            
            for i in range(0, len(historical_data_104) - window_size - step_size, step_size):
                # Eğitim penceresi
                train_data = historical_data_104[i:i+window_size]
                
                # Test penceresi (sonraki step_size hafta)
                test_data = historical_data_104[i+window_size:i+window_size+step_size]
                
                # Eğitim penceresi için SS hesapla
                train_ss = self.ss_optimizer.hybrid_safety_stock(
                    train_data, lead_time_days, self.service_level
                )
                
                # Test penceresindeki maksimum talebi bul
                if test_data:
                    max_test_demand = max(test_data)
                    
                    # Günlük talebe çevir
                    daily_max_test = max_test_demand / self.days_per_week
                    test_need = daily_max_test * lead_time_days
                    
                    if train_ss > 0 and test_need > 0:
                        multiplier = test_need / train_ss
                        # Makul çarpan aralığında mı kontrol et
                        if 0.5 <= multiplier <= 2.0:
                            multipliers.append(multiplier)
            
            # Ortalama çarpanı hesapla
            if multipliers:
                avg_multiplier = np.mean(multipliers)
                # 0.5 ile 2.0 arasında sınırla
                return max(0.5, min(2.0, avg_multiplier))
            else:
                return 1.0
            
        except Exception as e:
            print(f"[HISTORICAL] Çarpan hesaplama hatası: {e}")
            return 1.0

    # ========== EKSİK METODLARI EKLEYELİM ==========
    
    def get_learning_stats(self):
        """Öğrenme istatistiklerini getir"""
        learning_stats = self.learning_system.get_feedback_stats()
        
        combined_stats = {
            'system_stats': self.stats,
            'learning_stats': learning_stats,
            'pattern_multipliers': self.learning_system.pattern_multipliers,
            'pattern_confidences': dict(self.learning_system.pattern_confidence)
        }
        
        return combined_stats
    
    def export_comprehensive_results(self, results_df, output_path):
        """
        Kapsamlı sonuçları Excel'e aktar.
        - Sonuçlar sayfası: AI_SS, tüm multiplier'lar ve tüm hesaplama detayları
        - Özet, Mal Grubu özeti, Feedback şablonu, Pattern çarpanları ayrı sayfalarda
        """
        try:
            with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
                # ---------- 1. ANA SONUÇLAR (Tüm multiplier'lar dahil) ----------
                # results_df zaten aşağıdaki sütunları içermelidir:
                # AI_Multiplier, Seasonal_Multiplier, Historical_Multiplier, Combined_Multiplier
                results_df.to_excel(writer, sheet_name='Sonuçlar', index=False)

                # ---------- 2. ÖZET TABLO (create_summary_table içinde multiplier'lar varsa kalır) ----------
                summary_df = self.create_summary_table(results_df)
                summary_df.to_excel(writer, sheet_name='Özet', index=False)

                # ---------- 3. MAL GRUBU ÖZETİ ----------
                group_summary_df = self.create_group_summary(results_df)
                if not group_summary_df.empty:
                    group_summary_df.to_excel(writer, sheet_name='Mal_Grupları_Özet', index=False)

                # ---------- 4. FEEDBACK ŞABLONU (Kullanıcı_SS sütunu boş) ----------
                template_df = self.create_feedback_template(results_df)
                template_df.to_excel(writer, sheet_name='Feedback_Şablonu', index=False)

                # ---------- 5. PATTERN ÇARPANLARI (AI öğrenme tablosu) ----------
                pattern_multipliers = self.get_pattern_multipliers_table()
                if not pattern_multipliers.empty:
                    pattern_multipliers.to_excel(writer, sheet_name='Pattern_Çarpanlar', index=False)

            return True, f"✅ Excel dosyası oluşturuldu: {output_path}"

        except Exception as e:
            return False, f"❌ Excel oluşturma hatası: {str(e)}"

    def get_pattern_multipliers_table(self):
        """Pattern çarpanlarını tablo olarak getir"""
        stats = self.get_learning_stats()
        pattern_multipliers = stats.get('pattern_multipliers', {})
        
        rows = []
        for material_group, patterns in pattern_multipliers.items():
            for pattern, multiplier in patterns.items():
                rows.append({
                    'Mal_Grubu': material_group,
                    'Pattern': pattern,
                    'Çarpan': multiplier,
                    'Güven': stats.get('pattern_confidences', {}).get(material_group, {}).get(pattern, 0.1)
                })
        
        return pd.DataFrame(rows)

    def adjust_pattern_multiplier_for_cv(self, material_group, pattern, cv, current_multiplier):
        """CV değerine göre pattern çarpanını ayarla"""
        
        
        return current_multiplier

    def create_summary_table(self, df):
        """Özet tablo oluştur"""
        summary_cols = [
            'Mal_Grubu', 'Malzeme_Kodu', 'Malzeme_Aciklama', 'AI_Pattern', 
            'AI_Multiplier', 'AI_Confidence',
            'Tedarik_Suresi', 'W1', 'W2', 'W3', 'W4', 'W5', 'W6', 'W7', 'W8',
            'CV', 'Zero_Ratio',
            'Classic_SS', 'Croston_SS', 'Syntetos_Boylan_SS', 
            'Bootstrapping_SS', 'ML_SS', 'Hybrid_SS', 'AI_SS',
            'Kullanıcı_SS'
        ]
        
        # Sütun isimlerini kontrol et
        available_cols = []
        for col in summary_cols:
            if col in df.columns:
                available_cols.append(col)
        
        summary_df = df[available_cols].copy()
        
        # Eksik sütunları ekle
        if 'Kullanıcı_SS' not in summary_df.columns:
            summary_df['Kullanıcı_SS'] = ''
        
        return summary_df

    def create_feedback_template(self, df):
        """Feedback şablonu oluştur"""
        template_cols = ['Mal_Grubu', 'Malzeme_Kodu', 'AI_Pattern', 'AI_SS', 'Kullanıcı_SS']
        
        # Sütun isimlerini kontrol et
        available_cols = []
        for col in template_cols:
            if col in df.columns:
                available_cols.append(col)
        
        template_df = df[available_cols].copy()
        
        # Sütun sırasını düzenle
        final_cols = ['Mal_Grubu', 'Malzeme_Kodu', 'AI_Pattern', 'AI_SS', 'Kullanıcı_SS']
        final_available_cols = [col for col in final_cols if col in template_df.columns]
        
        template_df = template_df[final_available_cols]
        
        if 'Kullanıcı_SS' in template_df.columns:
            template_df['Kullanıcı_SS'] = ''
        else:
            template_df['Kullanıcı_SS'] = ''
        
        return template_df
    
    def learn_from_excel_feedback(self, excel_path):
        """Excel'den feedback öğren"""
        success, message = self.learning_system.learn_from_excel(excel_path)
        
        if success:
            self.stats['feedback_learning_count'] += 1
        
        return success, message
    
    def reset_ai_learning(self):
        """AI öğrenmeyi sıfırla"""
        return self.learning_system.reset_learning()

    def create_group_pattern_matrix(self, df):
        """Mal Grubu - Pattern Matrisi (Count)"""
        if 'Mal_Grubu' not in df.columns or 'AI_Pattern' not in df.columns:
            return pd.DataFrame()
        
        # Çapraz tablo oluştur
        matrix = pd.crosstab(df['Mal_Grubu'], df['AI_Pattern'], margins=True, margins_name="TOPLAM")
        
        # Sütun sırasını pattern listesine göre düzenle
        pattern_order = [
            "DUZENLI_SABIT", "DUZENLI_YUKSEK", "DUZENLI_ARTS", "DUZENLI_AZALIS",
            "DEGISKEN", "YUKSEK_DEGISKEN", "ASIRI_DEGISKEN",
            "ARALIKLI_DUSUK", "ARALIKLI_YUKSEK",
            "SIFIR_TALEP", "STANDART", "TOPLAM"
        ]
        
        # Sadece mevcut patternleri al
        existing_patterns = [p for p in pattern_order if p in matrix.columns]
        matrix = matrix[existing_patterns]
        
        return matrix
    
    def create_group_multiplier_matrix(self):
        """Mal Grubu - Pattern Çarpan Matrisi (AI Öğrenme)"""
        try:
            stats = self.get_learning_stats()
            pattern_multipliers = stats.get('pattern_multipliers', {})
            
            if not pattern_multipliers:
                return pd.DataFrame()
            
            # Pattern sıralaması
            patterns = [
                "DUZENLI_SABIT", "DUZENLI_YUKSEK", "DUZENLI_ARTS", "DUZENLI_AZALIS",
                "DEGISKEN", "YUKSEK_DEGISKEN", "ASIRI_DEGISKEN",
                "ARALIKLI_DUSUK", "ARALIKLI_YUKSEK",
                "SIFIR_TALEP", "STANDART"
            ]
            
            # Mal gruplarını al ve sırala
            material_groups = sorted(list(pattern_multipliers.keys()))
            
            # Boş DataFrame oluştur
            matrix_data = []
            for group in material_groups:
                row = {'Mal_Grubu': group}
                for pattern in patterns:
                    multiplier = pattern_multipliers.get(group, {}).get(pattern, 1.0)
                    row[pattern] = multiplier
                matrix_data.append(row)
            
            # DataFrame oluştur
            df = pd.DataFrame(matrix_data)
            
            # Mal_Grubu'nu index yap
            df.set_index('Mal_Grubu', inplace=True)
            
            # TOPLAM satırı ekle (ortalamalar)
            df.loc['ORTALAMA'] = df.mean()
            
            return df
        
        except Exception as e:
            print(f"Çarpan matrisi oluşturma hatası: {e}")
            return pd.DataFrame()

    def create_group_statistics_matrix(self, results_df):
        """Mal Grubu - İstatistik Matrisi"""
        if 'Mal_Grubu' not in results_df.columns:
            return pd.DataFrame()
        
        stats_data = []
        
        for group in results_df['Mal_Grubu'].unique():
            group_df = results_df[results_df['Mal_Grubu'] == group]
            
            stats = {
                'Mal_Grubu': group,
                'Malzeme_Sayısı': len(group_df),
                'Ort_AI_SS': group_df['AI_SS'].mean(),
                'Ort_AI_Çarpan': group_df['AI_Multiplier'].mean(),
                'Ort_Classic_SS': group_df['Classic_SS'].mean(),
                'Ort_ML_SS': group_df['ML_SS'].mean(),
                'Ort_Hybrid_SS': group_df['Hybrid_SS'].mean(),
                'Ort_Zero_Ratio': group_df['Zero_Ratio'].mean() if 'Zero_Ratio' in group_df.columns else 0,
                'Ort_CV': group_df['CV'].mean() if 'CV' in group_df.columns else 0
            }
            
            # Pattern dağılımı
            pattern_counts = group_df['AI_Pattern'].value_counts()
            for pattern, count in pattern_counts.items():
                stats[f'Pattern_{pattern}'] = count
            
            stats_data.append(stats)
        
        df = pd.DataFrame(stats_data)
        
        # TOPLAM satırı
        total_row = {'Mal_Grubu': 'TOPLAM'}
        for col in df.columns:
            if col != 'Mal_Grubu':
                if df[col].dtype in ['int64', 'float64']:
                    total_row[col] = df[col].sum() if 'Sayısı' in col or 'Pattern_' in col else df[col].mean()
        
        df = pd.concat([df, pd.DataFrame([total_row])], ignore_index=True)
        
        return df
    
    def create_pattern_detail_matrix(self, results_df):
        """Pattern detay matrisi"""
        if 'AI_Pattern' not in results_df.columns:
            return pd.DataFrame()
        
        detail_data = []
        
        for pattern in results_df['AI_Pattern'].unique():
            pattern_df = results_df[results_df['AI_Pattern'] == pattern]
            
            detail = {
                'Pattern': pattern,
                'Malzeme_Sayısı': len(pattern_df),
                'Ort_AI_SS': pattern_df['AI_SS'].mean(),
                'Ort_AI_Çarpan': pattern_df['AI_Multiplier'].mean(),
                'Ort_Zero_Ratio': pattern_df['Zero_Ratio'].mean(),
                'Ort_CV': pattern_df['CV'].mean(),
                'Min_AI_SS': pattern_df['AI_SS'].min(),
                'Max_AI_SS': pattern_df['AI_SS'].max()
            }
            
            # Mal grubu dağılımı
            if 'Mal_Grubu' in pattern_df.columns:
                group_counts = pattern_df['Mal_Grubu'].value_counts()
                for group, count in group_counts.items():
                    detail[f'Grp_{group}'] = count
            
            detail_data.append(detail)
        
        return pd.DataFrame(detail_data)

    def create_group_summary(self, df):
        """Mal grubu bazlı özet tablo oluştur"""
        if 'Mal_Grubu' not in df.columns:
            return pd.DataFrame()
        
        group_summary = []
        
        for group_name in df['Mal_Grubu'].unique():
            group_df = df[df['Mal_Grubu'] == group_name]
            
            summary = {
                'Mal_Grubu': group_name,
                'Malzeme_Sayısı': len(group_df),
                'Ort_AI_SS': group_df['AI_SS'].mean(),
                'Ort_AI_Çarpan': group_df['AI_Multiplier'].mean(),
                'Ort_Classic_SS': group_df['Classic_SS'].mean(),
                'Ort_ML_SS': group_df['ML_SS'].mean(),
                'Ort_Hybrid_SS': group_df['Hybrid_SS'].mean(),
                'Ort_Zero_Ratio': group_df['Zero_Ratio'].mean() if 'Zero_Ratio' in group_df.columns else 0,
                'Pattern_Dağılımı': ', '.join([f"{p}:{c}" for p, c in group_df['AI_Pattern'].value_counts().head(3).items()])
            }
            
            group_summary.append(summary)
        
        return pd.DataFrame(group_summary)

    def learn_from_historical_file(self, filepath, progress_callback=None):
        """Tarihsel veri dosyasından öğren - SADECE W FORMATI"""
        try:
            if progress_callback:
                progress_callback(5, "Excel dosyası okunuyor...")
            
            historical_df = pd.read_excel(filepath)
            
            if progress_callback:
                progress_callback(25, f"{len(historical_df)} satır yüklendi")
            
            # W sütunlarını kontrol et
            week_columns = [col for col in historical_df.columns if str(col).startswith('W')]
            
            if len(week_columns) < 12:
                return False, f"Yetersiz W sütunu: {len(week_columns)} (en az 12 gerekli)"
            
            print(f"[DEBUG] {len(week_columns)} W sütunu bulundu: {week_columns[:5]}...")
            
            # İlerleme callback'i ile öğrenme fonksiyonunu çağır
            success, message = self.historical_learner.learn_from_historical_data(
                historical_df, progress_callback
            )
            
            if success:
                self.stats['historical_learning_count'] += 1
            
            return success, message
            
        except Exception as e:
            if progress_callback:
                progress_callback(0, f"❌ Hata: {str(e)[:50]}")
            return False, f"Tarihli veri okuma hatası: {str(e)}"
        
# ========== GUI ==========

# ========== 6. GÜNCELLENMİŞ GUI ==========
class EnhancedGUI:
    """Gelişmiş GUI Sınıfı - TARİHSEL ÖĞRENME DESTEKLİ"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("AI Emniyet Stoku Sistemi v20 - Tarihsel Öğrenme")
        self.root.geometry("1600x1000")
        
        self.ai_system = ComprehensiveAIEmniyetStoku()

    # DEBUG: Yüklenen verileri kontrol et
        seasonal_count = len(self.ai_system.historical_learner.seasonal_multipliers)
        print(f"[INIT] Uygulama başladı, yüklenen seasonal çarpan sayısı: {seasonal_count}")
    
        if seasonal_count > 0:
            print(f"[INIT] Örnek seasonal keys: {list(self.ai_system.historical_learner.seasonal_multipliers.keys())[:5]}")

        self.df = None
        self.results_df = None
        self.week_columns = ['W1', 'W2', 'W3', 'W4', 'W5', 'W6', 'W7', 'W8']
        self.group_column = 'Mal_Grubu'
        
        # YENİ EKLENEN ÖZNİTELİKLER
        self.historical_progress_var = None
        self.historical_progress_bar = None
        self.historical_progress_label = None

        self.setup_gui()
        self.update_status("Sistem hazır")
    
    def setup_gui(self):
        """GUI'yi kur"""
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.setup_main_tab()        # Ana hesaplama
        self.setup_historical_tab()  # Tarihsel öğrenme
        self.setup_analysis_tab()    # Grafik analiz
        self.setup_learning_tab()    # AI öğrenme
        self.setup_matrix_tab()      # Matris görüntüleme
        
        self.status_var = tk.StringVar(value="Sistem hazır")
        status_bar = ttk.Label(self.root, textvariable=self.status_var, 
                             relief=tk.SUNKEN, anchor=tk.W)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)
    
    def setup_main_tab(self):
        """Ana sekme - Haftalık hesaplama"""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="📊 Haftalık Hesaplama")
        
        # Üst kısım
        top_frame = ttk.Frame(frame)
        top_frame.pack(fill=tk.X, padx=10, pady=5)
        
        # Dosya yükleme
        file_frame = ttk.LabelFrame(top_frame, text="8 Haftalık Excel Dosyası", padding=10)
        file_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        
        ttk.Label(file_frame, text="Dosya:").grid(row=0, column=0, padx=5, pady=5, sticky="w")
        
        self.file_path_var = tk.StringVar()
        file_entry = ttk.Entry(file_frame, textvariable=self.file_path_var, width=50)
        file_entry.grid(row=0, column=1, padx=5, pady=5, sticky="ew")
        
        ttk.Button(file_frame, text="Gözat", command=self.browse_file).grid(row=0, column=2, padx=5, pady=5)
        ttk.Button(file_frame, text="Yükle", command=self.load_weekly_data).grid(row=0, column=3, padx=5, pady=5)
        
        self.data_info_var = tk.StringVar(value="")
        ttk.Label(file_frame, textvariable=self.data_info_var).grid(row=1, column=0, columnspan=4, padx=5, pady=5, sticky="w")
        
        # Hesaplama seçenekleri
        options_frame = ttk.LabelFrame(top_frame, text="Hesaplama Seçenekleri", padding=10)
        options_frame.pack(side=tk.RIGHT, fill=tk.BOTH, padx=5)
        
        self.use_seasonal_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(options_frame, text="Mevsimsel Çarpanları Kullan", 
                       variable=self.use_seasonal_var).pack(anchor="w", pady=2)
        
        # Hesaplama butonları
        ttk.Button(options_frame, text="Hesapla", command=self.start_calculation, 
                  width=15).pack(pady=5)
        ttk.Button(options_frame, text="Excel'e Aktar", command=self.export_results, 
                  width=15).pack(pady=5)
        

        
        # Progress
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(frame, variable=self.progress_var, maximum=100)
        self.progress_bar.pack(fill=tk.X, padx=10, pady=5)
        
        self.progress_label = ttk.Label(frame, text="")
        self.progress_label.pack()
        
        # Sonuçlar tablosu
        results_frame = ttk.LabelFrame(frame, text="Hesaplama Sonuçları", padding=10)
        results_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        # Treeview
        self.results_tree = ttk.Treeview(results_frame, height=15)
        
        vsb = ttk.Scrollbar(results_frame, orient="vertical", command=self.results_tree.yview)
        hsb = ttk.Scrollbar(results_frame, orient="horizontal", command=self.results_tree.xview)
        self.results_tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        
        self.results_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        hsb.pack(side=tk.BOTTOM, fill=tk.X)
        
        # Hızlı istatistik
        stats_frame = ttk.Frame(results_frame)
        stats_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=5)
        
        self.stats_text = scrolledtext.ScrolledText(stats_frame, width=40, height=15)
        self.stats_text.pack(fill=tk.BOTH, expand=True)

        

    def update_historical_progress(self, value, message=None):
        """Tarihsel öğrenme ilerlemesini güncelle"""
        try:
            # Değeri sınırla
            value = max(0, min(100, value))
            
            # İlerleme değişkenini güncelle
            if self.historical_progress_var:
                self.historical_progress_var.set(value)
            
            # Mesajı güncelle
            if message and self.historical_progress_label:
                self.historical_progress_label.config(text=message[:60])  # Kısa mesaj
            
            # GUI'yi güncelle
            self.root.update_idletasks()
                
        except Exception as e:
            print(f"İlerleme güncelleme hatası: {e}")

    def setup_analysis_tab(self):
        """Grafik Analiz Sekmesi"""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="📈 Grafik Analiz")
        
        # Kontrol paneli
        control_frame = ttk.LabelFrame(frame, text="Grafik Kontrolleri", padding=10)
        control_frame.pack(fill=tk.X, padx=10, pady=5)
        
        ttk.Button(control_frame, text="Tüm Grafikleri Oluştur", 
                  command=self.create_all_charts).pack(side=tk.LEFT, padx=5)
        ttk.Button(control_frame, text="Grafikleri Temizle", 
                  command=self.clear_charts).pack(side=tk.LEFT, padx=5)
        
        # Grafikler için canvas
        self.chart_canvas_frame = ttk.Frame(frame)
        self.chart_canvas_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        # 2x2 grid için frame'ler
        self.chart_frames = []
        for i in range(4):
            frame = ttk.Frame(self.chart_canvas_frame)
            frame.grid(row=i//2, column=i%2, padx=5, pady=5, sticky="nsew")
            self.chart_canvas_frame.grid_rowconfigure(i//2, weight=1)
            self.chart_canvas_frame.grid_columnconfigure(i%2, weight=1)
            self.chart_frames.append(frame)
    
    def setup_learning_tab(self):
        """AI Öğrenme Sekmesi"""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="🤖 AI Öğrenme")
        
        # Sol panel: Feedback
        left_frame = ttk.LabelFrame(frame, text="Feedback İşlemleri", padding=10)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        ttk.Label(left_frame, text="Feedback Dosyası:").pack(anchor="w", pady=5)
        
        self.feedback_file_var = tk.StringVar()
        file_frame = ttk.Frame(left_frame)
        file_frame.pack(fill=tk.X, pady=5)
        
        file_entry = ttk.Entry(file_frame, textvariable=self.feedback_file_var, width=40)
        file_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))
        
        ttk.Button(file_frame, text="Gözat", command=self.browse_feedback_file).pack(side=tk.LEFT)
        
        ttk.Button(left_frame, text="Feedback Yükle", 
                  command=self.load_feedback).pack(pady=10)
        ttk.Button(left_frame, text="Şablon İndir", 
                  command=self.download_template).pack(pady=5)
        
        # Eğitimleri Sıfırla butonu
        ttk.Button(left_frame, text="Eğitimleri Sıfırla", 
                  command=self.reset_learning, style="Danger.TButton").pack(pady=10)
        
        # Sağ panel: İstatistikler
        right_frame = ttk.LabelFrame(frame, text="AI İstatistikleri", padding=10)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.learning_text = scrolledtext.ScrolledText(right_frame, height=20)
        self.learning_text.pack(fill=tk.BOTH, expand=True)
        
        ttk.Button(right_frame, text="İstatistikleri Yenile", 
                  command=self.refresh_learning_display).pack(pady=10)
    
    # ========== DOSYA İŞLEMLERİ ==========
    
    def browse_file(self):
        filename = filedialog.askopenfilename(
            title="8 haftalık Excel dosyası seç",
            filetypes=[("Excel files", "*.xlsx *.xls"), ("All files", "*.*")]
        )
        if filename:
            self.file_path_var.set(filename)
    
    def browse_historical_file(self):
        filename = filedialog.askopenfilename(
            title="Tarihsel veri Excel dosyası seç",
            filetypes=[("Excel files", "*.xlsx *.xls"), ("All files", "*.*")]
        )
        if filename:
            self.historical_file_var.set(filename)
    
    def load_weekly_data(self):
        """8 haftalık W formatı veriyi yükle"""
        try:
            filepath = self.file_path_var.get()
            if not filepath:
                messagebox.showwarning("Uyarı", "Lütfen bir dosya seçin!")
                return
            
            self.df = pd.read_excel(filepath)
            
            # W sütunlarını bul
            week_columns = [col for col in self.df.columns if str(col).startswith('W')]
            week_columns.sort(key=lambda x: int(x[1:]) if x[1:].isdigit() else 0)
            
            # İlk 8 W sütununu seç
            selected_week_columns = week_columns[:8]
            
            if len(selected_week_columns) < 8:
                messagebox.showerror("Hata", 
                    f"Yetersiz W sütunu: {len(selected_week_columns)} (en az W1-W8 gerekli)")
                return
            
            required_columns = [
                'Malzeme_Kodu', 'Malzeme_Aciklama', 'Tedarik_Suresi'
            ]
            
            missing_columns = [col for col in required_columns if col not in self.df.columns]
            if missing_columns:
                messagebox.showerror("Hata", 
                    f"Eksik kolonlar: {', '.join(missing_columns)}")
                return
            
            # Mal_Grubu sütunu kontrol et, yoksa oluştur
            if self.group_column not in self.df.columns:
                self.df[self.group_column] = 'GENEL'
            
            # Seçilen W sütunlarını kullan
            self.week_columns = selected_week_columns
            
            for col in self.week_columns:
                self.df[col] = pd.to_numeric(self.df[col], errors='coerce').fillna(0)
            
            self.df['Tedarik_Suresi'] = pd.to_numeric(self.df['Tedarik_Suresi'], errors='coerce').fillna(14)
            
            self.data_info_var.set(f"✅ {len(self.df)} malzeme yüklendi (W1-W8)")
            self.update_status(f"W formatı veri yüklendi: {len(self.df)} satır, {len(self.week_columns)} hafta")
            
            messagebox.showinfo("Başarılı", f"W formatı veri başarıyla yüklendi!\nKullanılan W sütunları: {', '.join(self.week_columns)}")
            
        except Exception as e:
            messagebox.showerror("Hata", f"Veri yükleme hatası: {str(e)}")

    def start_calculation(self):
        """Haftalık hesaplama başlat"""
        if self.df is None:
            messagebox.showwarning("Uyarı", "Önce 8 haftalık veri yükleyin!")
            return
        
        threading.Thread(target=self.calculate_weekly_thread, daemon=True).start()
    
    def calculate_weekly_thread(self):
        """Haftalık hesaplama thread'i"""
        try:
            self.update_status("Haftalık hesaplama başlatılıyor...")
            self.progress_var.set(0)
            self.progress_label.config(text="Hesaplanıyor...")
            
            results = []
            total_rows = len(self.df)
            
            for idx, row in self.df.iterrows():
                weekly_data = [row[col] for col in self.week_columns]
                lead_time = row['Tedarik_Suresi']
                
                # Mal grubu bilgisini al
                material_group = row.get(self.group_column, 'GENEL')
                
                # Tarihsel bilgi ile hesapla (historical_data_104=None)
                result = self.ai_system.calculate_with_historical_knowledge(
                    weekly_data_8=weekly_data,
                    lead_time_days=lead_time,
                    material_info={
                        'group': material_group,
                        'code': row['Malzeme_Kodu'],
                        'desc': row['Malzeme_Aciklama']
                    },
                    historical_data_104=None,
                    use_seasonal=self.use_seasonal_var.get()
                )
                
                result_row = {
                    'Mal_Grubu': material_group,
                    'Malzeme_Kodu': row['Malzeme_Kodu'],
                    'Malzeme_Aciklama': row['Malzeme_Aciklama'],
                    'Tedarik_Suresi': lead_time,
                    'W1': weekly_data[0],
                    'W2': weekly_data[1],
                    'W3': weekly_data[2],
                    'W4': weekly_data[3],
                    'W5': weekly_data[4],
                    'W6': weekly_data[5],
                    'W7': weekly_data[6],
                    'W8': weekly_data[7],
                    'AI_Pattern': result['pattern'],
                    'AI_SS': result['ai_ss'],
                    'Combined_Multiplier': result.get('combined_multiplier', 1.0),
                    'AI_Multiplier': result['ai_multiplier'],
                    'Seasonal_Multiplier': result.get('seasonal_multiplier', 1.0),
                    'Historical_Multiplier': result.get('historical_multiplier', 1.0),
                    'Seasonal_Multiplier': result.get('seasonal_multiplier', 1.0),                    
                    'AI_Confidence': result['ai_confidence'],
                    'CV': result['cv'],
                    'Zero_Ratio': result['zero_ratio'],
                    'Classic_SS': result['classic_ss'],
                    'Croston_SS': result['croston_ss'],
                    'Syntetos_Boylan_SS': result['syntetos_boylan_ss'],
                    'Bootstrapping_SS': result['bootstrapping_ss'],
                    'ML_SS': result['ml_ss'],
                    'Hybrid_SS': result['hybrid_ss']

                }
                results.append(result_row)
                
                progress = (idx + 1) / total_rows * 100
                self.progress_var.set(progress)
                self.progress_label.config(text=f"Hesaplanıyor: {idx+1}/{total_rows}")
            
            self.results_df = pd.DataFrame(results)
            
            self.root.after(0, self.update_results_gui)
            self.update_status(f"Haftalık hesaplama tamamlandı: {len(results)} satır")
            self.progress_label.config(text="✅ Hesaplama tamamlandı!")
            
            self.show_quick_stats()
            
        except Exception as e:
            self.update_status(f"Hata: {str(e)}")
            self.progress_label.config(text="❌ Hata oluştu!")
            messagebox.showerror("Hata", f"Hesaplama hatası: {str(e)}")
    
    def start_historical_learning(self):
        """Tarihsel öğrenme başlat"""
        filepath = self.historical_file_var.get()
        if not filepath:
            messagebox.showwarning("Uyarı", "Lütfen tarihsel veri dosyası seçin!")
            return
        
        threading.Thread(target=self.historical_learning_thread, 
                        args=(filepath,), daemon=True).start()

    def historical_learning_thread(self, filepath):
        """Tarihsel öğrenme thread'i"""
        try:
            # DEBUG: Önce mevcut durumu göster
            initial_count = len(self.ai_system.historical_learner.seasonal_multipliers)
            print(f"[DEBUG_THREAD] Başlangıç seasonal çarpan sayısı: {initial_count}")
            print(f"[DEBUG_THREAD] seasonal_multipliers type: {type(self.ai_system.historical_learner.seasonal_multipliers)}")
            
            # İlerleme callback fonksiyonu
            def progress_callback(progress, message):
                self.root.after(0, lambda: self.update_historical_progress(progress, message))
            
            progress_callback(0, "Dosya kontrol ediliyor...")
            
            if not os.path.exists(filepath):
                progress_callback(0, "❌ Dosya bulunamadı")
                self.root.after(0, lambda: messagebox.showerror("Hata", f"Dosya bulunamadı: {filepath}"))
                return
            
            # Tarihsel öğrenmeyi başlat
            print(f"[DEBUG_THREAD] learn_from_historical_file çağrılıyor...")
            success, message = self.ai_system.learn_from_historical_file(filepath, progress_callback)
            
            # DEBUG: Son durumu göster
            final_count = len(self.ai_system.historical_learner.seasonal_multipliers)
            print(f"[DEBUG_THREAD] Bitiş seasonal çarpan sayısı: {final_count}")
            print(f"[DEBUG_THREAD] Eklenen çarpan: {final_count - initial_count}")
            
            # Sonucu göster
            self.root.after(0, lambda: self.show_historical_result(success, message))
            
        except Exception as e:
            error_msg = str(e)
            print(f"[ERROR_THREAD] Tarihsel öğrenme hatası: {error_msg}")
            import traceback
            traceback.print_exc()
            self.root.after(0, lambda: self.update_historical_progress(0, f"❌ Hata: {error_msg[:50]}"))
            self.root.after(0, lambda: messagebox.showerror(
                "Hata", f"Tarihsel öğrenme hatası:\n\n{error_msg}"))

    def show_historical_result(self, success, message):
        """Tarihsel öğrenme sonucunu göster - GÜNCELLENDİ"""
        # GUI'de bilgiyi göster
        info_text = f"Tarihsel Öğrenme Sonucu:\n{'-'*40}\n"
        info_text += f"Durum: {'✅ BAŞARILI' if success else '❌ HATA'}\n"
        info_text += f"Mesaj:\n{message}\n"
        info_text += f"Tarih: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        
        # Seasonal çarpan istatistikleri
        seasonal_count = len(self.ai_system.historical_learner.seasonal_multipliers)
        info_text += f"📊 MEVSİMSEL ÇARPAN İSTATİSTİKLERİ:\n"
        info_text += f"• Toplam Çarpan Kaydı: {seasonal_count}\n"
        
        if seasonal_count > 0:
            # İlk 5 anahtarı göster
            keys = list(self.ai_system.historical_learner.seasonal_multipliers.keys())[:5]
            info_text += f"• Örnek Anahtarlar:\n"
            for key in keys:
                multipliers = self.ai_system.historical_learner.seasonal_multipliers[key]
                info_text += f"  - {key}: {len(multipliers)} çarpan\n"
        else:
            info_text += f"• ⚠️ Mevsimsel çarpan kaydı bulunamadı!\n"
        
        self.historical_info_text.delete(1.0, tk.END)
        self.historical_info_text.insert(1.0, info_text)
        
        # Mesaj kutusunu göster
        if success:
            if "Feedback eklenmedi" in message or "0 feedback" in message:
                messagebox.showwarning("Uyarı", 
                    f"✅ Öğrenme tamamlandı ama FEEDBACK EKLENMEDİ!\n\n"
                    f"{message}\n\n"
                    f"Mevsimsel çarpan sayısı: {seasonal_count}\n\n"
                    f"📋 ÇÖZÜM ÖNERİLERİ:\n"
                    f"1. En az 12 haftalık veri yükleyin (8 hafta yetersiz)\n"
                    f"2. Verilerde sıfır olmayan değerler olduğundan emin olun\n"
                    f"3. Lead Time değerlerini kontrol edin\n"
                    f"4. Excel formatını kontrol edin (W1,W2,... veya 02.06.2025)")
            else:
                messagebox.showinfo("Başarılı", 
                    f"✅ Tarihsel öğrenme tamamlandı!\n\n{message}\n\n"
                    f"Mevsimsel çarpan sayısı: {seasonal_count}")
        else:
            messagebox.showerror("Hata", 
                f"❌ Tarihsel öğrenme hatası:\n\n{message}")

    def show_seasonal_multipliers(self):
        """Mevsimsel çarpanları göster"""
        try:
            # Mevsimsel çarpanları al
            seasonal_data = self.ai_system.historical_learner.seasonal_multipliers
            
            print(f"[DEBUG] Seasonal data type: {type(seasonal_data)}")
            print(f"[DEBUG] Toplam seasonal çarpan anahtarı: {len(seasonal_data)}")
            
            if not seasonal_data or len(seasonal_data) == 0:
                messagebox.showinfo("Bilgi", 
                    "Henüz mevsimsel çarpan öğrenilmedi.\n\n"
                    "Olası sebepler:\n"
                    "1. Tarihsel öğrenme yapılmadı\n"
                    "2. Feedback sayısı 0 (AI_SS veya Actual_Need sıfır çıktı)\n"
                    "3. Veri formatı uygun değil\n\n"
                    "Lütfen tarihsel öğrenme yapın.")
                return
            
            # DataFrame oluştur
            rows = []
            for key, multipliers in seasonal_data.items():
                if multipliers and len(multipliers) > 0:
                    if "_AY" in key:
                        ay_index = key.find("_AY")
                        group = key[:ay_index]
                        remaining = key[ay_index+1:]
                        
                        parts = remaining.split('_', 1)
                        if len(parts) == 2:
                            month_str = parts[0]
                            pattern = parts[1]
                            
                            if month_str.startswith('AY') and len(month_str) > 2:
                                month_num_str = month_str[2:]
                                try:
                                    month_num = int(month_num_str)
                                    month_name = self._get_month_name(month_num)
                                    
                                    avg_multiplier = np.mean(multipliers)
                                    
                                    rows.append({
                                        'Mal_Grubu': group,
                                        'Ay_No': month_num,
                                        'Ay': month_name,
                                        'Pattern': pattern,
                                        'Çarpan_Ort': round(avg_multiplier, 3),
                                        'Örnek_Sayısı': len(multipliers),
                                        'Min_Çarpan': round(min(multipliers), 3),
                                        'Max_Çarpan': round(max(multipliers), 3),
                                        'Std': round(np.std(multipliers), 3) if len(multipliers) > 1 else 0,
                                        'Tüm_Çarpanlar': ', '.join([f"{m:.3f}" for m in multipliers])
                                    })
                                except ValueError:
                                    continue
            
            if rows:
                df = pd.DataFrame(rows)
                
                # Ay numarasına göre sırala
                df = df.sort_values(['Mal_Grubu', 'Ay_No', 'Pattern'])
                
                print(f"[DEBUG] Toplam {len(df)} mevsimsel çarpan kaydı bulundu")
                
                # GUI'de TÜM VERİLERİ göster
                self.display_matrix(df, f"Mevsimsel Çarpanlar (Toplam: {len(df)} kayıt)")
                
                # Ayrıca mesaj kutusu göster
                summary_msg = f"Mevsimsel çarpanlar bulundu!\n\n"
                summary_msg += f"Toplam kayıt: {len(df)}\n"
                summary_msg += f"Mal Grupları: {df['Mal_Grubu'].nunique()}\n"
                
                # Ay dağılımı
                month_dist = df.groupby('Ay')['Ay'].count()
                summary_msg += f"Ay Dağılımı:\n"
                for ay, count in month_dist.items():
                    summary_msg += f"  • {ay}: {count} kayıt\n"
                
                messagebox.showinfo("Başarılı", summary_msg)
            else:
                messagebox.showinfo("Bilgi", 
                    "Mevsimsel çarpan bulunamadı.\n\n"
                    "Olası sebepler:\n"
                    "1. Tarihsel öğrenmede hiç çarpan hesaplanamadı\n"
                    "2. AI_SS veya Actual_Need sıfır çıktı\n"
                    "3. Tüm çarpanlar limit dışında kaldı (0.2-3.0 aralığı)\n"
                    "4. Anahtar formatı yanlış\n\n"
                    "Lütfen konsoldaki debug mesajlarını kontrol edin.")
                    
        except Exception as e:
            error_msg = f"Mevsimsel çarpan gösterim hatası: {str(e)}"
            print(f"[ERROR] {error_msg}")
            import traceback
            traceback.print_exc()
            messagebox.showerror("Hata", error_msg)

    def _get_month_name(self, month_num):
        """Ay numarasından ay ismi getir (GUI için)"""
        months = {
            1: 'Ocak', 2: 'Şubat', 3: 'Mart', 4: 'Nisan',
            5: 'Mayıs', 6: 'Haziran', 7: 'Temmuz', 8: 'Ağustos',
            9: 'Eylül', 10: 'Ekim', 11: 'Kasım', 12: 'Aralık'
        }
        return months.get(month_num, f"Ay {month_num}")

    def update_results_gui(self):
        if self.results_df is None or self.results_df.empty:
            return
        
        # TreeView'i tamamen temizle
        self.results_tree.delete(*self.results_tree.get_children())
        
        # Sütunları tanımla
        columns = [
            'Mal_Grubu', 'Malzeme_Kodu', 'AI_Pattern', 'AI_SS', 'AI_Multiplier', 'AI_Confidence',
            'Zero_Ratio', 'Classic_SS', 'ML_SS', 'Hybrid_SS'
        ]
        
        # Sadece mevcut sütunları kullan
        available_cols = [col for col in columns if col in self.results_df.columns]
        
        # TreeView sütunlarını ayarla
        self.results_tree['columns'] = available_cols
        self.results_tree['show'] = 'headings'  # Sadece başlıkları göster
        
        # Sütun başlıklarını ayarla
        column_names = {
            'Mal_Grubu': 'Mal Grubu',
            'Malzeme_Kodu': 'Malzeme Kodu',
            'AI_Pattern': 'Pattern',
            'AI_SS': 'AI SS',
            'AI_Multiplier': 'AI Çarpan',
            'AI_Confidence': 'AI Güven',
            'Zero_Ratio': 'Zero Ratio',
            'Classic_SS': 'Classic SS',
            'ML_SS': 'ML SS',
            'Hybrid_SS': 'Hybrid SS'
        }
        
        for col in available_cols:
            display_name = column_names.get(col, col)
            self.results_tree.heading(col, text=display_name)
            
            # Sütun genişliklerini ayarla
            if col in ['AI_Multiplier', 'AI_Confidence', 'Zero_Ratio']:
                self.results_tree.column(col, width=80)
            elif col == 'AI_Pattern':
                self.results_tree.column(col, width=120)
            elif col == 'Malzeme_Kodu':
                self.results_tree.column(col, width=120)
            else:
                self.results_tree.column(col, width=100)
        
        # Verileri ekle (ilk 100 satırı göster, çok fazla satır GUI'yi yavaşlatır)
        display_df = self.results_df.head(100) if len(self.results_df) > 100 else self.results_df
        
        for i, row in display_df.iterrows():
            values = []
            for col in available_cols:
                val = row[col]
                if isinstance(val, (float, np.float64, np.float32)):
                    if col == 'AI_Multiplier':
                        values.append(f"{val:.3f}")
                    elif col in ['AI_Confidence', 'Zero_Ratio']:
                        values.append(f"{val:.3f}")
                    else:
                        values.append(f"{val:.2f}")
                else:
                    values.append(str(val))
            self.results_tree.insert("", "end", values=values)
        
        # Toplam satır sayısını göster
        if len(self.results_df) > 100:
            info_row = ["", "", f"Toplam: {len(self.results_df)}", "", "", "", "", "", "", ""]
            self.results_tree.insert("", "end", values=info_row)
    
    def show_quick_stats(self):
        if self.results_df is None:
            return
        
        stats_text = f"""📊 HESAPLAMA ÖZETİ
{'-'*40}
Toplam Malzeme: {len(self.results_df)}

GENEL ORTALAMALAR:
• AI_SS: {self.results_df['AI_SS'].mean():.2f}
• Classic_SS: {self.results_df['Classic_SS'].mean():.2f}
• ML_SS: {self.results_df['ML_SS'].mean():.2f}
• Hybrid_SS: {self.results_df['Hybrid_SS'].mean():.2f}

GENEL PATTERN DAĞILIMI:"""
        
        pattern_counts = self.results_df['AI_Pattern'].value_counts()
        for pattern, count in pattern_counts.items():
            stats_text += f"\n  • {pattern}: {count} adet"
        
        # Mal Grubu Dağılımı ve her grup için ayrıntılar
        if 'Mal_Grubu' in self.results_df.columns:
            stats_text += f"\n\n{'='*40}\nMAL GRUPLARINA GÖRE DETAYLI ANALİZ\n"
            
            # Her mal grubu için
            for group_name in self.results_df['Mal_Grubu'].unique():
                group_df = self.results_df[self.results_df['Mal_Grubu'] == group_name]
                
                stats_text += f"\n{'-'*20}\nMal Grubu: {group_name} ({len(group_df)} adet)\n"
                
                # Grup için ortalamalar
                stats_text += f"  Ortalama AI_SS: {group_df['AI_SS'].mean():.2f}\n"
                stats_text += f"  Ortalama AI_Çarpan: {group_df['AI_Multiplier'].mean():.3f}\n"
                stats_text += f"  Ortalama Classic_SS: {group_df['Classic_SS'].mean():.2f}\n"
                
                # Grup için pattern dağılımı
                group_pattern_counts = group_df['AI_Pattern'].value_counts()
                if not group_pattern_counts.empty:
                    stats_text += f"  Pattern Dağılımı:\n"
                    for pattern, count in group_pattern_counts.head(3).items():  # İlk 3 pattern
                        stats_text += f"    • {pattern}: {count} adet\n"
                
                # Grup için Zero_Ratio ortalaması
                if 'Zero_Ratio' in group_df.columns:
                    stats_text += f"  Zero_Ratio Ortalaması: {group_df['Zero_Ratio'].mean():.3f}\n"
        
        # Zero_Ratio ortalaması
        if 'Zero_Ratio' in self.results_df.columns:
            stats_text += f"\nGENEL Zero_Ratio Ortalaması: {self.results_df['Zero_Ratio'].mean():.3f}"
        
        self.stats_text.delete(1.0, tk.END)
        self.stats_text.insert(1.0, stats_text)
    
    def export_results(self):
        if self.results_df is None:
            messagebox.showwarning("Uyarı", "Önce hesaplama yapın!")
            return
        
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            default_filename = f"Emniyet_Stok_{timestamp}.xlsx"
            
            filename = filedialog.asksaveasfilename(
                title="Sonuçları kaydet",
                defaultextension=".xlsx",
                initialfile=default_filename,
                filetypes=[("Excel files", "*.xlsx"), ("All files", "*.*")]
            )
            
            if filename:
                # export_comprehensive_results metodunu çağır
                success, message = self.ai_system.export_comprehensive_results(self.results_df, filename)
                
                if success:
                    messagebox.showinfo("Başarılı", 
                        f"Sonuçlar Excel'e aktarıldı:\n{filename}")
                else:
                    messagebox.showerror("Hata", message)
                    
        except Exception as e:
            messagebox.showerror("Hata", f"Export hatası: {str(e)}\n\n{traceback.format_exc()}")
    
    # ========== GRAFİK İŞLEMLERİ ==========
    
    def create_all_charts(self):
        """Tüm grafikleri oluştur"""
        if self.results_df is None:
            messagebox.showwarning("Uyarı", "Önce hesaplama yapın!")
            return
        
        self.clear_charts()
        
        # 1. Pattern Dağılımı
        self.create_pattern_chart()
        
        # 2. Metod Karşılaştırması
        self.create_method_comparison_chart()
        
        # 3. CV vs Emniyet Stoku
        self.create_cv_vs_ss_chart()
        
        # 4. AI Güven Dağılımı
        self.create_confidence_chart()
    
    def clear_charts(self):
        """Grafikleri temizle"""
        for frame in self.chart_frames:
            for widget in frame.winfo_children():
                widget.destroy()
    
    def create_pattern_chart(self):
        """Pattern dağılım grafiği"""
        frame = self.chart_frames[0]
        
        fig = Figure(figsize=(5, 4))
        ax = fig.add_subplot(111)
        
        pattern_counts = self.results_df['AI_Pattern'].value_counts()
        colors = plt.cm.Set3(np.linspace(0, 1, len(pattern_counts)))
        
        ax.pie(pattern_counts.values, labels=pattern_counts.index,
               autopct='%1.1f%%', colors=colors, startangle=90)
        ax.set_title('Talep Pattern Dağılımı')
        
        canvas = FigureCanvasTkAgg(fig, master=frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
    def create_method_comparison_chart(self):
        """Metod karşılaştırma grafiği"""
        frame = self.chart_frames[1]
        
        fig = Figure(figsize=(5, 4))
        ax = fig.add_subplot(111)
        
        methods = ['AI_SS', 'Classic_SS', 'ML_SS', 'Hybrid_SS']
        method_means = []
        method_labels = []
        
        for method in methods:
            if method in self.results_df.columns:
                method_means.append(self.results_df[method].mean())
                method_labels.append(method)
        
        bars = ax.bar(method_labels, method_means, 
                     color=['#2E86AB', '#A23B72', '#F18F01', '#C73E1D'])
        
        ax.set_title('Emniyet Stoku Metod Karşılaştırması')
        ax.set_ylabel('Ortalama Emniyet Stoku')
        
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 5,
                   f'{height:.1f}', ha='center', va='bottom')
        
        canvas = FigureCanvasTkAgg(fig, master=frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
    def create_cv_vs_ss_chart(self):
        """CV vs Emniyet Stoku grafiği"""
        frame = self.chart_frames[2]
        
        fig = Figure(figsize=(5, 4))
        ax = fig.add_subplot(111)
        
        if 'CV' in self.results_df.columns and 'AI_SS' in self.results_df.columns:
            ax.scatter(self.results_df['CV'], self.results_df['AI_SS'], 
                      alpha=0.6, c='blue', s=50)
            ax.set_xlabel('Değişim Katsayısı (CV)')
            ax.set_ylabel('AI Emniyet Stoku')
            ax.set_title('CV vs Emniyet Stoku İlişkisi')
            ax.grid(True, alpha=0.3)
        
        canvas = FigureCanvasTkAgg(fig, master=frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
    def create_confidence_chart(self):
        """AI Güven Dağılımı grafiği"""
        frame = self.chart_frames[3]
        
        fig = Figure(figsize=(5, 4))
        ax = fig.add_subplot(111)
        
        if 'AI_Confidence' in self.results_df.columns:
            bins = [0, 0.3, 0.5, 0.7, 0.9, 1.0]
            labels = ['Çok Düşük', 'Düşük', 'Orta', 'Yüksek', 'Çok Yüksek']
            
            confidence_categories = pd.cut(self.results_df['AI_Confidence'], 
                                          bins=bins, labels=labels)
            category_counts = confidence_categories.value_counts().sort_index()
            
            bars = ax.bar(category_counts.index, category_counts.values, 
                         color=['#ff6b6b', '#ffa726', '#ffee58', '#66bb6a', '#43a047'])
            
            ax.set_title('AI Güven Seviyesi Dağılımı')
            ax.set_ylabel('Malzeme Sayısı')
            
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                       f'{int(height)}', ha='center', va='bottom')
        
        canvas = FigureCanvasTkAgg(fig, master=frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
    # ========== FEEDBACK İŞLEMLERİ ==========
    
    def browse_feedback_file(self):
        filename = filedialog.askopenfilename(
            title="Feedback Excel dosyası seç",
            filetypes=[("Excel files", "*.xlsx *.xls"), ("All files", "*.*")]
        )
        if filename:
            self.feedback_file_var.set(filename)
    
    def load_feedback(self):
        try:
            filepath = self.feedback_file_var.get()
            if not filepath:
                messagebox.showwarning("Uyarı", "Lütfen bir feedback dosyası seçin!")
                return
            
            success, message = self.ai_system.learn_from_excel_feedback(filepath)
            
            if success:
                self.refresh_learning_display()
                messagebox.showinfo("Başarılı", 
                    f"✅ Feedback başarıyla yüklendi!\n\n{message}\n\n"
                    f"AI çarpanları güncellendi. Değişiklikleri görmek için "
                    f"lütfen tekrar 'Hesapla' butonuna tıklayın.")
            else:
                messagebox.showerror("Hata", f"❌ Feedback yükleme hatası:\n{message}")
            
        except Exception as e:
            messagebox.showerror("Hata", f"Feedback yükleme hatası: {str(e)}")
    
    def download_template(self):
        try:
            if self.results_df is None:
                messagebox.showwarning("Uyarı", "Önce hesaplama yapın!")
                return
            
            template_df = self.ai_system.create_feedback_template(self.results_df)
            
            timestamp = datetime.now().strftime("%Y%m%d")
            default_filename = f"Feedback_Sablonu_{timestamp}.xlsx"
            
            filename = filedialog.asksaveasfilename(
                title="Şablonu kaydet",
                defaultextension=".xlsx",
                initialfile=default_filename,
                filetypes=[("Excel files", "*.xlsx"), ("All files", "*.*")]
            )
            
            if filename:
                template_df.to_excel(filename, index=False)
                messagebox.showinfo("Başarılı", 
                    f"Şablon kaydedildi:\n{filename}")
                
        except Exception as e:
            messagebox.showerror("Hata", f"Şablon oluşturma hatası: {str(e)}")
    
    def reset_learning(self):
        """Eğitimleri sıfırla"""
        if messagebox.askyesno("Onay", 
            "Tüm AI eğitim verilerini sıfırlamak istiyor musunuz?\n"
            "Bu işlem tüm feedback geçmişini ve öğrenilmiş çarpanları silecektir.\n"
            "Bu işlem geri alınamaz!"):
            
            success = self.ai_system.reset_ai_learning()
            
            if success:
                self.refresh_learning_display()
                messagebox.showinfo("Başarılı", "AI eğitim verileri sıfırlandı!")
            else:
                messagebox.showerror("Hata", "Eğitimler sıfırlanamadı!")
    
    def refresh_learning_display(self):
        """AI öğrenme istatistiklerini göster"""
        try:
            stats = self.ai_system.get_learning_stats()
            
            text = "🤖 AI ÖĞRENME İSTATİSTİKLERİ\n"
            text += "=" * 40 + "\n\n"
            
            text += f"Toplam Feedback Sayısı: {stats['learning_stats']['total_feedbacks']}\n"
            text += f"Toplam Hesaplama: {stats['system_stats']['total_calculations']}\n"
            text += f"Öğrenme Oranı: {stats['learning_stats']['learning_rate']}\n\n"
            
            text += "📊 MAL GRUPLARI VE PATTERN ÇARPANLARI\n"
            text += "-" * 40 + "\n"
            
            # Pattern çarpanlarını göster
            pattern_multipliers = stats.get('pattern_multipliers', {})
            
            for material_group, patterns in pattern_multipliers.items():
                if not isinstance(patterns, dict):
                    continue
                    
                text += f"\n{'-'*20}\nMal Grubu: {material_group}\n"
                
                # Feedback sayısını bul
                group_feedbacks = 0
                if 'group_stats' in stats.get('learning_stats', {}):
                    if material_group in stats['learning_stats']['group_stats']:
                        group_feedbacks = stats['learning_stats']['group_stats'][material_group].get('total_feedbacks', 0)
                
                text += f"Toplam Feedback: {group_feedbacks}\n"
                
                # Her pattern için çarpanları göster
                for pattern, multiplier in patterns.items():
                    if not isinstance(multiplier, (int, float)):
                        continue
                        
                    confidence = stats.get('pattern_confidences', {}).get(material_group, {}).get(pattern, 0.1)
                    text += f"\n  {pattern}:\n"
                    text += f"    • Çarpan: {multiplier:.3f}\n"
                    text += f"    • Güven: {confidence*100:.1f}%\n"
            
            self.learning_text.delete(1.0, tk.END)
            self.learning_text.insert(1.0, text)
            
        except Exception as e:
            error_msg = f"Hata oluştu: {str(e)}\n\n"
            self.learning_text.delete(1.0, tk.END)
            self.learning_text.insert(1.0, error_msg)

    def update_status(self, message):
        """Durum güncelle"""
        self.status_var.set(f"{datetime.now().strftime('%H:%M:%S')} - {message}")

    # ========== MATRİS İŞLEMLERİ ==========
    
    def setup_matrix_tab(self):
        """Matris görüntüleme sekmesi"""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="📋 Matrisler")
        
        # Ana frame
        main_frame = ttk.Frame(frame)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Sol panel: Kontroller
        left_frame = ttk.LabelFrame(main_frame, text="Matris Kontrolleri", padding=10)
        left_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 5))
        
        # Butonlar
        ttk.Label(left_frame, text="Hesaplama Matrisleri:", font=('Arial', 10, 'bold')).pack(anchor="w", pady=(0, 5))
        
        ttk.Button(left_frame, text="Mal Grubu-Pattern Matrisi", 
                command=self.show_group_pattern_matrix, width=25).pack(pady=5)
        
        ttk.Button(left_frame, text="İstatistik Matrisi", 
                command=self.show_statistics_matrix, width=25).pack(pady=5)
        
        ttk.Button(left_frame, text="Pattern Detay Matrisi", 
                command=self.show_pattern_detail_matrix, width=25).pack(pady=5)
        
        ttk.Label(left_frame, text="AI Öğrenme Matrisleri:", font=('Arial', 10, 'bold')).pack(anchor="w", pady=(10, 5))
        
        ttk.Button(left_frame, text="AI Çarpan Matrisi", 
                command=self.show_multiplier_matrix, width=25).pack(pady=5)
        
        # Sağ panel: Matris görünümü
        right_frame = ttk.LabelFrame(main_frame, text="Matris Görünümü", padding=10)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # Treeview for matrix
        self.matrix_tree = ttk.Treeview(right_frame, height=20)
        
        # Scrollbars
        vsb = ttk.Scrollbar(right_frame, orient="vertical", command=self.matrix_tree.yview)
        hsb = ttk.Scrollbar(right_frame, orient="horizontal", command=self.matrix_tree.xview)
        self.matrix_tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        
        self.matrix_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        hsb.pack(side=tk.BOTTOM, fill=tk.X)
        
        # Matris bilgisi
        info_frame = ttk.Frame(right_frame)
        info_frame.pack(side=tk.BOTTOM, fill=tk.X, pady=(5, 0))
        
        self.matrix_info = tk.StringVar(value="Matris görüntülemek için bir butona tıklayın")
        info_label = ttk.Label(info_frame, textvariable=self.matrix_info, relief=tk.SUNKEN, anchor=tk.W)
        info_label.pack(fill=tk.X, ipady=5)
        
        # Export butonu
        ttk.Button(left_frame, text="Tüm Matrisleri Excel'e Aktar", 
                command=self.export_matrices, width=25).pack(pady=20)

    def show_group_pattern_matrix(self):
        """Mal Grubu - Pattern matrisini göster"""
        if self.results_df is None:
            messagebox.showwarning("Uyarı", "Önce hesaplama yapın!")
            return
        
        matrix = self.ai_system.create_group_pattern_matrix(self.results_df)
        self.display_matrix(matrix, "Mal Grubu - Pattern Dağılım Matrisi")

    def show_statistics_matrix(self):
        """İstatistik matrisini göster"""
        if self.results_df is None:
            messagebox.showwarning("Uyarı", "Önce hesaplama yapın!")
            return
        
        matrix = self.ai_system.create_group_statistics_matrix(self.results_df)
        self.display_matrix(matrix, "Mal Grubu İstatistik Matrisi")

    def show_multiplier_matrix(self):
        """AI çarpan matrisini göster"""
        matrix = self.ai_system.create_group_multiplier_matrix()
        if matrix.empty:
            messagebox.showinfo("Bilgi", "AI çarpan matrisi boş. Önce feedback yükleyin.")
            return
        
        self.display_matrix(matrix, "AI Çarpan Matrisi")

    def show_pattern_detail_matrix(self):
        """Pattern detay matrisini göster"""
        if self.results_df is None:
            messagebox.showwarning("Uyarı", "Önce hesaplama yapın!")
            return
        
        matrix = self.ai_system.create_pattern_detail_matrix(self.results_df)
        self.display_matrix(matrix, "Pattern Detay Matrisi")

    def display_matrix(self, matrix, title):
        """Matrisi TreeView'da göster - TÜM SATIRLARI GÖSTER"""
        # TreeView'i tamamen temizle
        self.matrix_tree.delete(*self.matrix_tree.get_children())
        
        # Mevcut sütunları temizle
        for col in self.matrix_tree['columns']:
            self.matrix_tree.heading(col, text='')
        
        self.matrix_tree['columns'] = []
        
        if isinstance(matrix, pd.DataFrame) and not matrix.empty:
            # Başlığı güncelle
            self.matrix_info.set(f"{title} - {len(matrix)} satır, {len(matrix.columns)} sütun")
            
            # Tüm sütunları al
            columns = list(matrix.columns)
            
            # TreeView sütunlarını ayarla
            self.matrix_tree['columns'] = columns
            self.matrix_tree['show'] = 'headings'
            
            # Sütun başlıklarını ayarla
            for col in columns:
                self.matrix_tree.heading(col, text=str(col))
                # Sütun genişliklerini ayarla
                if col in ['Mal_Grubu', 'Pattern', 'Tüm_Çarpanlar']:
                    self.matrix_tree.column(col, width=150)
                elif col in ['Ay', 'Çarpan_Ort', 'Min_Çarpan', 'Max_Çarpan']:
                    self.matrix_tree.column(col, width=100)
                else:
                    self.matrix_tree.column(col, width=80)
            
            # TÜM satırları ekle
            for idx, row in matrix.iterrows():
                values = []
                for col in columns:
                    val = row[col]
                    if isinstance(val, (float, np.float64, np.float32)):
                        if pd.isna(val):
                            values.append('')
                        else:
                            values.append(f"{val:.3f}" if col in ['Çarpan_Ort', 'Min_Çarpan', 'Max_Çarpan', 'Std'] else str(val))
                    else:
                        values.append(str(val))
                
                self.matrix_tree.insert("", "end", values=values)
            
            print(f"[DEBUG] {len(matrix)} satır TreeView'a eklendi")
            
        else:
            self.matrix_info.set(f"{title} - Boş veri")

    def export_matrices(self):
        """Matrisleri Excel'e aktar"""
        if self.results_df is None:
            messagebox.showwarning("Uyarı", "Önce hesaplama yapın!")
            return
        
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            default_filename = f"Emniyet_Stok_Matrisler_{timestamp}.xlsx"
            
            filename = filedialog.asksaveasfilename(
                title="Matrisleri kaydet",
                defaultextension=".xlsx",
                initialfile=default_filename,
                filetypes=[("Excel files", "*.xlsx"), ("All files", "*.*")]
            )
            
            if filename:
                with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                    # 1. Mal Grubu - Pattern Matrisi
                    pattern_matrix = self.ai_system.create_group_pattern_matrix(self.results_df)
                    if not pattern_matrix.empty:
                        pattern_matrix.to_excel(writer, sheet_name='Pattern_Matrisi')
                    
                    # 2. İstatistik Matrisi
                    stats_matrix = self.ai_system.create_group_statistics_matrix(self.results_df)
                    if not stats_matrix.empty:
                        stats_matrix.to_excel(writer, sheet_name='İstatistik_Matrisi', index=False)
                    
                    # 3. AI Çarpan Matrisi
                    multiplier_matrix = self.ai_system.create_group_multiplier_matrix()
                    if not multiplier_matrix.empty:
                        multiplier_matrix.to_excel(writer, sheet_name='AI_Çarpan_Matrisi')
                    
                    # 4. Pattern Detay Matrisi
                    pattern_detail = self.ai_system.create_pattern_detail_matrix(self.results_df)
                    if not pattern_detail.empty:
                        pattern_detail.to_excel(writer, sheet_name='Pattern_Detay', index=False)
                    
                    # 5. Mal Grubu özeti
                    group_summary = self.ai_system.create_group_summary(self.results_df)
                    if not group_summary.empty:
                        group_summary.to_excel(writer, sheet_name='Mal_Grubu_Özet', index=False)
                
                messagebox.showinfo("Başarılı", f"Matrisler Excel'e aktarıldı:\n{filename}")
                
        except Exception as e:
            messagebox.showerror("Hata", f"Matris export hatası: {str(e)}")

    def setup_historical_tab(self):
        """Tarihsel öğrenme sekmesi - DEBUG BUTONSUZ"""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="📚 Tarihsel Öğrenme")
        
        # Ana panel
        main_frame = ttk.Frame(frame)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Sol panel: Veri yükleme
        left_frame = ttk.LabelFrame(main_frame, text="Tarihsel Veri Yükleme", padding=15)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))
        
        ttk.Label(left_frame, text="Tarihsel Veri Dosyası:", 
                font=('Arial', 10, 'bold')).pack(anchor="w", pady=(0, 10))
        
        # Dosya seçimi
        file_frame = ttk.Frame(left_frame)
        file_frame.pack(fill=tk.X, pady=10)
        
        self.historical_file_var = tk.StringVar()
        file_entry = ttk.Entry(file_frame, textvariable=self.historical_file_var, width=50)
        file_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))
        
        ttk.Button(file_frame, text="Gözat", command=self.browse_historical_file).pack(side=tk.LEFT)
        
        # İlerleme çubuğu bölümü - GÜNCELLENMİŞ
        progress_frame = ttk.LabelFrame(left_frame, text="İlerleme Durumu", padding=10)
        progress_frame.pack(fill=tk.X, pady=(20, 10), ipady=5)
        
        # İlerleme çubuğu
        self.historical_progress_var = tk.DoubleVar(value=0)
        self.historical_progress_bar = ttk.Progressbar(
            progress_frame, 
            variable=self.historical_progress_var,
            length=400,
            mode='determinate',
            style="blue.Horizontal.TProgressbar"
        )
        self.historical_progress_bar.pack(fill=tk.X, expand=True, padx=10, pady=(5, 5))
        
        # İlerleme etiketi
        self.historical_progress_label = ttk.Label(
            progress_frame, 
            text="Hazır", 
            font=('Arial', 9)
        )
        self.historical_progress_label.pack(fill=tk.X, padx=10, pady=(0, 5))
        
        # Butonlar
        button_frame = ttk.Frame(left_frame)
        button_frame.pack(fill=tk.X, pady=(20, 10))
        
        ttk.Button(button_frame, text="Tarihsel Veriden Öğren", 
                command=self.start_historical_learning,                 
                width=25).pack(side=tk.LEFT, padx=(0, 10))
        
        ttk.Button(button_frame, text="Mevsimsel Çarpanları Görüntüle", 
                command=self.show_seasonal_multipliers,
                width=25).pack(side=tk.LEFT)
               
               
        # Sağ panel: Bilgi
        right_frame = ttk.LabelFrame(main_frame, text="Tarihsel Öğrenme Bilgileri", padding=15)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(5, 0))
        
        self.historical_info_text = scrolledtext.ScrolledText(right_frame, height=20, wrap=tk.WORD)
        self.historical_info_text.pack(fill=tk.BOTH, expand=True)
        
        # Başlangıç mesajı
        welcome_text = """📚 TARİHSEL VERİDEN ÖĞRENME SİSTEMİ (W FORMATI)

Bu bölümde, geçmiş talep verilerinden otomatik olarak öğrenme yapabilirsiniz.

📋 NASIL ÇALIŞIR?
1. Bir Excel dosyası seçin (W1, W2, ... Wn formatında)
2. "Tarihsel Veriden Öğren" butonuna tıklayın
3. Sistem otomatik olarak:
   • Talep pattern'lerini analiz eder
   • Mevsimsel çarpanları hesaplar
   • AI modelini geliştirir

✅ GEREKSİNİMLER:
• Excel dosyasında W1, W2, W3, ... sütunları olmalı
• En az 12 haftalık veri (W1-W12)
• Mal_Grubu, Malzeme_Kodu, Tedarik_Suresi sütunları

📊 ÇIKTILAR:
• Pattern bazlı çarpanlar
• Mevsimsel çarpanlar (W numarasına göre ay)
• Gelişmiş AI modeli

💡 İPUCU: 
• W1 yılın ilk haftası kabul edilir
• Hafta numarasına göre ay otomatik hesaplanır
• Daha fazla veri = daha iyi öğrenme"""
        
        self.historical_info_text.insert(1.0, welcome_text)

def main():
    """Ana fonksiyon"""
    try:
        root = tk.Tk()
        
        # Stiller
        style = ttk.Style()
        style.configure("Accent.TButton", foreground="white", background="#28a745")
        style.configure("Danger.TButton", foreground="white", background="#dc3545")
        style.configure("blue.Horizontal.TProgressbar", 
                       background='#007bff',  # Mavi renk
                       troughcolor='#e0e0e0',
                       bordercolor='#c0c0c0',
                       lightcolor='#66b3ff',
                       darkcolor='#0056b3')
        
        app = EnhancedGUI(root)
        root.mainloop()
    except Exception as e:
        print(f"Program hatası: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
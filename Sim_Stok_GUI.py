# Sim_Stok_GUI.py - GUI sınıfı
import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
import threading
from datetime import datetime
import json

import numpy as np
import time


from Sim_Stok_Core import AIInventorySimulator

from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

import pandas as pd

from scipy import stats
from scipy.optimize import minimize, differential_evolution
from scipy.linalg import cholesky
import warnings
warnings.filterwarnings('ignore')
import xlsxwriter

from collections import defaultdict
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import matplotlib
matplotlib.use('Agg')  # GUI olmadan çalışabilmesi için
from PIL import Image, ImageTk  # Resim işleme için
import seaborn as sns

# Zaman serisi için (statsmodels yoksa, basit versiyonları kullanacağız)
try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.stattools import acf, pacf
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False
    print("statsmodels kütüphanesi yüklü değil. Basit tahmin yöntemleri kullanılacak.")

# HMM için (hmmlearn yoksa, basit rejim modeli kullanacağız)
try:
    from hmmlearn import hmm
    HMMLEARN_AVAILABLE = True
except ImportError:
    HMMLEARN_AVAILABLE = False
    print("hmmlearn kütüphanesi yüklü değil. Basit rejim modeli kullanılacak.")

# Em_Stok.py'den AI sistemini import ediyoruz (aynı dizinde olduğunu varsayıyoruz)
try:
    from Em_Stok import ComprehensiveAIEmniyetStoku
except ImportError:
    # Eğer Em_Stok.py mevcut değilse, basit bir stub oluştur
    print("Em_Stok.py bulunamadı. Basit bir AI sistemi kullanılacak.")
    # Basit stub sınıfı (gerekirse)
    class ComprehensiveAIEmniyetStoku:
        def __init__(self):
            pass

class SimulationGUI:
    """Simülasyon GUI Sınıfı"""
    
    def __init__(self, root):

        self.verbose2 = False

        self.root = root
        self.root.title("AI Stok Simülasyon ve Optimizasyon Sistemi")
        self.root.geometry("1400x900")

        # --- GLOBAL STATUS / PROGRESS BAR (tek, her yerde) ---
        self.global_progress_var = tk.DoubleVar(value=0.0)
        self.global_progress_label_var = tk.StringVar(value="Hazır")

        self.status_frame = ttk.Frame(self.root)
        self.status_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=8, pady=6)

        ttk.Label(self.status_frame, textvariable=self.global_progress_label_var)\
            .pack(side=tk.TOP, anchor="w")

        self.global_progress = ttk.Progressbar(
            self.status_frame,
            variable=self.global_progress_var,
            maximum=100.0,
            mode="determinate"
        )

        self.global_progress.pack(side=tk.TOP, fill=tk.X)

        self._last_apply_backup = None
        self._last_apply_summary = None
        
        ai_system_path = self._find_ai_system()
        self.simulator = AIInventorySimulator(ai_system_path)
        self.learning_history = []
        
        self.setup_gui()
        self.update_status("Sistem hazır")
        self.check_reminders()

    def _set_status(self, msg: str, pct: float | None = None):
        def _ui():
            try:
                # sol alt yazı (status_var)
                if hasattr(self, "status_var") and self.status_var is not None:
                    self.status_var.set(msg)

                # global label
                if hasattr(self, "global_progress_label_var"):
                    self.global_progress_label_var.set(msg)

                # global progress
                if pct is not None and hasattr(self, "global_progress_var"):
                    self.global_progress_var.set(float(pct))

                self.root.update_idletasks()
            except:
                pass
        self.root.after(0, _ui)

    def _ui_askyesno(self, title: str, message: str) -> bool:
        """Thread'den güvenli askyesno (UI thread'de çalışır)."""
        result = {"val": False}
        done = threading.Event()

        def _ui():
            try:
                import tkinter.messagebox as messagebox
                result["val"] = bool(messagebox.askyesno(title, message))
            except:
                result["val"] = False
            finally:
                done.set()

        self.root.after(0, _ui)
        done.wait()
        return result["val"]

    def _ui_show(self, kind: str, title: str, message: str):
        """Thread'den güvenli messagebox (UI thread'de çalışır)."""
        done = threading.Event()

        def _ui():
            try:
                import tkinter.messagebox as messagebox
                if kind == "info":
                    messagebox.showinfo(title, message)
                elif kind == "warning":
                    messagebox.showwarning(title, message)
                else:
                    messagebox.showerror(title, message)
            finally:
                done.set()

        self.root.after(0, _ui)
        done.wait()

    def _find_ai_system(self):
        """AI sistem dosyasını bul"""
        possible_paths = [
            "Em_Stok.py",
            os.path.join(os.path.dirname(__file__), "Em_Stok.py"),
            os.path.join(os.getcwd(), "Em_Stok.py")
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                print(f"✅ AI sistemi bulundu: {path}")
                return path
        
        print("⚠️ AI sistemi bulunamadı, varsayılan sistem kullanılacak")
        return None

    def setup_gui(self):
        """GUI'yi kur"""
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.setup_data_tab()
        self.setup_simulation_tab()
        self.setup_visualization_tab()
        self.setup_analysis_tab()
        self.setup_settings_tab()
        
        self.status_var = tk.StringVar(value="Sistem hazır")
        status_bar = ttk.Label(self.root, textvariable=self.status_var, 
                             relief=tk.SUNKEN, anchor=tk.W)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)
    
    def check_reminders(self):
        """Hatırlatmaları kontrol et"""
        try:
            reminder_file = "stok_kontrol_hatirlatmalari.json"
            
            if not os.path.exists(reminder_file):
                return
            
            with open(reminder_file, 'r', encoding='utf-8') as f:
                reminders = json.load(f)
            
            today = datetime.now().date()
            due_reminders = []
            
            for reminder in reminders:
                if reminder.get('status') == 'pending':
                    check_date = datetime.strptime(reminder['check_date'], '%Y-%m-%d').date()
                    if check_date <= today:
                        due_reminders.append(reminder)
            
            if due_reminders:
                reminder_text = "⏰ BEKLİYEN HATIRLATMALAR:\n\n"
                for reminder in due_reminders[:5]:  # İlk 5'ini göster
                    reminder_text += f"• {reminder['material_code']} - {reminder['check_date']}\n"
                
                if len(due_reminders) > 5:
                    reminder_text += f"• ... ve {len(due_reminders) - 5} hatırlatma daha\n"
                
                reminder_text += "\nKontrol etmek için Simülasyon sekmesine gidin."
                
                messagebox.showwarning("Hatırlatmalar", reminder_text)
                
        except Exception as e:
            print(f"Hatırlatma kontrol hatası: {e}")

    def save_pattern_multipliers_gui(self):
        """Pattern çarpanlarını kaydet GUI"""
        filename = filedialog.asksaveasfilename(
            title="Pattern çarpanlarını kaydet",
            defaultextension=".json",
            initialfile=f"pattern_multipliers_{datetime.now().strftime('%Y%m%d')}.json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        
        if filename:
            success = self.save_pattern_multipliers(filename)
            if success:
                messagebox.showinfo("Başarılı", f"Pattern çarpanları kaydedildi:\n{filename}")
            else:
                messagebox.showerror("Hata", "Pattern çarpanları kaydedilemedi!")

    def load_pattern_multipliers_gui(self):
        """Pattern çarpanlarını yükle GUI"""
        filename = filedialog.askopenfilename(
            title="Pattern çarpanlarını yükle",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        
        if filename:
            success = self.load_pattern_multipliers(filename)
            if success:
                messagebox.showinfo("Başarılı", f"Pattern çarpanları yüklendi:\n{filename}")
            else:
                messagebox.showerror("Hata", "Pattern çarpanları yüklenemedi!")

    def save_pattern_multipliers(self, filename='simulation_pattern_multipliers.json'):
        """Pattern çarpanlarını kaydet"""
        try:
            # AI sisteminden pattern çarpanlarını al
            pattern_multipliers = {}
            
            # 1. learning_system varsa
            if hasattr(self.simulator.ai_system, 'learning_system'):
                pattern_multipliers = self.simulator.ai_system.learning_system.pattern_multipliers
            # 2. direkt pattern_multipliers varsa
            elif hasattr(self.simulator.ai_system, 'pattern_multipliers'):
                pattern_multipliers = self.simulator.ai_system.pattern_multipliers
            # 3. simulation_learner'dan al
            elif hasattr(self.simulator, 'simulation_learner'):
                if hasattr(self.simulator.simulation_learner.base_learning_system, 'pattern_multipliers'):
                    pattern_multipliers = self.simulator.simulation_learner.base_learning_system.pattern_multipliers
            
            if pattern_multipliers:
                with open(filename, 'w', encoding='utf-8') as f:
                    json.dump(pattern_multipliers, f, indent=2, ensure_ascii=False)
                print(f"✅ Pattern çarpanları kaydedildi: {filename}")
                return True
            else:
                print("⚠️ Kaydedilecek pattern çarpanı bulunamadı")
                return False
                
        except Exception as e:
            print(f"❌ Pattern çarpanları kaydetme hatası: {e}")
            return False

    def load_pattern_multipliers(self, filename='simulation_pattern_multipliers.json'):
        """Pattern çarpanlarını yükle"""
        try:
            if not os.path.exists(filename):
                print(f"❌ Dosya bulunamadı: {filename}")
                return False
            
            with open(filename, 'r', encoding='utf-8') as f:
                loaded_data = json.load(f)
            
            # Hangi sisteme yükleyeceğimizi belirle
            if hasattr(self.simulator.ai_system, 'learning_system'):
                self.simulator.ai_system.learning_system.pattern_multipliers.update(loaded_data)
                print(f"✅ Pattern çarpanları learning_system'e yüklendi")
            elif hasattr(self.simulator.ai_system, 'pattern_multipliers'):
                self.simulator.ai_system.pattern_multipliers.update(loaded_data)
                print(f"✅ Pattern çarpanları ai_system'e yüklendi")
            
            # simulation_learner'a da yükle
            if hasattr(self.simulator, 'simulation_learner'):
                if hasattr(self.simulator.simulation_learner.base_learning_system, 'pattern_multipliers'):
                    self.simulator.simulation_learner.base_learning_system.pattern_multipliers.update(loaded_data)
                    print(f"✅ Pattern çarpanları simulation_learner'a yüklendi")
            
            print(f"✅ Pattern çarpanları yüklendi: {filename}")
            return True
            
        except Exception as e:
            print(f"❌ Pattern çarpanları yükleme hatası: {e}")
            return False

    def show_user_recommendations(self, material_code, simulation_result):
        """Kullanıcıya önerileri göster"""
        dialog = tk.Toplevel(self.root)
        dialog.title(f"Öneriler: {material_code}")
        dialog.geometry("800x600")
        
        # Başlık
        title_label = ttk.Label(dialog, text="🎯 STOK OPTİMİZASYON ÖNERİLERİ", 
                            font=('Arial', 14, 'bold'))
        title_label.pack(pady=10)
        
        # Malzeme bilgisi
        info_frame = ttk.LabelFrame(dialog, text="Malzeme Bilgisi", padding=10)
        info_frame.pack(fill=tk.X, padx=20, pady=5)
        
        material_info = simulation_result['material_info']
        ai_analysis = simulation_result['ai_analysis']
        sim_results = simulation_result['simulation_results']
        
        ttk.Label(info_frame, text=f"Kod: {material_code}").pack(anchor="w")
        ttk.Label(info_frame, text=f"Açıklama: {material_info['description']}").pack(anchor="w")
        ttk.Label(info_frame, text=f"Grup: {material_info['group']}").pack(anchor="w")
        
        # Mevcut Durum
        current_frame = ttk.LabelFrame(dialog, text="📊 MEVCUT DURUM", padding=10)
        current_frame.pack(fill=tk.X, padx=20, pady=5)
        
        # Tablo oluştur
        tree = ttk.Treeview(current_frame, columns=('Parametre', 'Mevcut', 'Sorun'), height=6)
        tree.heading('#0', text='#')
        tree.heading('Parametre', text='Parametre')
        tree.heading('Mevcut', text='Mevcut')
        tree.heading('Sorun', text='Sorun')
        
        tree.column('#0', width=30)
        tree.column('Parametre', width=150)
        tree.column('Mevcut', width=100)
        tree.column('Sorun', width=200)
        
        # Verileri ekle
        data = [
            ('1', 'Başlangıç Stok', f"{material_info['initial_stock']}", 
            f"ROP'un %{material_info['initial_stock']/simulation_result.get('optimized_params', {}).get('optimal_rop', 1)*100:.0f}'i"),
            ('2', 'EOQ', f"{material_info['eoq']}", 
            f"Gerekenin %{material_info['eoq']/simulation_result.get('optimized_params', {}).get('optimal_eoq', 1)*100:.0f}'i"),
            ('3', 'Servis Seviyesi', f"%{sim_results.get('service_level_actual', 0)*100:.1f}", 
            f"Hedef %95'ten %{(0.95-sim_results.get('service_level_actual', 0))*100:.1f} eksik"),
            ('4', 'Tail Risk', f"{simulation_result.get('tail_risk', 0):.2f}", 
            "Çok yüksek (>0.7 kritik)"),
            ('5', 'Stok Tükenme', f"%{np.mean(sim_results.get('stockout_probability', [0]))*100:.1f}", 
            f"Hedef %5'ten yüksek"),
            ('6', 'CVaR (95%)', f"{sim_results.get('cvar_95', 0):.0f}", 
            "Çok yüksek açık riski")
        ]
        
        for item in data:
            tree.insert('', 'end', text=item[0], values=(item[1], item[2], item[3]))
        
        tree.pack(fill=tk.BOTH, expand=True)
        
        # Öneriler
        rec_frame = ttk.LabelFrame(dialog, text="🚀 ACİL ÖNERİLER", padding=10)
        rec_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=5)
        
        recommendations = [
            "1. BAŞLANGIÇ STOK ARTIRIMI: 427 → 2313 birim (+1886)",
            "2. EOQ YÜKSELTME: 200 → 4163 birim (+3963)",
            "3. SAFETY STOCK ARTIRIMI: 498 → 2135 birim (+1637)",
            "4. İLK SİPARİŞ: Hemen 4163 birim sipariş ver",
            "5. İZLEME: İlk 4 hafta stok seviyesini günlük takip et"
        ]
        
        for rec in recommendations:
            ttk.Label(rec_frame, text=rec, font=('Arial', 10)).pack(anchor="w", pady=2)
        
        # Butonlar
        button_frame = ttk.Frame(dialog)
        button_frame.pack(fill=tk.X, padx=20, pady=10)

        range_label = ttk.Label(
            button_frame,
            text="Pay Değişim Aralığı: 2% – 15%",
            foreground="#1f4e79",
            font=("Segoe UI", 9, "bold")
        )
        range_label.pack(side=tk.RIGHT, padx=10)
        
        ttk.Button(button_frame, text="Önerileri Excel'e Aktar", 
                command=lambda: self.export_recommendations(material_code, simulation_result)).pack(side=tk.LEFT, padx=5)
        
        ttk.Button(button_frame, text="1 Ay Sonra Tekrar Kontrol Et", 
                command=lambda: self.schedule_next_check(material_code)).pack(side=tk.LEFT, padx=5)
        
        ttk.Button(button_frame, text="Tamam", 
                command=dialog.destroy).pack(side=tk.RIGHT, padx=5)
    
    def export_recommendations(self, material_code, simulation_result):
        """Önerileri Excel'e aktar"""
        filename = filedialog.asksaveasfilename(
            defaultextension=".xlsx",
            initialfile=f"oneri_{material_code}_{datetime.now().strftime('%Y%m%d')}.xlsx",
            filetypes=[("Excel files", "*.xlsx"), ("All files", "*.*")]
        )
        
        if not filename:
            return
        
        try:
            
            
            # Verileri hazırla
            material = simulation_result['material_info']
            optimized = simulation_result.get('optimized_params', {})
            sim = simulation_result['simulation_results']
            
            data = {
                'Parametre': [
                    'Malzeme Kodu', 'Açıklama', 'Grup',
                    'Başlangıç Stok (Mevcut)', 'Başlangıç Stok (Önerilen)', 'Fark',
                    'EOQ (Mevcut)', 'EOQ (Önerilen)', 'Fark',
                    'Safety Stock (Mevcut)', 'Safety Stock (Önerilen)', 'Fark',
                    'ROP (Mevcut)', 'ROP (Önerilen)', 'Fark',
                    'Servis Seviyesi (Mevcut)', 'Servis Seviyesi (Hedef)', 'Fark',
                    'Stok Tükenme Olasılığı', 'Tail Risk', 'CVaR (95%)'
                ],
                'Değer': [
                    material_code, material['description'], material['group'],
                    material['initial_stock'], optimized.get('optimal_rop', 0), 
                    optimized.get('optimal_rop', 0) - material['initial_stock'],
                    material['eoq'], optimized.get('optimal_eoq', 0),
                    optimized.get('optimal_eoq', 0) - material['eoq'],
                    simulation_result['ai_analysis'].get('ai_ss', 0),
                    simulation_result.get('ai_learning_update', {}).get('recommended_ss', 0),
                    simulation_result.get('ai_learning_update', {}).get('recommended_ss', 0) - 
                    simulation_result['ai_analysis'].get('ai_ss', 0),
                    material['initial_stock'],  # Mevcut ROP yok
                    optimized.get('optimal_rop', 0),
                    optimized.get('optimal_rop', 0) - material['initial_stock'],
                    f"%{sim.get('service_level_actual', 0)*100:.1f}", "%95",
                    f"%{(0.95-sim.get('service_level_actual', 0))*100:.1f}",
                    f"%{np.mean(sim.get('stockout_probability', [0]))*100:.1f}",
                    f"{simulation_result.get('tail_risk', 0):.3f}",
                    f"{sim.get('cvar_95', 0):.1f}"
                ],
                'Açıklama': [
                    '', '', '',
                    'Mevcut başlangıç stoku', 'Önerilen minimum stok', 'Eksik miktar',
                    'Mevcut sipariş miktarı', 'Önerilen sipariş miktarı', 'Artış miktarı',
                    'AI önerdiği safety stock', 'Simülasyon sonrası önerilen', 'Gerekli artış',
                    'Mevcut stok (ROP yerine)', 'Reorder Point seviyesi', 'Eksiklik',
                    'Gerçekleşen servis seviyesi', 'Hedef servis seviyesi', 'Eksiklik',
                    'Stok tükenme ihtimali', 'Kuyruk riski (1.0=max)', 'Conditional Value at Risk'
                ]
            }
            
            df = pd.DataFrame(data)
            
            # Excel'e yaz
            with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                df.to_excel(writer, sheet_name='Öneriler', index=False)
                
                # Formatlama
                workbook = writer.book
                worksheet = writer.sheets['Öneriler']
                
                # Başlık formatı
                header_fmt = workbook.add_format({
                    'bold': True, 'bg_color': '#366092', 'font_color': 'white',
                    'border': 1, 'align': 'center'
                })
                
                # Veri formatı
                for col_num, value in enumerate(df.columns.values):
                    worksheet.write(0, col_num, value, header_fmt)
                
                # Genişlik ayarla
                for i, col in enumerate(df.columns):
                    column_width = max(df[col].astype(str).map(len).max(), len(col)) + 2
                    worksheet.set_column(i, i, column_width)
            
            messagebox.showinfo("Başarılı", f"Öneriler Excel'e aktarıldı:\n{filename}")
            
        except Exception as e:
            messagebox.showerror("Hata", f"Excel aktarım hatası: {str(e)}")

    def force_load_pattern_multipliers_gui(self):
                """Pattern çarpanlarını zorla yükle GUI"""
                success = self.force_load_pattern_multipliers()
                if success:
                    messagebox.showinfo("Başarılı", "Pattern çarpanları başarıyla yüklendi!")
                else:
                    messagebox.showwarning("Uyarı", "Pattern çarpanları yüklenemedi!")       

    def force_load_pattern_multipliers(self):
        """Pattern çarpanlarını Em_Stok.py'den zorla yükle - GÜNCELLENDİ"""
        try:
            print("\n" + "="*60)
            print("🔧 PATTERN ÇARPANLARI ZORLA YÜKLENİYOR")
            print("="*60)
            
            # ÖNEMLİ: Pattern çarpanlarını Em_Stok.py'den al
            try:
                from Em_Stok import ComprehensiveAIEmniyetStoku
                em_ai = ComprehensiveAIEmniyetStoku()
                
                if hasattr(em_ai, 'learning_system') and hasattr(em_ai.learning_system, 'pattern_multipliers'):
                    pattern_data = em_ai.learning_system.pattern_multipliers
                    
                    print(f"\n   📊 EM_STOK.PY'DEN ALINAN PATTERN ÇARPANLARI:")
                    print(f"   {'='*40}")
                    
                    # Tüm grupları göster
                    for group_key, group_values in pattern_data.items():
                        if isinstance(group_values, dict):
                            print(f"\n   {group_key}:")
                            for pattern_key, multiplier in group_values.items():
                                print(f"      {pattern_key}: {multiplier}")
                    
                    # 1. Simülatörün AI sistemine kopyala
                    if hasattr(self.simulator, 'ai_system'):
                        if hasattr(self.simulator.ai_system, 'learning_system'):
                            self.simulator.ai_system.learning_system.pattern_multipliers = pattern_data
                            print(f"\n   ✅ Pattern çarpanları simülatörün AI sistemine kopyalandı")
                    
                    # 2. Dosyaya kaydet
                    with open("em_stok_pattern_multipliers.json", 'w', encoding='utf-8') as f:
                        json.dump(pattern_data, f, indent=2, ensure_ascii=False)
                    
                    print(f"\n   💾 Pattern çarpanları dosyaya kaydedildi: em_stok_pattern_multipliers.json")
                    return True
                    
            except Exception as e:
                print(f"   ❌ Em_Stok yükleme hatası: {e}")
                import traceback
                traceback.print_exc()
            
            return False
            
        except Exception as e:
            print(f"   ❌ Pattern çarpanları yükleme hatası: {e}")
            import traceback
            traceback.print_exc()
            return False

    def enable_fast_mode(self):
        """Hızlı mod: Tüm gelişmiş modelleri kapat"""
        self.use_copula_var.set(False)
        self.use_regime_var.set(False)
        self.use_adaptive_ss_var.set(False)
        self.use_supplier_perf_var.set(False)
        self.use_ai_learning_var.set(False)
        self.weeks_var.set(13)
        self.sim_count_var.set(100)
        self.update_status("⚡ Hızlı mod aktif: Sadece temel simülasyon")

    def enable_detailed_mode(self):
        """Detaylı mod: Tüm gelişmiş modelleri aç"""
        self.use_copula_var.set(True)
        self.use_regime_var.set(True)
        self.use_adaptive_ss_var.set(True)
        self.use_supplier_perf_var.set(True)
        self.use_ai_learning_var.set(True)
        self.weeks_var.set(26)
        self.sim_count_var.set(500)
        self.update_status("🔍 Detaylı mod aktif: Tüm gelişmiş modeller açık")

    def setup_data_tab(self):
        """Veri yükleme sekmesi"""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="📁 Veri Yükleme")
        
        # Ana frame
        main_frame = ttk.Frame(frame, padding=20)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Sol panel: Dosya yükleme
        left_frame = ttk.LabelFrame(main_frame, text="Veri Dosyası", padding=15)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        ttk.Label(left_frame, text="Excel Dosyası:", 
                 font=('Arial', 10, 'bold')).pack(anchor="w", pady=(0, 10))
        
        # Dosya seçimi
        file_frame = ttk.Frame(left_frame)
        file_frame.pack(fill=tk.X, pady=10)
        
        self.data_file_var = tk.StringVar()
        file_entry = ttk.Entry(file_frame, textvariable=self.data_file_var, width=60)
        file_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))
        
        ttk.Button(file_frame, text="Gözat", 
                  command=self.browse_data_file).pack(side=tk.LEFT)
        
        ttk.Button(left_frame, text="Veriyi Yükle", 
                  command=self.load_data_file, width=20).pack(pady=20)
        
        # Sağ panel: Veri önizleme
        right_frame = ttk.LabelFrame(main_frame, text="Veri Önizleme", padding=15)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # Treeview for data preview
        self.data_tree = ttk.Treeview(right_frame, height=15)
        
        vsb = ttk.Scrollbar(right_frame, orient="vertical", command=self.data_tree.yview)
        hsb = ttk.Scrollbar(right_frame, orient="horizontal", command=self.data_tree.xview)
        self.data_tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        
        self.data_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        hsb.pack(side=tk.BOTTOM, fill=tk.X)
        
        # Veri bilgisi
        self.data_info_var = tk.StringVar(value="Henüz veri yüklenmedi")
        info_label = ttk.Label(left_frame, textvariable=self.data_info_var, 
                              relief=tk.SUNKEN, padding=5)
        info_label.pack(fill=tk.X, pady=20)

        ttk.Button(left_frame, text="Excel Şablonu Oluştur", 
              command=self.create_excel_template_gui, width=20).pack(pady=10)
        
    def create_excel_template_gui(self):
        """Excel şablonu oluştur GUI"""
        filename = filedialog.asksaveasfilename(
            title="Excel şablonunu kaydet",
            defaultextension=".xlsx",
            initialfile=f"stok_simulasyon_sablonu_{datetime.now().strftime('%Y%m%d')}.xlsx",
            filetypes=[("Excel files", "*.xlsx"), ("All files", "*.*")]
        )
        
        if filename:
            success = self.simulator.create_excel_template(filename)
            if success:
                messagebox.showinfo("Başarılı", 
                    f"Excel şablonu oluşturuldu!\n{filename}")
            else:
                messagebox.showerror("Hata", "Şablon oluşturulamadı!")
    
    def setup_simulation_tab(self):
        """Simülasyon sekmesi - YENİ DÜZEN"""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="⚙️ Simülasyon")
        self.simulation_tab = frame

        # Ana frame
        main_frame = ttk.Frame(frame, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Kontrol paneli - SOL TARAF (daha geniş)
        control_frame = ttk.LabelFrame(main_frame, text="Kontrol Panel", padding=15)
        control_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=False, padx=(0, 10))
        
        
        # Simülasyon parametreleri
        param_frame = ttk.LabelFrame(control_frame, text="Simülasyon Parametreleri", padding=10)
        param_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Hafta sayısı
        week_frame = ttk.Frame(param_frame)
        week_frame.pack(fill=tk.X, pady=2)
        ttk.Label(week_frame, text="Hafta:", width=8).pack(side=tk.LEFT)
        self.weeks_var = tk.IntVar(value=26)
        weeks_spin = ttk.Spinbox(week_frame, from_=4, to=104, 
                                textvariable=self.weeks_var, width=8)
        weeks_spin.pack(side=tk.LEFT, padx=5)
        
        # Simülasyon sayısı
        sim_frame = ttk.Frame(param_frame)
        sim_frame.pack(fill=tk.X, pady=2)
        ttk.Label(sim_frame, text="Simülasyon:", width=8).pack(side=tk.LEFT)
        self.sim_count_var = tk.IntVar(value=500)
        sim_spin = ttk.Spinbox(sim_frame, from_=50, to=5000, 
                            textvariable=self.sim_count_var, width=8)
        sim_spin.pack(side=tk.LEFT, padx=5)
        
        # Gelişmiş Modeller
        model_frame = ttk.LabelFrame(control_frame, text="Gelişmiş Modeller", padding=10)
        model_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.use_copula_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(model_frame, text="Copula Modeli", 
                        variable=self.use_copula_var).pack(anchor="w", pady=1)
        
        self.use_regime_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(model_frame, text="Rejim Modeli", 
                        variable=self.use_regime_var).pack(anchor="w", pady=1)
        
        self.use_adaptive_ss_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(model_frame, text="Adaptive SS", 
                        variable=self.use_adaptive_ss_var).pack(anchor="w", pady=1)
        
        self.use_supplier_perf_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(model_frame, text="Tedarikçi Perf.", 
                        variable=self.use_supplier_perf_var).pack(anchor="w", pady=1)
        
        self.use_ai_learning_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(model_frame, text="AI Öğrenme", 
                        variable=self.use_ai_learning_var).pack(anchor="w", pady=1)
        

        # Mod butonları - YATAY
        mode_frame = ttk.Frame(control_frame)
        mode_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Button(mode_frame, text="⚡ Hızlı", 
                command=self.enable_fast_mode, width=10).pack(side=tk.LEFT, padx=2)
        ttk.Button(mode_frame, text="🔍 Detaylı", 
                command=self.enable_detailed_mode, width=10).pack(side=tk.LEFT, padx=2)
        
        # Ana simülasyon butonları - YATAY
        sim_btn_frame = ttk.Frame(control_frame)
        sim_btn_frame.pack(fill=tk.X, pady=(0, 10))
        
        ttk.Button(sim_btn_frame, text="Tek Simülasyon", 
                command=self.run_single_simulation, width=14).pack(side=tk.LEFT, padx=2, pady=2)
        ttk.Button(sim_btn_frame, text="Toplu Simülasyon", 
                command=self.run_bulk_simulation, width=14).pack(side=tk.LEFT, padx=2, pady=2)
        
        # Sonuçlar paneli - SAĞ TARAF (biraz daraltılmış)
        results_frame = ttk.LabelFrame(main_frame, text="Simülasyon Sonuçları", padding=10)
        results_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # --- NEW: KPI Kartları (üst panel) ---
        kpi_frame = ttk.Frame(results_frame)
        kpi_frame.pack(fill=tk.X, pady=(0, 8))

        # --- NEW: Model Kullanım Özeti ---
        usage_frame = ttk.LabelFrame(results_frame, text="Model Kullanımı", padding=8)
        usage_frame.pack(fill=tk.X, pady=(0, 8))

        self.usage_summary_var = tk.StringVar(value="—")
        ttk.Label(usage_frame, textvariable=self.usage_summary_var).pack(anchor="w")

        # KPI değişkenleri (StringVar)
        self.kpi_service_var = tk.StringVar(value="—")
        self.kpi_stockout_var = tk.StringVar(value="—")
        self.kpi_cvar_var = tk.StringVar(value="—")
        self.kpi_risk_var = tk.StringVar(value="—")

        def _kpi_card(parent, title, var):
            card = ttk.LabelFrame(parent, text=title, padding=8)
            lbl = ttk.Label(card, textvariable=var, font=("Arial", 12, "bold"))
            lbl.pack()
            return card

        _kpi_card(kpi_frame, "Servis Seviyesi", self.kpi_service_var).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)
        _kpi_card(kpi_frame, "Stockout Olasılığı", self.kpi_stockout_var).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)
        _kpi_card(kpi_frame, "CVaR(95)", self.kpi_cvar_var).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)
        _kpi_card(kpi_frame, "Risk", self.kpi_risk_var).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=4)


        # Sonuç text alanı ve scrollbar
        result_tabs = ttk.Notebook(results_frame)
        result_tabs.pack(fill=tk.BOTH, expand=True)

        summary_tab = ttk.Frame(result_tabs)
        detail_tab = ttk.Frame(result_tabs)

        result_tabs.add(summary_tab, text="Özet")
        result_tabs.add(detail_tab, text="Detay")

        # Özet alanı
        self.summary_text = scrolledtext.ScrolledText(summary_tab, height=12, font=('Consolas', 9))
        self.summary_text.pack(fill=tk.BOTH, expand=True)

        # Detay alanı (eski results_text)
        self.results_text = scrolledtext.ScrolledText(detail_tab, height=25, font=('Consolas', 9))
        self.results_text.pack(fill=tk.BOTH, expand=True)

        # İlerleme çubuğu
        progress_frame = ttk.Frame(results_frame)
        progress_frame.pack(fill=tk.X, pady=5)
        
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(progress_frame, variable=self.progress_var, maximum=100)
        self.progress_bar.pack(fill=tk.X, pady=2)
        
        self.progress_label = ttk.Label(progress_frame, text="Hazır")
        self.progress_label.pack()
        
        # Öneri butonları - YATAY (sadece simülasyon sonrasında görünecek)
        self.recommendation_frame = ttk.Frame(results_frame)
        # Başlangıçta gizli, simülasyon sonrasında görünür olacak

    def setup_visualization_tab(self):
        """Görselleştirme sekmesi"""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="📈 Görselleştirme")
        
        # Kontrol paneli
        control_frame = ttk.LabelFrame(frame, text="Görselleştirme Kontrolleri", padding=15)
        control_frame.pack(fill=tk.X, padx=20, pady=10)
        
        # Malzeme seçimi
        selection_frame = ttk.Frame(control_frame)
        selection_frame.pack(fill=tk.X, pady=10)
        
        ttk.Label(selection_frame, text="Malzeme Kodu:", width=15).pack(side=tk.LEFT, padx=(0, 10))
        
        self.viz_material_var = tk.StringVar()
        
        # DÜZELTME: Combobox'ı instance değişkeni olarak kaydet
        self.viz_material_combobox = ttk.Combobox(
            selection_frame, 
            textvariable=self.viz_material_var, 
            width=30, 
            state='readonly'
        )
        self.viz_material_combobox.pack(side=tk.LEFT, padx=(0, 20))
        
        ttk.Button(selection_frame, text="Görselleştirmeleri Oluştur", 
                command=self.create_visualizations).pack(side=tk.LEFT)
        
        ttk.Button(selection_frame, text="Tüm Görselleştirmeleri Oluştur", 
                command=self.create_all_visualizations).pack(side=tk.LEFT, padx=(10, 0))
        
        # Görselleştirme alanı
        viz_frame = ttk.Frame(frame)
        viz_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)
        
        # Yeni buton: Analitik Dashboard
        button_frame2 = ttk.Frame(control_frame)
        button_frame2.pack(fill=tk.X, pady=10)
        
        ttk.Button(button_frame2, text="Analitik Dashboard Oluştur", 
                command=self.create_analytical_dashboard_gui, width=25).pack(side=tk.LEFT, padx=5)
               

        # Canvas for matplotlib figures
        self.viz_canvas_frame = ttk.Frame(viz_frame)
        self.viz_canvas_frame.pack(fill=tk.BOTH, expand=True)
        
        # Başlangıçta boş bir etiket
        self.viz_label = ttk.Label(
            self.viz_canvas_frame, 
            text="Görselleştirme oluşturmak için malzeme seçin",
            font=('Arial', 12)
        )
        self.viz_label.pack(expand=True)

    def setup_analysis_tab(self):
        """Analiz sekmesi"""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="📊 Analiz")

        # === GRID ana yerleşim: 3 satır ===
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=0)  # tools
        frame.rowconfigure(1, weight=1)  # notebook (expand)
        frame.rowconfigure(2, weight=0)  # bottom buttons

        # --- Araçlar ---
        tools_frame = ttk.LabelFrame(frame, text="Araçlar", padding=10)
        tools_frame.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 6))
        tools_frame.columnconfigure(0, weight=1)

        row1 = ttk.Frame(tools_frame)
        row1.pack(fill=tk.X, pady=4)
        ttk.Label(row1, text="Pattern Çarpanı:").pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(row1, text="AI / Pattern Yönetimi...", command=self.open_ai_pattern_manager, width=24)\
            .pack(side=tk.LEFT, padx=2)

        row2 = ttk.Frame(tools_frame)
        row2.pack(fill=tk.X, pady=4)
        ttk.Label(row2, text="Raporlar:").pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(row2, text="Son Öneriler", command=self.show_last_recommendations, width=12)\
            .pack(side=tk.LEFT, padx=2)
        ttk.Button(row2, text="Riskli Malzemeler", command=self.show_high_risk_recommendations, width=14)\
            .pack(side=tk.LEFT, padx=2)
        ttk.Button(row2, text="Excel'e Aktar", command=self.export_all_recommendations, width=12)\
            .pack(side=tk.LEFT, padx=2)

        # --- Notebook ---
        analysis_notebook = ttk.Notebook(frame)
        analysis_notebook.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 6))

        # Özet Tablo
        summary_tab = ttk.Frame(analysis_notebook)
        analysis_notebook.add(summary_tab, text="Özet Tablo")
        self._build_analysis_summary_table(summary_tab)

        # Risk Analizi
        risk_frame = ttk.Frame(analysis_notebook)
        analysis_notebook.add(risk_frame, text="Risk Analizi")
        self.risk_tab = risk_frame

        self.risk_text = scrolledtext.ScrolledText(risk_frame, height=20)
        self.risk_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Optimizasyon
        opt_frame = ttk.Frame(analysis_notebook)
        analysis_notebook.add(opt_frame, text="Optimizasyon")
        self.opt_tab = opt_frame
        self.analysis_subnotebook = analysis_notebook

        self.optimization_text = scrolledtext.ScrolledText(opt_frame, height=20)
        self.optimization_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Tedarikçi Performansı
        supplier_frame = ttk.Frame(analysis_notebook)
        analysis_notebook.add(supplier_frame, text="Tedarikçi Performansı")
        self.supplier_tab = supplier_frame

        supplier_tools = ttk.Frame(supplier_frame)
        supplier_tools.pack(fill=tk.X, padx=10, pady=(10, 4))

        ttk.Button(
            supplier_tools,
            text="Tedarikçi Listeyi Excel'e Aktar",
            command=self.export_supplier_table_to_excel
        ).pack(side=tk.LEFT, padx=3)

        ttk.Button(
            supplier_tools,
            text="Seçili Tedarikçileri Aktar",
            command=lambda: self.export_supplier_table_to_excel(only_selected=True)
        ).pack(side=tk.LEFT, padx=3)

        self._build_supplier_table(supplier_frame)

        self.supplier_text = scrolledtext.ScrolledText(supplier_frame, height=14)
        self.supplier_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=(6, 10))

        # --- ALT BUTONLAR (sabit satır) ---
        button_frame = ttk.Frame(frame)
        button_frame.grid(row=2, column=0, sticky="ew", padx=10, pady=(0, 10))

        self.btn_risk = ttk.Button(button_frame, text="Risk Analizini Güncelle", command=self.update_risk_analysis)
        self.btn_risk.pack(side=tk.LEFT, padx=5)

        self.btn_opt = ttk.Button(button_frame, text="Optimizasyon Analizini Güncelle", command=self.update_optimization_analysis)
        self.btn_opt.pack(side=tk.LEFT, padx=5)

        self.btn_sup = ttk.Button(button_frame, text="Tedarikçi Analizini Güncelle", command=self.update_supplier_analysis_async)
        self.btn_sup.pack(side=tk.LEFT, padx=5)

        self.btn_apply = ttk.Button(button_frame, text="Pay Önerisini Uygula", command=self.apply_supplier_share_recommendation_async)
        self.btn_apply.pack(side=tk.LEFT, padx=5)

        self.btn_undo = ttk.Button(button_frame, text="Son Apply Geri Al", command=self.undo_last_apply_async)
        self.btn_undo.pack(side=tk.LEFT, padx=5)

        self.use_scenario_optimizer = tk.BooleanVar(value=False)
        self.use_scenario_optimizer_cb = ttk.Checkbutton(
            button_frame,
            text="Scenario Optimize (yavaş ama doğru)",
            variable=self.use_scenario_optimizer
        )
        self.use_scenario_optimizer_cb.pack(side=tk.LEFT, padx=8)

    def _build_supplier_table(self, parent):
        """Supplier sekmesine özet tablo (Treeview) ekler."""
        container = ttk.LabelFrame(parent, text="Tedarikçi Özeti", padding=8)
        container.pack(fill=tk.BOTH, expand=False, padx=10, pady=(10, 6))

        cols = ("Supplier", "Exposure", "Risk", "Service", "Gap", "CVaR95", "Tail", "Factor", "Status")
        self.supplier_tree = ttk.Treeview(container, columns=cols, show="headings", height=8, selectmode="browse")
        self.supplier_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        vsb = ttk.Scrollbar(container, orient="vertical", command=self.supplier_tree.yview)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        self.supplier_tree.configure(yscrollcommand=vsb.set)

        headings = {
            "Supplier": "Tedarikçi",
            "Exposure": "Exposure",
            "Risk": "Risk",
            "Service": "Servis",
            "Gap": "Gap (%)",
            "CVaR95": "CVaR95",
            "Tail": "Tail",
            "Factor": "Factor",
            "Status": "Durum",
        }
        widths = {
            "Supplier": 90,
            "Exposure": 90,
            "Risk": 70,
            "Service": 75,
            "Gap": 70,
            "CVaR95": 80,
            "Tail": 70,
            "Factor": 70,
            "Status": 70,
        }

        for c in cols:
            self.supplier_tree.heading(c, text=headings.get(c, c))
            self.supplier_tree.column(c, width=widths.get(c, 100), anchor="w")


        # satır tıklanınca supplier id'yi bulmak için item->sid map tutacağız
        self._supplier_row_map = {}   # item_id -> supplier_id
        self._supplier_detail_map = {}  # supplier_id -> detail dict

        # çift tık: kritik malzemeleri göster
        self.supplier_tree.bind("<Double-1>", self._on_supplier_row_double_click)

    def setup_settings_tab(self):
        """Ayarlar sekmesi - Tuning panelini buraya taşı"""
        
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="🛠️ Ayarlar")

        main_frame = ttk.Frame(frame, padding=10)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Tuning panelini burada göster
        self._build_tuning_panel(main_frame)

    def _set_tuning_entry(self, key, value):
        """Tuning entry var'larını key ile bulup değer yazar."""
        if value is None:
            return

        # Sen tuning alanlarını oluştururken genelde şöyle yapıyorsun:
        # self.tuning_vars["target_service_level"] = tk.StringVar(...)
        # Eğer sende isim farklıysa bu mapping’i uyarlayacağız.
        if not hasattr(self, "tuning_vars"):
            return

        var = self.tuning_vars.get(key)
        if var is None:
            return

        # int alanlar
        if key in ("adaptive_review_period",):
            var.set(str(int(value)))
        else:
            var.set(str(value))

    def browse_data_file(self):
        """Veri dosyası seç"""
        filename = filedialog.askopenfilename(
            title="Veri dosyası seç",
            filetypes=[("Excel files", "*.xlsx *.xls"), ("All files", "*.*")]
        )
        if filename:
            self.data_file_var.set(filename)
    
    def load_data_file(self):
        """Veri dosyasını yükle"""
        filepath = self.data_file_var.get()
        if not filepath:
            messagebox.showwarning("Uyarı", "Lütfen bir dosya seçin!")
            return
        
        try:
            success = self.simulator.load_material_data(filepath)
            if success:
                # Malzeme listesini güncelle
                materials = list(self.simulator.material_data.keys())
                
                if self.verbose2:

                    print(f"DEBUG: material_data keys: {materials[:10] if materials else 'Boş'}")
                    print(f"DEBUG: material_data tipi: {type(self.simulator.material_data)}")
                    print(f"DEBUG: material_data boyutu: {len(self.simulator.material_data)}")
                    print(f"DEBUG: {len(materials)} malzeme yüklendi")
                    print(f"DEBUG: İlk 5 malzeme: {materials[:5]}")
                
                # DÜZELTME: Görselleştirme combobox'ını güncelle
                if hasattr(self, 'viz_material_combobox'):
                    self.viz_material_combobox['values'] = materials
                    
                    if self.verbose2:
                        print(f"DEBUG: Combobox değerleri ayarlandı: {len(materials)} öğe")
                    
                    if materials:
                        self.viz_material_combobox.current(0)  # İlk malzemeyi seç
                        self.viz_material_var.set(materials[0])
                        
                        if self.verbose2:
                            print(f"DEBUG: Combobox'a ilk malzeme seçildi: {materials[0]}")
                
                # Veri önizlemesini göster
                self.show_data_preview()
                
                self.update_status(f"Veri yüklendi: {len(materials)} malzeme")
                messagebox.showinfo("Başarılı", 
                    f"Veri başarıyla yüklendi!\n{len(materials)} malzeme bulundu.")
            else:
                messagebox.showerror("Hata", "Veri yüklenemedi!")
                
        except Exception as e:
            messagebox.showerror("Hata", f"Veri yükleme hatası: {str(e)}")
            import traceback
            traceback.print_exc()

    def show_data_preview(self):
        """Veri önizlemesini göster"""
        if not self.simulator.material_data:
            return
        
        # Treeview'ı temizle
        self.data_tree.delete(*self.data_tree.get_children())
        
        # Sütunları ayarla
        columns = ['Malzeme_Kodu', 'Malzeme_Aciklama', 'Mal_Grubu', 
                  'Dönem_Başı_Stok', 'Termin_Süresi', 'EOQ']
        
        self.data_tree['columns'] = columns
        self.data_tree['show'] = 'headings'
        
        for col in columns:
            self.data_tree.heading(col, text=col)
            self.data_tree.column(col, width=100)
        
        # İlk 20 kaydı göster
        for idx, (code, data) in enumerate(list(self.simulator.material_data.items())[:20]):
            values = [
                code,
                data['description'][:20] + '...' if len(data['description']) > 20 else data['description'],
                data['group'],
                f"{data['initial_stock']:.0f}",
                f"{data['lead_time_days']:.0f}",
                f"{data['eoq']:.0f}"
            ]
            self.data_tree.insert("", "end", values=values)
        
        total_count = len(self.simulator.material_data)
        self.data_info_var.set(f"✅ {total_count} malzeme yüklendi (ilk 20 gösteriliyor)")
   
    def show_material_selection_dialog(self, materials):
        """Malzeme seçim dialog'u"""
        dialog = tk.Toplevel(self.root)
        dialog.title("Malzeme Seçimi")
        dialog.geometry("400x300")
        
        # Liste kutusu
        listbox = tk.Listbox(dialog, selectmode=tk.SINGLE, font=('Arial', 10))
        listbox.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        for material in materials[:50]:  # İlk 50'yi göster
            listbox.insert(tk.END, material)
        
        selected = [None]
        
        def on_select():
            selection = listbox.curselection()
            if selection:
                selected[0] = listbox.get(selection[0])
                dialog.destroy()
        
        # Butonlar
        button_frame = ttk.Frame(dialog)
        button_frame.pack(fill=tk.X, padx=10, pady=10)
        
        ttk.Button(button_frame, text="Seç", command=on_select).pack(side=tk.RIGHT, padx=5)
        ttk.Button(button_frame, text="İptal", command=dialog.destroy).pack(side=tk.RIGHT, padx=5)
        
        dialog.transient(self.root)
        dialog.grab_set()
        self.root.wait_window(dialog)
        
        return selected[0]

    def _show_simulation_results(self, material_code, result):
        """Simülasyon sonuçlarını göster - GÜNCELLENDİ"""
        
        if not result:
            text = f"❌ {material_code} için simülasyon sonuçları bulunamadı!"
            self.results_text.delete(1.0, tk.END)
            self.results_text.insert(1.0, text)
            return
        
        # Tail risk değerini al
        tail_risk = result.get('tail_risk', 0)

        # Tarihsel tail risk'i al
        historical_tail_risk = result.get('ai_analysis', {}).get('historical_tail_risk', 0.3)

        # Pattern çarpanını al
        pattern_multiplier = result.get('optimized_params', {}).get('pattern_multiplier', 1.0)

        # Tail risk seviyesini belirle
        if tail_risk < 0.3:
            tail_risk_level = "DÜŞÜK"
            tail_risk_desc = "Shortage'lar nispeten homojen dağılıyor."
        elif tail_risk < 0.6:
            tail_risk_level = "ORTA"
            tail_risk_desc = "Bazı aşırı shortage durumları var."
        elif tail_risk < 0.8:
            tail_risk_level = "YÜKSEK"
            tail_risk_desc = "Ciddi aşırı shortage riski mevcut."
        else:
            tail_risk_level = "ÇOK YÜKSEK"
            tail_risk_desc = "Çok ciddi aşırı shortage riski - acil önlem gerekli."

        # CV değerini kontrol et
        cv = result['ai_analysis'].get('cv', 0)
        if cv == 0 and result['material_info']['historical_demand']:
            historical = result['material_info']['historical_demand']
            non_zero = [d for d in historical if d > 0]
            if non_zero and len(non_zero) > 1:
                mean_val = np.mean(non_zero)
                if mean_val > 0:
                    cv = np.std(non_zero) / mean_val
        
        # Tail risk değerini al
        tail_risk = result.get('tail_risk', 0)
        
        text = f"📊 DETAYLI SIMÜLASYON RAPORU: {material_code}\n"
        text += "=" * 70 + "\n\n"
        
        # Malzeme Bilgileri
        text += f"📦 MALZEME BİLGİLERİ:\n"
        text += f"  • Kod: {material_code}\n"
        text += f"  • Açıklama: {result['material_info']['description']}\n"
        text += f"  • Grup: {result['material_info']['group']}\n"
        text += f"  • Başlangıç Stok: {result['material_info']['initial_stock']}\n"
        text += f"  • Lead Time: {result['material_info']['lead_time_days']} gün\n"
        text += f"  • Mevcut EOQ: {result['material_info']['eoq']}\n"
        text += f"  • Tarihsel Veri: {len(result['material_info']['historical_demand'])} hafta\n\n"
        
        # Talep İstatistikleri
        historical = result['material_info']['historical_demand']
        if historical:
            mean_demand = np.mean(historical)
            std_demand = np.std(historical)
            zero_count = sum(1 for d in historical if d == 0)
            zero_ratio = zero_count / len(historical)
            
            text += f"📈 TALEP İSTATİSTİKLERİ:\n"
            text += f"  • Ortalama Talep: {mean_demand:.1f}\n"
            text += f"  • Standart Sapma: {std_demand:.1f}\n"
            text += f"  • CV (Değişim Katsayısı): {cv:.3f}\n"
            text += f"  • Sıfır Talep Oranı: {zero_ratio:.3f}\n"
            text += f"  • Min/Maks Talep: {min(historical):.1f} / {max(historical):.1f}\n\n"
        
        # Simülasyon Performansı
        sim_results = result['simulation_results']
        service_level = sim_results.get('service_level_actual', 0)
        stockout_prob = np.mean(sim_results.get('stockout_probability', [0]))
        
        # NEW: KPI güncelle
        self._update_kpis(
            service_level=service_level,
            stockout_prob=stockout_prob,
            cvar_95=sim_results.get('cvar_95', 0),
            risk_text=result.get('optimized_params', {}).get('risk_level', '—')
        )
        
        self._update_model_usage_panel(sim_results)


        # --- NEW: HESAP ÖZETİ (Explainability - minimal / güvenli) ---

        if not hist and hasattr(self, "simulator") and hasattr(self.simulator, "material_data"):
            md = self.simulator.material_data.get(material_code, {})
            hist = md.get("historical_demand", []) or []

        mat = result.get("material_info", {}) or {}
        ai_analysis = result.get("ai_analysis", {}) or {}

        # historical demand kaynağı: önce material_info, yoksa sim paramlarından/AI tarafından gelmiş olabilir
        hist = mat.get("historical_demand", None)
        if hist is None:
            # bazı yapılarda historical, ai_analysis veya result içinde tutulabiliyor
            hist = result.get("historical_demand", []) or ai_analysis.get("historical_demand", []) or []
        hist = list(hist) if isinstance(hist, (list, tuple, np.ndarray)) else []

        mean_demand = float(np.mean(hist)) if len(hist) > 0 else 0.0
        std_demand = float(np.std(hist)) if len(hist) > 0 else 0.0
        cv_val = (std_demand / mean_demand) if mean_demand > 0 else 0.0

        lt_days = float(mat.get("lead_time_days", 0) or 0)
        lt_weeks = lt_days / 6.0  # sizin varsayımınız (6 iş günü = 1 hafta)
        lt_demand = mean_demand * lt_weeks

        ai_ss_val = float(ai_analysis.get("ai_ss", 0) or 0)
        rop_calc = lt_demand + ai_ss_val

        text += "🧮 HESAP ÖZETİ (Kontrol):\n"
        text += f"  • Ortalama Talep (hafta): {mean_demand:.2f}\n"
        text += f"  • Std: {std_demand:.2f} | CV: {cv_val:.3f}\n"
        text += f"  • Lead Time: {lt_days:.0f} gün (~{lt_weeks:.2f} hafta)\n"
        text += f"  • LT Talep: {lt_demand:.2f}\n"
        text += f"  • AI Safety Stock: {ai_ss_val:.2f}\n"
        text += f"  • ROP (LT Talep + SS): {rop_calc:.2f}\n\n"

        # Rejim Analizi
        if 'regime_analysis' in result:
            regime = result['regime_analysis']
            text += f"🔄 REJİM ANALİZİ:\n"
            text += f"  • Mevcut Rejim: {regime.get('name', 'Normal')}\n"
            text += f"  • Talep Çarpanı: {regime.get('demand_multiplier', 1.0)}\n"
            text += f"  • Volatilite Çarpanı: {regime.get('volatility_multiplier', 1.0)}\n\n"
        
        # Copula Analizi
        if 'copula_analysis' in result:
            copula = result['copula_analysis']
            text += f"📊 COPULA ANALİZİ:\n"
            text += f"  • Talep-Lead Time Korelasyonu: {copula.get('correlation', 0.7):.3f}\n\n"
        
        # AI Öğrenme Güncellemesi
        if 'ai_learning_update' in result and result['ai_learning_update']:
            ai_update = result['ai_learning_update']
            text += f"🧠 AI ÖĞRENME GÜNCELLEMESİ:\n"
            text += f"  • Eski Çarpan: {ai_update.get('old_multiplier', 1.0):.3f}\n"
            text += f"  • Yeni Çarpan: {ai_update.get('new_multiplier', 1.0):.3f}\n"
            text += f"  • Değişim: {ai_update.get('adjustment', 0):+.1f}%\n"
            text += f"  • Mevcut SS: {ai_update.get('current_ss', 0):.1f}\n"
            text += f"  • Önerilen SS: {ai_update.get('recommended_ss', 0):.1f}\n"
            text += f"  • Nedeni: {ai_update.get('reason', '')}\n"
            text += f"  • Aksiyon: {ai_update.get('action', '')}\n\n"
        
        # Risk Değerlendirmesi
        if stockout_prob < 0.05:
            risk_level = 'DÜŞÜK'
        elif stockout_prob < 0.15:
            risk_level = 'ORTA'
        else:
            risk_level = 'YÜKSEK'
        
        # Risk Değerlendirmesi bölümüne tail risk açıklaması ekle
        text += f"⚠️ RİSK DEĞERLENDİRMESİ:\n"
        text += f"  • Seviye: {risk_level}\n"
        text += f"  • Stok Tükenme Olasılığı: {stockout_prob:.3f}\n"
        text += f"  • CVaR (95%): {sim_results.get('cvar_95', 0):.1f}\n"
        text += f"  • Tail Risk: {tail_risk:.3f} ({tail_risk_level})\n"
        text += f"  • Açıklama: {tail_risk_desc}\n\n"
        text += f"⚠️ RİSK DEĞERLENDİRMESİ:\n"
        text += f"  • Tail Risk (Simülasyon): {tail_risk:.3f}\n"
        text += f"  • Tarihsel Tail Risk: {historical_tail_risk:.3f}\n"
        text += f"  • Pattern Çarpanı: {pattern_multiplier:.3f}\n"
        
        # Optimizasyon Önerileri
        recommendations = self.get_optimization_recommendations(material_code, result)
        if recommendations:
            text += f"💡 OPTİMİZASYON ÖNERİLERİ:\n"
            for i, rec in enumerate(recommendations, 1):
                text += f"  {i}. {rec['type'].upper()}:\n"
                text += f"     • Mevcut: {rec['current']:.1f}\n"
                text += f"     • Önerilen: {rec['recommended']:.1f}\n"
                text += f"     • Artış: {rec['increase_percent']:.1f}%\n"
                text += f"     • Nedeni: {rec['reason']}\n"
                text += f"     • Beklenen Etki: {rec['expected_impact']}\n"
            text += "\n"

        # --- NEW: TUNING ÖNERİSİ (kısa rehber) ---
        try:
            tuning = getattr(self.simulator, "tuning", None)

            # hedef servis seviyesi
            target_sl = 0.95
            if tuning is not None:
                target_sl = float(getattr(tuning, "target_service_level", 0.95))

            gap = service_level - target_sl

            # Hesap özetinden gelenleri bulamazsak tekrar hesapla
            hist = result.get("material_info", {}).get("historical_demand", None)
            if not hist and hasattr(self.simulator, "material_data"):
                md = self.simulator.material_data.get(material_code, {}) or {}
                hist = md.get("historical_demand", []) or []
            hist = list(hist) if isinstance(hist, (list, tuple, np.ndarray)) else []

            mean_demand = float(np.mean(hist)) if len(hist) > 0 else 0.0
            lt_days = float(result.get("material_info", {}).get("lead_time_days", 0) or 0.0)
            lt_weeks = lt_days / 6.0
            lt_demand = mean_demand * lt_weeks

            ai_ss_val = float(result.get("ai_analysis", {}).get("ai_ss", 0) or 0.0)
            ss_lt = (ai_ss_val / lt_demand) if lt_demand > 0 else 0.0

            text += "🛠️ TUNING ÖNERİSİ (Kısa Rehber):\n"

            # 1) Servis gap
            if gap < -0.05:
                text += f"  • Servis hedefin %{abs(gap)*100:.1f} altında. (Hedef {target_sl*100:.1f}%)\n"
                text += "    → Adaptive SS daha agresif olmalı (review_period küçült / adjustment artır).\n"
            elif gap > 0.02:
                text += "  • Servis hedefin üstünde; stok şişmesi varsa SS/EOQ clamp düşürülebilir.\n"
            else:
                text += "  • Servis hedefe yakın; tuning major değişim gerektirmiyor.\n"

            # 2) SS/LT oranı
            if lt_demand > 0:
                if ss_lt < 0.20:
                    text += f"  • SS/LT={ss_lt:.2f} düşük → SS yetersiz olabilir.\n"
                elif ss_lt > 0.80:
                    text += f"  • SS/LT={ss_lt:.2f} yüksek → SS aşırı olabilir.\n"
                else:
                    text += f"  • SS/LT={ss_lt:.2f} makul aralıkta.\n"

            # 3) Tail risk
            if tail_risk > 0.7:
                text += "  • Tail risk yüksek → tail_risk_factor / tail_risk_max artırılabilir.\n"
            elif tail_risk < 0.3:
                text += "  • Tail risk düşük → daha düşük SS ile maliyet optimize edilebilir.\n"

            # 4) Stockout
            if stockout_prob > 0.15:
                text += "  • Stockout yüksek → service_level_cap yükselt veya outlier winsorize p'yi gözden geçir.\n"

            text += "\n"
        except Exception as e:
            # tuning rehberi ana akışı bozmasın
            print("tuning guide error:", e)

        
        # Sonraki Adımlar
        text += f"🎯 SONRAKİ ADIMLAR:\n"
        text += f"  • 1. AI önerilen Safety Stock değerini uygula\n"
        text += f"  • 2. EOQ değerini optimize et\n"
        text += f"  • 3. Başlangıç stok seviyesini gözden geçir\n"
        text += f"  • 4. 1 ay sonra simülasyonu tekrarla\n"
        
        # İyileştirme Potansiyeli
        improvement_potential = (0.95 - service_level) * 100
        if improvement_potential > 0:
            text += f"\n📈 İYİLEŞTİRME POTANSİYELİ:\n"
            text += f"  • Mevcut Servis: %{service_level*100:.1f}\n"
            text += f"  • Hedef Servis: %95.0\n"
            text += f"  • İyileştirme İhtiyacı: %{improvement_potential:.1f}\n"
            text += f"  • Beklenen SS Artışı: %{(improvement_potential * 3):.1f}\n"
        
        text += f"\n📅 Rapor Tarihi: {datetime.now().strftime('%d.%m.%Y %H:%M')}"
        text += f"\n" + "=" * 70
        
        self.results_text.delete(1.0, tk.END)
        self.results_text.insert(1.0, text)

        # YENİ: Öneri butonunu ekle
        self.add_recommendation_button(material_code, result)

    def _update_kpis(self, service_level=None, stockout_prob=None, cvar_95=None, risk_text=None):
        """Sağ üst KPI kartlarını günceller."""
        try:
            if service_level is not None:
                self.kpi_service_var.set(f"{service_level*100:.1f}%")
            if stockout_prob is not None:
                self.kpi_stockout_var.set(f"{stockout_prob*100:.1f}%")
            if cvar_95 is not None:
                self.kpi_cvar_var.set(f"{cvar_95:,.1f}")
            if risk_text is not None:
                self.kpi_risk_var.set(str(risk_text))
        except Exception:
            pass

    def add_recommendation_button(self, material_code, result):
        """Öneri butonu ekle - YENİ DÜZEN"""
        # Butonları temizle
        if hasattr(self, 'recommendation_frame'):
            for widget in self.recommendation_frame.winfo_children():
                widget.destroy()
            self.recommendation_frame.pack(fill=tk.X, pady=(5, 0))
        else:
            self.recommendation_frame = ttk.Frame(self.results_text.master)
            self.recommendation_frame.pack(fill=tk.X, pady=(5, 0))
        
        # Butonları yatay hizala
        ttk.Button(self.recommendation_frame, 
                text="📋 Öneriler", 
                command=lambda: self.show_user_recommendations(material_code, result),
                width=12).pack(side=tk.LEFT, padx=2)
        
        ttk.Button(self.recommendation_frame,
                text="📊 Excel",
                command=lambda: self.export_recommendations(material_code, result),
                width=12).pack(side=tk.LEFT, padx=2)
        
        ttk.Button(self.recommendation_frame,
                text="⏰ Hatırlat",
                command=lambda: self.schedule_next_check(material_code),
                width=12).pack(side=tk.LEFT, padx=2)

    def run_bulk_simulation(self):
        """Toplu simülasyon çalıştır - DÜZELTİLDİ"""
        if not self.simulator.material_data:
            messagebox.showwarning("Uyarı", "Önce veri yükleyin!")
            return
        
        # Hangi malzemelerin simüle edileceğini seç
        materials = list(self.simulator.material_data.keys())
        
        if not materials:
            messagebox.showwarning("Uyarı", "Yüklenmiş malzeme bulunamadı!")
            return
        
        # İlk 10 malzemeyi göster (performans için)
        sample_materials = materials[:10] if len(materials) > 10 else materials
        
        if messagebox.askyesno("Onay", 
            f"Toplu simülasyon çalıştırılacak.\n"
            f"Toplam {len(materials)} malzeme var.\n"
            f"Örnek (ilk 10): {', '.join(sample_materials)}\n\n"
            f"Bu işlem birkaç dakika sürebilir.\n\n"
            f"Devam etmek istiyor musunuz?"):
            
            threading.Thread(target=self._run_bulk_simulation_thread, daemon=True).start()

    def _run_bulk_simulation_thread(self):
        """Toplu simülasyon thread'i - DÜZELTİLDİ"""
        try:
            t0 = time.perf_counter()

            def _ui_progress(pct: float, label: str | None = None):
                def _ui():
                    try:
                        if hasattr(self, "progress_var") and self.progress_var is not None:
                            self.progress_var.set(float(pct))
                        if hasattr(self, "progress_label") and self.progress_label is not None and label is not None:
                            self.progress_label.config(text=label)
                    except Exception:
                        pass
                self.root.after(0, _ui)

            self.update_status("Toplu simülasyon başlatılıyor...")
            _ui_progress(0, "Hazırlanıyor...")
            
            weeks = self.weeks_var.get()
            n_sim = self.sim_count_var.get()
            
            # Gelişmiş modeller
            advanced_models = {
                'use_copula': self.use_copula_var.get(),
                'use_regime': self.use_regime_var.get(),
                'use_adaptive_ss': self.use_adaptive_ss_var.get(),
                'use_supplier_perf': self.use_supplier_perf_var.get(),
                'use_ai_learning': self.use_ai_learning_var.get()
            }
            
            # NEW: koşudan önce tuning'i uygula
            self._apply_tuning_from_gui()

            # Simülasyon parametrelerini ayarla
            self.simulator.set_simulation_parameters(
                weeks_to_simulate=weeks,
                n_simulations=n_sim,
                advanced_models=advanced_models
            )
            
            materials = list(self.simulator.material_data.keys())
            total_materials = len(materials)
            completed = 0
            results = {}
            
            print(f"🔧 Toplu simülasyon parametreleri:")
            print(f"   • Hafta: {weeks}")
            print(f"   • Simülasyon sayısı: {n_sim}")
            print(f"   • Aktif modeller: {[k for k, v in advanced_models.items() if v]}")
            print(f"   • Toplam malzeme: {total_materials}")
            
            for i, material_code in enumerate(materials):
                try:
                    # UI update'i throttle et (her malzemede update -> yavaşlatır / donma hissi)
                    if i == 0 or (i + 1) % 5 == 0 or (i + 1) == total_materials:
                        progress = ((i + 1) / max(1, total_materials)) * 100
                        self.update_status(f"{material_code} simülasyonu ({i+1}/{total_materials})...")
                        _ui_progress(progress, f"İşleniyor: {i+1}/{total_materials} ({progress:.1f}%)")
                    
                    # Simülasyonu çalıştır
                    result = self.simulator.run_simulation_for_material(material_code, weeks)
                    
                    if result:
                        results[material_code] = result
                        if self.verbose2:
                            print(f"   ✅ {material_code}: Başarılı")
                    else:
                        if self.verbose2:
                            print(f"   ⚠️ {material_code}: Başarısız")
                        
                except Exception as e:
                    print(f"   ❌ {material_code} simülasyon hatası: {e}")
                    import traceback
                    traceback.print_exc()
                
                completed += 1
            
            # Sonuçları kaydet
            self.simulator.simulation_results = results
            
            # GUI'yi güncelle
            self.root.after(0, lambda: self._show_bulk_simulation_results(results))
            
            dt = time.perf_counter() - t0
            self.update_status(f"Toplu simülasyon tamamlandı: {len(results)}/{total_materials} | Süre: {dt:.1f}s")
            _ui_progress(100, f"✅ {len(results)}/{total_materials} tamamlandı! ({dt:.1f}s)")
            
            # Bilgi mesajı
            self.root.after(0, lambda: messagebox.showinfo("Başarılı", 
                f"Toplu simülasyon tamamlandı!\n"
                f"{len(results)}/{total_materials} malzeme başarıyla simüle edildi.\n"
                f"Gelişmiş modeller: {[k for k, v in advanced_models.items() if v]}"))
            
        except Exception as e:
            error_msg = f"Toplu simülasyon hatası: {str(e)}"
            self.root.after(0, lambda: messagebox.showerror("Hata", error_msg))
            self.update_status(error_msg)
            try:
                self.root.after(0, lambda: self.progress_label.config(text="❌ Hata!"))
            except Exception:
                pass
            import traceback
            traceback.print_exc()

    def run_single_simulation(self):
        """Tek malzeme simülasyonu çalıştır"""
        if not self.simulator.material_data:
            messagebox.showwarning("Uyarı", "Önce veri yükleyin!")
            return
        
        # Malzeme seçimi için dialog
        materials = list(self.simulator.material_data.keys())
        selected = self.show_material_selection_dialog(materials)
        
        if not selected:
            return
        
        # Gelişmiş modellerin kullanım bilgilerini topla
        advanced_models = {
            'use_copula': self.use_copula_var.get(),
            'use_regime': self.use_regime_var.get(),
            'use_adaptive_ss': self.use_adaptive_ss_var.get(),
            'use_supplier_perf': self.use_supplier_perf_var.get(),
            'use_ai_learning': self.use_ai_learning_var.get()
        }
        
        print(f"🔧 Seçilen modeller: {advanced_models}")
        
        # Thread'de çalıştır
        threading.Thread(target=self._run_single_simulation_thread, 
                        args=(selected, advanced_models), daemon=True).start()

    def _run_single_simulation_thread(self, material_code, advanced_models):
        """Tek malzeme simülasyon thread'i"""
        try:
            t0 = time.perf_counter()

            def _ui_progress(pct: float, label: str | None = None):
                def _ui():
                    try:
                        if hasattr(self, "progress_var") and self.progress_var is not None:
                            self.progress_var.set(float(pct))
                        if hasattr(self, "progress_label") and self.progress_label is not None and label is not None:
                            self.progress_label.config(text=label)
                    except Exception:
                        pass
                self.root.after(0, _ui)

            self.update_status(f"{material_code} için simülasyon çalıştırılıyor...")
            _ui_progress(0, "Başlatılıyor...")
            
            # GUI'den değerleri al
            weeks = self.weeks_var.get()
            n_sim = self.sim_count_var.get()
            
            print(f"📊 Simülasyon parametreleri: {weeks} hafta, {n_sim} simülasyon")
            print(f"🔧 Gelişmiş modeller: {advanced_models}")
            
            # Simülasyon parametrelerini ayarla
            self.simulator.set_simulation_parameters(
                weeks=weeks,
                n_simulations=n_sim,
                advanced_models=advanced_models
            )
            
            result = self.simulator.run_simulation_for_material(material_code)
            
            if result:
                # Sonuçları göster
                self.root.after(0, self._show_simulation_results, material_code, result)
                dt = time.perf_counter() - t0
                self.update_status(f"{material_code} simülasyonu tamamlandı | Süre: {dt:.1f}s")
                _ui_progress(100, f"✅ Tamamlandı! ({dt:.1f}s)")
            else:
                self.root.after(0, lambda: messagebox.showerror("Hata", 
                    f"{material_code} simülasyonu başarısız!"))
                _ui_progress(0, "❌ Hata!")
                
        except Exception as e:
            error_msg = f"Simülasyon hatası: {str(e)}"
            self.root.after(0, lambda: messagebox.showerror("Hata", error_msg))
            self.update_status(error_msg)
            try:
                self.root.after(0, lambda: self.progress_label.config(text="❌ Hata!"))
            except Exception:
                pass

    def _show_bulk_simulation_results(self, results):
        """Toplu simülasyon sonuçlarını göster - GÜNCELLENDİ"""
        text = "📊 TOPLU SIMÜLASYON SONUÇLARI\n"
        text += "=" * 60 + "\n\n"

        total_materials = len(results)
        successful = len([r for r in results.values() if r])

        text += f"• Toplam Malzeme: {total_materials}\n"
        text += f"• Başarılı Simülasyon: {successful}\n\n"

        # Varsayılanlar (successful=0 durumunda da kullanılır)
        avg_service_level = 0.0
        avg_stockout_prob = 0.0
        avg_tail_risk = 0.0
        high_risk = 0
        medium_risk = 0
        low_risk = 0
        last_sim_results = None

        if successful > 0:
            service_levels = []
            stockout_probs = []
            tail_risks = []

            for result in results.values():
                if not result:
                    continue

                sim_results = result.get('simulation_results', {})
                if isinstance(sim_results, dict):
                    last_sim_results = sim_results

                service_levels.append(sim_results.get('service_level_actual', 0))
                stockout_probs.append(np.mean(sim_results.get('stockout_probability', [0])))
                tail_risks.append(result.get('tail_risk', 0))

            avg_service_level = float(np.mean(service_levels)) if service_levels else 0.0
            avg_stockout_prob = float(np.mean(stockout_probs)) if stockout_probs else 0.0
            avg_tail_risk = float(np.mean(tail_risks)) if tail_risks else 0.0

            text += "📈 ÖZET İSTATİSTİKLER:\n"
            text += f"  • Ortalama Servis Seviyesi: {avg_service_level:.3f}\n"
            text += f"  • Ortalama Stok Tükenme Olasılığı: {avg_stockout_prob:.3f}\n"
            text += f"  • Ortalama Tail Risk: {avg_tail_risk:.3f}\n\n"

            # Risk dağılımı (stockout_probability üzerinden)
            high_risk = len([r for r in results.values()
                            if r and np.mean(r['simulation_results'].get('stockout_probability', [0])) > 0.15])
            medium_risk = len([r for r in results.values()
                            if r and 0.05 < np.mean(r['simulation_results'].get('stockout_probability', [0])) <= 0.15])
            low_risk = len([r for r in results.values()
                            if r and np.mean(r['simulation_results'].get('stockout_probability', [0])) <= 0.05])

            text += "🎯 RİSK DAĞILIMI:\n"
            text += f"  • Yüksek Risk: {high_risk} malzeme\n"
            text += f"  • Orta Risk: {medium_risk} malzeme\n"
            text += f"  • Düşük Risk: {low_risk} malzeme\n\n"

            # AI öğrenme istatistikleri
            ai_updates = [r.get('ai_learning_update') for r in results.values()
                        if r and r.get('ai_learning_update')]

            if ai_updates:
                avg_improvement = float(np.mean([u.get('improvement', 0) for u in ai_updates]))
                text += "🤖 AI ÖĞRENME İSTATİSTİKLERİ:\n"
                text += f"  • Ortalama İyileşme: {avg_improvement:.1f}%\n"
                text += f"  • Güncellenen Malzeme: {len(ai_updates)}\n\n"

            # İlk 5 malzeme detayı
            text += "🏆 İLK 5 MALZEME DETAYI:\n"
            sorted_results = sorted([(k, v) for k, v in results.items() if v],
                                    key=lambda x: x[1].get('tail_risk', 0), reverse=True)[:5]

            # --- NEW: Bulk koşuda son malzeme üzerinden model kanıtı ---
            if last_sim_results and isinstance(last_sim_results, dict):
                mu = last_sim_results.get("model_usage", {}) or {}
                text += "\n🧩 MODEL KULLANIMI (Son Malzeme Örneği):\n"
                text += f"  • Copula: {'AÇIK' if mu.get('use_copula') else 'KAPALI'} | Copula Orders: {mu.get('copula_orders', 0)}\n"
                text += f"  • LT Fallback Orders: {mu.get('fallback_lt_orders', 0)}\n"
                text += f"  • Adaptive: {'AÇIK' if mu.get('use_adaptive_ss') else 'KAPALI'} | Updates: {mu.get('adaptive_updates', 0)}\n"
                text += f"  • Rejim: {'AÇIK' if mu.get('use_regime') else 'KAPALI'}\n"

            for i, (code, result) in enumerate(sorted_results, 1):
                sim = result.get('simulation_results', {})
                text += f"  {i}. {code}:\n"
                text += f"     • Servis Seviyesi: {sim.get('service_level_actual', 0):.3f}\n"
                text += f"     • Stok Tükenme Olasılığı: {np.mean(sim.get('stockout_probability', [0])):.3f}\n"
                text += f"     • Tail Risk: {result.get('tail_risk', 0):.3f}\n"

        # ✅ KPI güncelle (tek yerde)
        self._update_kpis(
            service_level=avg_service_level,
            stockout_prob=avg_stockout_prob,
            cvar_95=None,
            risk_text=f"Yüksek:{high_risk} Orta:{medium_risk} Düşük:{low_risk}"
        )

        # ✅ Model kullanım panelini bulk sonunda güncelle (son malzeme üzerinden)
        if last_sim_results is not None and isinstance(last_sim_results, dict):
            self._update_model_usage_panel(last_sim_results)
        
        if hasattr(self, "summary_text"):
            self.summary_text.delete(1.0, tk.END)
            self.summary_text.insert(1.0, text)

        self.results_text.delete(1.0, tk.END)
        self.results_text.insert(1.0, text)
        self.refresh_analysis_table()
        
    def _set_result_texts(self, summary_text=None, detail_text=None):
        """Özet/Detay alanlarını güvenli şekilde doldurur."""
        if summary_text is not None and hasattr(self, "summary_text") and self.summary_text is not None:
            self.summary_text.delete(1.0, tk.END)
            self.summary_text.insert(1.0, summary_text)

        if detail_text is not None and hasattr(self, "results_text") and self.results_text is not None:
            self.results_text.delete(1.0, tk.END)
            self.results_text.insert(1.0, detail_text)

    def _update_model_usage_panel(self, sim_results):
        """Model kullanım özetini tek satırda gösterir."""
        try:
            if not isinstance(sim_results, dict):
                return

            usage = sim_results.get("model_usage", {}) or {}

            use_copula = bool(usage.get("use_copula", False))
            copula_orders = int(usage.get("copula_orders", 0))
            fb_orders = int(usage.get("fallback_lt_orders", 0))

            use_adaptive = bool(usage.get("use_adaptive_ss", False))
            adaptive_updates = int(usage.get("adaptive_updates", 0))

            use_regime = bool(usage.get("use_regime", False))

            summary = (
                f"Copula:{'AÇIK' if use_copula else 'KAPALI'}({copula_orders}) | "
                f"FB:{fb_orders} | "
                f"Adaptive:{'AÇIK' if use_adaptive else 'KAPALI'}(upd:{adaptive_updates}) | "
                f"Rejim:{'AÇIK' if use_regime else 'KAPALI'}"
            )

            if hasattr(self, "usage_summary_var") and self.usage_summary_var is not None:
                self.usage_summary_var.set(summary)

        except Exception:
            pass

    def display_visualization(self, img_path):
        """Görselleştirmeyi göster"""
        # Mevcut widget'ları temizle
        for widget in self.viz_canvas_frame.winfo_children():
            widget.destroy()
        
        # Resmi yükle ve göster
        try:
            from PIL import Image, ImageTk
            img = Image.open(img_path)
            img = img.resize((800, 600), Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(img)
            
            label = ttk.Label(self.viz_canvas_frame, image=photo)
            label.image = photo  # Referansı tut
            label.pack()
            
        except Exception as e:
            label = ttk.Label(self.viz_canvas_frame, 
                             text=f"Görselleştirme yüklenemedi: {str(e)}")
            label.pack()
    
    def update_risk_analysis(self):
        """Risk analizini güncelle"""
        if not self.simulator.simulation_results:
            messagebox.showwarning("Uyarı", "Önce simülasyon çalıştırın!")
            return
        
        text = "📊 RİSK ANALİZİ RAPORU\n"
        text += "=" * 50 + "\n\n"
        
        # Risk kategorileri
        risk_categories = {
            'DÜŞÜK': [],
            'ORTA': [],
            'YÜKSEK': []
        }
        
        total_shortage = 0
        high_risk_value = 0
        
        for material_code, result in self.simulator.simulation_results.items():
            if not result:
                continue
            
            stockout_prob = np.mean(result['simulation_results']['stockout_probability'])
            expected_shortage = np.mean(result['simulation_results']['expected_shortage'])
            cvar = result['simulation_results']['cvar_95']
            unit_cost = result['material_info']['unit_cost']
            
            total_shortage += expected_shortage
            risk_value = expected_shortage * unit_cost
            
            if stockout_prob < 0.05:
                category = 'DÜŞÜK'
            elif stockout_prob < 0.15:
                category = 'ORTA'
            else:
                category = 'YÜKSEK'
                high_risk_value += risk_value
            
            risk_categories[category].append({
                'code': material_code,
                'stockout_prob': stockout_prob,
                'expected_shortage': expected_shortage,
                'cvar': cvar,
                'risk_value': risk_value
            })
        
        # Raporu oluştur
        for category, materials in risk_categories.items():
            text += f"\n{category} RİSK ({len(materials)} malzeme):\n"
            
            if materials:
                # En riskli 5 malzeme
                top_risky = sorted(materials, key=lambda x: x['stockout_prob'], reverse=True)[:5]
                
                for i, mat in enumerate(top_risky, 1):
                    text += f"  {i}. {mat['code']}: Stok tükenme={mat['stockout_prob']:.3f}, "
                    text += f"Beklenen açık={mat['expected_shortage']:.2f}, "
                    text += f"Risk değeri=${mat['risk_value']:.2f}\n"
            else:
                text += "  Bu kategoride malzeme yok.\n"
        
        text += f"\n📈 TOPLAM RİSK ANALİZİ:\n"
        text += f"  • Toplam Beklenen Açık: {total_shortage:.2f} birim\n"
        text += f"  • Yüksek Riskli Malzeme Değeri: ${high_risk_value:.2f}\n"
        text += f"  • Yüksek Risk Oranı: {len(risk_categories['YÜKSEK'])}/{len(self.simulator.simulation_results)} "
        text += f"({len(risk_categories['YÜKSEK'])/max(1, len(self.simulator.simulation_results))*100:.1f}%)\n"
        
        self.risk_text.delete(1.0, tk.END)
        self.risk_text.insert(1.0, text)
        # Risk sekmesine geç
        if hasattr(self, "analysis_subnotebook") and hasattr(self, "risk_tab"):
            try:
                self.analysis_subnotebook.select(self.risk_tab)
            except:
                pass
  
    def update_optimization_analysis(self):
        """Optimizasyon sekmesini doldurur: özet + malzeme bazlı öneriler."""


    
        try:
            print("DEBUG update_optimization_analysis CALLED")

            results = getattr(self.simulator, "simulation_results", {}) or {}

            # hedef widget yoksa çık
            if not hasattr(self, "optimization_text") or self.optimization_text is None:
                print("optimization_text yok. Optimizasyon tabındaki Text'i self.optimization_text olarak kaydet.")
                return

            total = len(results)
            ok = 0

            high_risk = 0
            medium_risk = 0
            low_risk = 0

            service_levels = []
            stockouts = []
            tail_risks = []

            # Malzeme önerileri (toplam liste)
            per_material_lines = []
            # --- NEW: Top listeleri için sıralama listeleri ---
            rank_stockout = []   # (stockout, line)
            rank_gap = []        # (abs(gap), line)
            rank_overstock = []  # (stock_over_rop, line)

            


            for code, r in results.items():
                if not r:
                    continue

                lt_demand = 0.0
                rop_calc = 0.0
                gap = 0.0
                stock_over_rop = 0.0
                ok += 1

                mat = r.get("material_info", {}) or {}
                sim = r.get("simulation_results", {}) or {}
                ai = r.get("ai_analysis", {}) or {}

                service = float(sim.get("service_level_actual", 0.0))
                stockout = float(np.mean(sim.get("stockout_probability", [0.0])))
                tail = float(r.get("tail_risk", 0.0))

                service_levels.append(service)
                stockouts.append(stockout)
                tail_risks.append(tail)

                if stockout > 0.15:
                    high_risk += 1
                    risk_label = "YÜKSEK"
                elif stockout > 0.05:
                    medium_risk += 1
                    risk_label = "ORTA"
                else:
                    low_risk += 1
                    risk_label = "DÜŞÜK"

                # --- MALZEME BAZLI ÖNERİ ---
                # 1) Eğer senin sistemin zaten optimize edilmiş parametreleri result içine koyuyorsa onu kullan
                optimized = r.get("optimized_params") or mat.get("optimized_params") or {}

                cur_stock = float(mat.get("initial_stock", 0) or 0)
                cur_eoq = float(mat.get("eoq", 0) or 0)
                ai_ss = float(ai.get("ai_ss", 0) or 0)

                # öneriler
                rec_stock = optimized.get("recommended_initial_stock", None)
                rec_eoq = optimized.get("optimal_eoq", None)
                rec_ss = optimized.get("safety_stock", None)
                rec_rop = optimized.get("optimal_rop", None)

                # 2) optimized yoksa: GUI içindeki mevcut recommendation fonksiyonunu dene
                # (Sende var: get_optimization_recommendations)
                if not optimized and hasattr(self, "get_optimization_recommendations"):
                    try:
                        recs = self.get_optimization_recommendations(code, r) or []
                    except Exception:
                        recs = []
                else:
                    recs = []

                line = f"- {code} | Risk:{risk_label} | Servis:{service*100:.1f}% | Stockout:{stockout*100:.1f}% | Tail:{tail:.3f}\n"
                line += f"    Mevcut: Stok={cur_stock:.0f} EOQ={cur_eoq:.0f} AI_SS={ai_ss:.1f}\n"
                
                # optimized varsa numerik önerileri yaz
                if rec_stock is not None or rec_eoq is not None or rec_ss is not None or rec_rop is not None:
                    if rec_stock is not None:
                        line += f"    Öneri: BaşlangıçStok={float(rec_stock):.0f} (Δ{float(rec_stock)-cur_stock:+.0f})\n"
                    if rec_eoq is not None:
                        line += f"    Öneri: EOQ={float(rec_eoq):.0f} (Δ{float(rec_eoq)-cur_eoq:+.0f})\n"
                    if rec_ss is not None:
                        line += f"    Öneri: SS={float(rec_ss):.1f} (Δ{float(rec_ss)-ai_ss:+.1f})\n"
                    if rec_rop is not None:
                        line += f"    Öneri: ROP={float(rec_rop):.1f}\n"

                # ayrıca “metinsel öneriler” varsa onları da yaz
                if recs:
                    for rr in recs[:4]:
                        # rr: {'type','current','recommended','reason',...} gibi
                        try:
                            line += f"    • {rr.get('type','').upper()}: {rr.get('current',0)} → {rr.get('recommended',0)} | {rr.get('reason','')}\n"
                        except Exception:
                            pass

                

                # --- NEW: Gap, LT demand, ROPcalc, Stock/ROP hesapları ---
                tuning = getattr(self.simulator, "tuning", None)
                target_sl = 0.95
                if tuning is not None:
                    try:
                        target_sl = float(getattr(tuning, "target_service_level", 0.95))
                    except:
                        target_sl = 0.95

                gap = service - target_sl

                # historical demand çek
                hist = mat.get("historical_demand", None)
                if not hist and hasattr(self.simulator, "material_data"):
                    md = self.simulator.material_data.get(code, {}) or {}
                    hist = md.get("historical_demand", []) or []

                hist = list(hist) if isinstance(hist, (list, tuple, np.ndarray)) else []

                mean_demand = float(np.mean(hist)) if len(hist) > 0 else 0.0
                lt_days = float(mat.get("lead_time_days", 0) or 0.0)
                lt_weeks = lt_days / 6.0
                lt_demand = mean_demand * lt_weeks

                ai_ss = float(ai.get("ai_ss", 0) or 0.0)
                rop_calc = lt_demand + ai_ss

                cur_stock = float(mat.get("initial_stock", 0) or 0.0)
                stock_over_rop = (cur_stock / rop_calc) if rop_calc > 0 else 0.0

                # --- NEW: Supplier factor (core uyumlu) ---
                supplier_factor = float(mat.get("supplier_factor_eff", 1.0) or 1.0)
                supplier_factor = max(0.5, min(2.5, supplier_factor))

                supplier_primary = mat.get("supplier_primary", mat.get("supplier_id", ""))
                mix_count = int(mat.get("supplier_mix_count", 0) or 0)

                eff_lt_days = lt_days * supplier_factor


                line += f"    Kontrol: LT={lt_demand:.1f} ROPcalc={rop_calc:.1f} Gap={gap*100:+.1f}% Stock/ROP={stock_over_rop:.2f}\n"
                line += f"    Supplier: factor={supplier_factor:.2f} | EffLT={eff_lt_days:.1f} gün\n"
                line += f"    Supplier: primary={supplier_primary} | mix={mix_count} | factor={supplier_factor:.2f} | EffLT={eff_lt_days:.1f} gün\n"

                if abs(supplier_factor - 1.0) > 1e-6:
                    line += "    ⚠️ Supplier performansı LT'yi etkiliyor.\n"
                
                per_material_lines.append((tail, stockout, line))
                rank_stockout.append((stockout, line))
                rank_overstock.append((stock_over_rop, line))
                rank_gap.append((abs(gap), line))
                


            avg_service = float(np.mean(service_levels)) if service_levels else 0.0
            avg_stockout = float(np.mean(stockouts)) if stockouts else 0.0
            avg_tail = float(np.mean(tail_risks)) if tail_risks else 0.0

            # en riskli/top tail ilk sıraya gelsin
            per_material_lines.sort(key=lambda x: (x[0], x[1]), reverse=True)

            text = "📌 OPTİMİZASYON ANALİZİ\n"
            text += "=" * 70 + "\n"
            text += f"Toplam Malzeme: {total} | Başarılı: {ok}\n\n"
            text += "📈 ÖZET:\n"
            text += f"  • Ortalama Servis: {avg_service*100:.1f}%\n"
            text += f"  • Ortalama Stockout: {avg_stockout*100:.1f}%\n"
            text += f"  • Ortalama Tail Risk: {avg_tail:.3f}\n\n"
            text += "🎯 RİSK DAĞILIMI:\n"
            text += f"  • Yüksek: {high_risk}\n"
            text += f"  • Orta:   {medium_risk}\n"
            text += f"  • Düşük:  {low_risk}\n\n"

            # --- NEW: Top 10 listeleri yazdır ---
            rank_stockout.sort(key=lambda x: x[0], reverse=True)
            rank_gap.sort(key=lambda x: x[0], reverse=True)
            rank_overstock.sort(key=lambda x: x[0], reverse=True)

            text += "🔥 TOP 10 - STOKOUT RİSKİ EN YÜKSEK:\n"
            text += "-" * 70 + "\n"
            for _, line in rank_stockout[:10]:
                text += line + "\n"

            text += "\n📉 TOP 10 - HEDEF SERVİS AÇIĞI EN BÜYÜK (GAP):\n"
            text += "-" * 70 + "\n"
            for _, line in rank_gap[:10]:
                text += line + "\n"

            text += "\n📦 TOP 10 - STOK ŞİŞİRME RİSKİ (Stock/ROP EN YÜKSEK):\n"
            text += "-" * 70 + "\n"
            for _, line in rank_overstock[:10]:
                text += line + "\n"

            # (opsiyonel) önceki genel listeyi de tutmak istiyorsan bırak:
            text += "\n🧾 TÜM MALZEMELER (İLK 30):\n"
            text += "-" * 70 + "\n"
            for _, __, line in per_material_lines[:30]:
                text += line + "\n"


            # ekrana bas
            self.optimization_text.delete("1.0", tk.END)
            self.optimization_text.insert("1.0", text)

            # Analiz içindeki Optimizasyon tabına otomatik geç (varsa)
            if hasattr(self, "analysis_subnotebook") and hasattr(self, "opt_tab"):
                try:
                    self.analysis_subnotebook.select(self.opt_tab)
                except Exception:
                    pass

        except Exception as e:
            print("update_optimization_analysis error:", e)
            import traceback
            traceback.print_exc()

    def update_supplier_analysis(self, progress_cb=None):
        """Tedarikçi performans analizini PAY AĞIRLIKLI (multi-supplier) şekilde günceller."""
        try:
            # 1) Material data (mix bilgisi burada)
            material_data = getattr(self.simulator, "material_data", {}) or {}
            if not material_data:
                print("Supplier analysis: material_data boş")
                return

            # 2) Supplier master (factor vb) - varsa
            supplier_analyzer = getattr(self.simulator, "supplier_analyzer", None)
            supplier_master = {}
            if supplier_analyzer is not None:
                supplier_master = getattr(supplier_analyzer, "supplier_data", {}) or {}

            # 3) PAY ağırlıklı istatistik havuzu
            stats = {}

            def _ensure(sid):
                if sid not in stats:
                    stats[sid] = {
                        "exposure": 0.0,
                        "risk_exposure_sum": 0.0,
                        "materials": set(),
                        "lt_days_sum": 0.0, "lt_days_w": 0.0,
                        "stockout_sum": 0.0, "stockout_w": 0.0,
                        "tail_sum": 0.0, "tail_w": 0.0,
                        "service_sum": 0.0, "service_w": 0.0,
                        "cvar_sum": 0.0, "cvar_w": 0.0,
                        "critical": []
                    }

                return stats[sid]

            # 4) Simulation results varsa riskleri de paylaştır
            sim_results_all = getattr(self.simulator, "simulation_results", {}) or {}

            tuning = getattr(self.simulator, "tuning", None)
            target_sl = 0.95
            if tuning is not None:
                try:
                    target_sl = float(getattr(tuning, "target_service_level", 0.95))
                except:
                    target_sl = 0.95

            items = list(material_data.items())
            n_total = len(items) if items else 1

            def _fast_mean(x, default=0.0):
                if x is None:
                    return float(default)
                # tek sayı
                if isinstance(x, (int, float, np.floating, np.integer)):
                    return float(x)
                # liste/ndarray
                try:
                    if len(x) == 0:
                        return float(default)
                    # çok uzun değilse python sum daha hızlı olabiliyor
                    return float(sum(x) / len(x))
                except:
                    return float(default)
            mat_metrics_cache = {}
            for idx, (code, mat) in enumerate(items, start=1):
                if progress_cb and (idx == 1 or idx % 25 == 0 or idx == n_total):
                    progress_cb((idx / n_total) * 100.0, f"Malzeme taranıyor: {idx}/{n_total} ({code})")
                
                if not isinstance(mat, dict):
                    continue

                # lead time days
                lt_days = float(mat.get("lead_time_days", 0) or 0.0)

                # malzeme risk metrikleri (varsa)
                mmet = mat_metrics_cache.get(code)
                if mmet is None:
                    r = sim_results_all.get(code, None)
                    stockout = tail = service = cvar95 = 0.0
                    if isinstance(r, dict):
                        sim = r.get("simulation_results", {}) or {}
                        stockout = _fast_mean(sim.get("stockout_probability", 0.0), default=0.0)
                        tail = float(r.get("tail_risk", 0.0) or 0.0)
                        service = float(sim.get("service_level_actual", 0.0) or 0.0)
                        cvar95 = float(sim.get("cvar_95", 0.0) or 0.0)
                    mmet = (stockout, tail, service, cvar95)
                    mat_metrics_cache[code] = mmet
                else:
                    stockout, tail, service, cvar95 = mmet

                stockout = 0.0
                tail = 0.0
                service = 0.0
                cvar95 = 0.0

                if isinstance(r, dict):
                    sim = r.get("simulation_results", {}) or {}
                    stockout = _fast_mean(sim.get("stockout_probability", 0.0), default=0.0)
                    tail = float(r.get("tail_risk", 0.0))
                    service = float(sim.get("service_level_actual", 0.0))
                    cvar95 = float(sim.get("cvar_95", 0.0))


                # supplier list
                sup_list = mat.get("suppliers", None)

                if isinstance(sup_list, list) and sup_list:
                    # multi supplier: share ile dağıt
                    for s in sup_list:
                        sid = s.get("supplier_id")
                        share = float(s.get("share", 0) or 0.0)
                        if not sid or share <= 0:
                            continue

                        st = _ensure(sid)
                        st["exposure"] += share
                        # malzeme risk skoru (supplier’a pay ile dağıtılacak)
                        # (servis hedefi tuning’den zaten yukarıda target_sl olarak alınıyor)
                        service_gap = max(0.0, (target_sl - service))  # sadece hedefin altını cezalandır
                        mat_risk_score = (0.70 * stockout) + (0.30 * min(1.0, tail)) + (0.50 * service_gap)

                        # pay ağırlıklı supplier exposure risk
                        st["risk_exposure_sum"] += mat_risk_score * share
                        st["materials"].add(code)

                        # LT ortalaması: pay ağırlıklı
                        st["lt_days_sum"] += lt_days * share
                        st["lt_days_w"] += share

                        # Risk metrikleri: share ile dağıt
                        st["stockout_sum"] += stockout * share
                        st["stockout_w"] += share

                        st["tail_sum"] += tail * share
                        st["tail_w"] += share

                        # kritik listesi: stockout + tail birleşik
                        crit_score = (0.7 * stockout) + (0.3 * min(1.0, tail))
                        st["critical"].append((crit_score, code))

                        st["service_sum"] += service * share
                        st["service_w"] += share

                        st["cvar_sum"] += cvar95 * share
                        st["cvar_w"] += share

                else:
                    # fallback tek supplier
                    sid = mat.get("supplier_id") or mat.get("supplier_primary")
                    if not sid:
                        continue
                    st = _ensure(sid)
                    st["exposure"] += 1.0
                    service_gap = max(0.0, (target_sl - service))
                    mat_risk_score = (0.70 * stockout) + (0.30 * min(1.0, tail)) + (0.50 * service_gap)
                    st["risk_exposure_sum"] += mat_risk_score * 1.0

                    st["materials"].add(code)

                    st["lt_days_sum"] += lt_days
                    st["lt_days_w"] += 1.0

                    st["stockout_sum"] += stockout
                    st["stockout_w"] += 1.0

                    st["tail_sum"] += tail
                    st["tail_w"] += 1.0

                    crit_score = (0.7 * stockout) + (0.3 * min(1.0, tail))
                    st["critical"].append((crit_score, code))

                    st["service_sum"] += service
                    st["service_w"] += 1.0

                    st["cvar_sum"] += cvar95
                    st["cvar_w"] += 1.0

            # 5) Supplier skorları (basit ve anlaşılır)
            # - risk_score: pay ağırlıklı stockout ort.
            # - performance_score: 1 - risk_score (şimdilik); sonra on-time vb. eklenebilir
            rows = []
            for sid, st in stats.items():
                exposure = st["exposure"]
                mat_count = len(st["materials"])

                lt_avg = (st["lt_days_sum"] / st["lt_days_w"]) if st["lt_days_w"] > 0 else 0.0
                risk_score = (st["stockout_sum"] / st["stockout_w"]) if st["stockout_w"] > 0 else 0.0                
                tail_avg = (st["tail_sum"] / st["tail_w"]) if st["tail_w"] > 0 else 0.0
                supplier_risk_score = (st["risk_exposure_sum"] / exposure) if exposure > 0 else 0.0

                # master’dan factor varsa al
                factor = None
                if sid in supplier_master:
                    try:
                        factor = float(supplier_master[sid].get("supplier_factor", None))
                    except:
                        factor = None

                performance_score = max(0.0, min(1.0, 1.0 - risk_score))

                # kritikler
                crit_sorted = sorted(st["critical"], key=lambda x: x[0], reverse=True)
                crit_codes = [c for _, c in crit_sorted[:3]]
                service_avg = (st["service_sum"] / st["service_w"]) if st["service_w"] > 0 else 0.0
                service_gap = service_avg - target_sl
                cvar_avg = (st["cvar_sum"] / st["cvar_w"]) if st["cvar_w"] > 0 else 0.0

                recommendations = []

                # Risk yüksek + exposure yüksek → kritik supplier
                if risk_score > 0.20 and exposure > 1.0:
                    recommendations.append("Alternatif supplier payını artırmayı değerlendir.")

                # Servis gap negatif ve büyük
                if service_gap < -0.10:
                    recommendations.append("Servis seviyesi düşük. Termin ve kapasite görüşmesi önerilir.")

                # Tail risk yüksek
                if tail_avg > 0.7:
                    recommendations.append("Tail risk yüksek. Güvenlik stoğu ve sipariş sıklığı gözden geçirilmeli.")

                # CVaR yüksek
                if cvar_avg > 10000:
                    recommendations.append("Yüksek finansal risk. Stok politikası ve sözleşme şartları incelenmeli.")

                # Supplier factor kötü (örneğin >1.1)
                if factor is not None and factor > 1.10:
                    recommendations.append("Supplier performans faktörü zayıf. SLA iyileştirme önerilir.")

                # Risk düşük + exposure yüksek → stratejik supplier
                if risk_score < 0.08 and exposure > 1.0:
                    recommendations.append("Performans iyi. Pay artırımı stratejik olarak değerlendirilebilir.")

                # Kritik malzeme çoksa
                if len(crit_codes) >= 3:
                    recommendations.append("Birden fazla kritik malzeme var. Supplier bağımlılık analizi önerilir.")

                if not recommendations:
                    recommendations.append("Performans dengeli. Mevcut yapı sürdürülebilir.")

                rows.append({
                    "sid": sid,
                    "exposure": exposure,
                    "mat_count": mat_count,
                    "lt_avg": lt_avg,
                    "risk": risk_score,
                    "risk_skor": supplier_risk_score,
                    "tail": tail_avg,
                    "perf": performance_score,
                    "crit": crit_codes,
                    "factor": factor,
                    "service": service_avg,
                    "gap": service_gap,
                    "cvar": cvar_avg,
                    "recommendations": recommendations
                })

            # --- SRI normalizasyonları için yardımcı ---
            def _minmax_norm(x, xmin, xmax):
                if xmax <= xmin:
                    return 0.0
                return (x - xmin) / (xmax - xmin)

            # 1) min-max için kolonları çek
            cvars = [float(r.get("cvar", 0.0) or 0.0) for r in rows]
            exps  = [float(r.get("exposure", 0.0) or 0.0) for r in rows]
            gaps  = [abs(float(r.get("gap", 0.0) or 0.0)) for r in rows]  # mutlak gap

            cvar_min, cvar_max = (min(cvars), max(cvars)) if cvars else (0.0, 0.0)
            exp_min, exp_max   = (min(exps),  max(exps))  if exps  else (0.0, 0.0)
            gap_min, gap_max   = (min(gaps),  max(gaps))  if gaps  else (0.0, 0.0)

            # 2) SRI hesapla + seviye ata
            for r in rows:
                risk = float(r.get("risk", 0.0) or 0.0)
                tail = float(r.get("tail", 0.0) or 0.0)
                cvar = float(r.get("cvar", 0.0) or 0.0)
                exp  = float(r.get("exposure", 0.0) or 0.0)
                gap_abs = abs(float(r.get("gap", 0.0) or 0.0))

                cvar_n = _minmax_norm(cvar, cvar_min, cvar_max)
                exp_n  = _minmax_norm(exp,  exp_min,  exp_max)
                gap_n  = _minmax_norm(gap_abs, gap_min, gap_max)

                sri = (0.35 * risk) + (0.20 * tail) + (0.20 * gap_n) + (0.15 * cvar_n) + (0.10 * exp_n)
                sri = max(0.0, min(1.0, sri))
                r["sri"] = sri

                if sri >= 0.70:
                    r["sri_level"] = "KRİTİK"
                elif sri >= 0.40:
                    r["sri_level"] = "İZLENMELİ"
                else:
                    r["sri_level"] = "STABİL"

            top_exposure = sorted(rows, key=lambda x: x["exposure"], reverse=True)[:5]

            # 6) Sıralamalar
            best = sorted(rows, key=lambda x: x.get("sri", 0.0))[:5]  # SRI düşük = iyi
            riskiest = sorted(rows, key=lambda x: x.get("sri", 0.0), reverse=True)[:5]

            # 7) Metin raporu
            text = "🏭 TEDARİKÇİ PERFORMANS ANALİZİ (Pay Ağırlıklı)\n"
            text += "=" * 50 + "\n\n"
            text += f"📋 TOPLAM {len(rows)} TEDARİKÇİ ANALİZ EDİLDİ\n"
            text += "(Not: Malzeme sayısı yerine Exposure=Pay toplamı kullanılır)\n\n"

            text += "📦 EXPOSURE TOP 5 (En çok bağımlı olunan tedarikçiler):\n"
            for i, r in enumerate(top_exposure, 1):
                factor_txt = f"{r['factor']:.2f}" if isinstance(r["factor"], (int, float)) else "-"
                text += f"  {i}. {r['sid']}:\n"
                text += f"     • Exposure (Pay): {r['exposure']:.2f}\n"
                text += f"     • Malzeme Sayısı: {r['mat_count']}\n"
                text += f"     • Risk: {r['risk']:.3f} | Servis: {r['service']*100:.1f}% | Gap: {r['gap']*100:+.1f}%\n"
                text += f"     • CVaR95: {r['cvar']:.1f} | Tail: {r['tail']:.3f}\n"
                text += f"     • Supplier Factor: {factor_txt}\n"
            text += "\n"

            text += "🥇 EN İYİ 5 TEDARİKÇİ:\n"
            for i, r in enumerate(best, 1):
                grade = "A" if r["perf"] >= 0.85 else ("B" if r["perf"] >= 0.70 else ("C" if r["perf"] >= 0.55 else "D"))
                factor_txt = f"{r['factor']:.2f}" if isinstance(r["factor"], (int, float)) else "-"
                text += f"  {i}. {r['sid']}:\n"
                text += f"     • Performans Skoru: {r['perf']:.3f} ({grade})\n"
                text += f"     • Risk Skoru: {r['risk']:.3f}\n"
                text += f"     • Ortalama Termin: {r['lt_avg']:.1f} gün\n"
                text += f"     • Exposure (Pay): {r['exposure']:.2f}\n"
                text += f"     • Malzeme Sayısı: {r['mat_count']}\n"
                text += f"     • Supplier Factor: {factor_txt}\n"
                text += f"     • Servis Ort: {r['service']*100:.1f}% | Gap: {r['gap']*100:+.1f}%\n"
                text += f"     • CVaR95 Ort: {r['cvar']:.1f} | Tail Ort: {r['tail']:.3f}\n"
                text += f"     • SRI: {r.get('sri', 0.0):.3f} ({r.get('sri_level', '-')})\n"

                if r.get("recommendations"):
                    text += "     • Öneriler:\n"
                    for rec in r["recommendations"]:
                        text += f"        - {rec}\n"



            text += "\n⚠️ EN RİSKLİ 5 TEDARİKÇİ:\n"
            for i, r in enumerate(riskiest, 1):
                text += f"  {i}. {r['sid']}:\n"
                text += f"     • Risk Skoru: {r['risk']:.3f}\n"
                text += f"     • Performans: {r['perf']:.3f}\n"
                text += f"     • Servis Ort: {r['service']*100:.1f}% | Gap: {r['gap']*100:+.1f}%\n"
                text += f"     • CVaR95 Ort: {r['cvar']:.1f} | Tail Ort: {r['tail']:.3f}\n"
                text += f"     • SRI: {r.get('sri', 0.0):.3f} ({r.get('sri_level', '-')})\n"
                if r.get("recommendations"):
                    text += "     • Öneriler:\n"
                    for rec in r["recommendations"]:
                        text += f"        - {rec}\n"

                text += f"     • Exposure (Pay): {r['exposure']:.2f}\n"
                if r["crit"]:
                    text += f"     • Kritik Malzemeler: {', '.join(r['crit'])}\n"

            text += "\n💡 TEDARİKÇİ YÖNETİMİ ÖNERİLERİ:\n"
            text += "  • Risk skoru yüksek supplier’larda alternatif supplier payını artırmayı düşün.\n"
            text += "  • Exposure yüksek ama performans düşükse (kritik) sözleşme/termin iyileştirme aksiyonu al.\n"

            text += "\n\n🔁 PAY ÖNERİSİ DURUMU:\n"
            rec_all = getattr(self, "supplier_share_recommendations", None) or []
            if rec_all:
                text += f"  • Hazır öneri var: {len(rec_all)} satır (Uygulamak için: 'Pay Önerisini Uygula')\n"
            else:
                text += "  • Öneri yok. Öneri üretmek için: 'Optimizasyon Analizini Güncelle'\n"
                    
            # 8) GUI’ye bas
            if hasattr(self, "supplier_text") and self.supplier_text is not None:
                self.supplier_text.delete("1.0", tk.END)
                self.supplier_text.insert("1.0", text)
            else:
                print(text)            

            self._populate_supplier_table(rows)

            # Optimizasyon analizi sonunda öneri üret
            self.supplier_share_recommendations = self.build_supplier_share_recommendations(min_share=0.10, max_share=0.90)

            # İstersen status/progress text’e yaz
            print("Pay önerileri üretildi:", len(self.supplier_share_recommendations))

            # Supplier sekmesine geç
            if hasattr(self, "analysis_subnotebook") and hasattr(self, "supplier_tab"):
                try:
                    self.analysis_subnotebook.select(self.supplier_tab)
                except:
                    pass


        except Exception as e:
            print("update_supplier_analysis error:", e)
            import traceback
            traceback.print_exc()

    def run_supplier_analysis_async(self):
        t = threading.Thread(target=self._run_supplier_analysis_job, daemon=True)
        t.start()

    def _run_supplier_analysis_job(self):
        try:
            self._set_progress(0, "Tedarikçi analizi başlıyor...")
            self.update_supplier_analysis(progress_cb=self._set_progress)  # fonksiyonu buna göre güncelle
            self._set_progress(100, "Tamamlandı")
        except Exception as e:
            self._set_progress(0, f"Hata: {e}")
            raise

    def _set_progress(self, pct: float, msg: str = ""):
        def _ui():
            try:
                self.global_progress_var.set(float(pct))
                if msg:
                    self.global_progress_label_var.set(msg)
                self.root.update_idletasks()
            except:
                pass
        self.root.after(0, _ui)

    def update_supplier_analysis_async(self):
        t = threading.Thread(target=self._update_supplier_analysis_job, daemon=True)
        t.start()

    def _update_supplier_analysis_job(self):
        try:
            # progress'i sıfırla
            if hasattr(self, "_set_progress"):
                self._set_progress(0, "Tedarikçi analizi başlıyor...")
            self.update_supplier_analysis(progress_cb=getattr(self, "_set_progress", None))
            if hasattr(self, "_set_progress"):
                self._set_progress(100, "Tamamlandı")
        except Exception as e:
            if hasattr(self, "_set_progress"):
                self._set_progress(0, f"Hata: {e}")
            raise

    def build_supplier_share_recommendations(self, min_share=0.10, max_share=0.90, change_threshold=0.05, risk_epsilon=1e-6):
        """
        Multi-supplier materyaller için pay (share) önerisi üretir.
        - Daha düşük riskli supplier'a daha fazla pay verir.
        - change_threshold: toplam pay değişimi çok küçükse öneri üretme.
        """
        # Scenario mode açıksa, yeni motoru kullan
        try:
            use_scenario = bool(self.use_scenario_optimizer.get())
        except:
            use_scenario = False

        if use_scenario and hasattr(self.simulator, "optimize_supplier_shares_for_material_scenario"):
            return self.build_supplier_share_recommendations_scenario(min_share=min_share, max_share=max_share)
        
        material_data = getattr(self.simulator, "material_data", {}) or {}
        sim_results_all = getattr(self.simulator, "simulation_results", {}) or {}

        tuning = getattr(self.simulator, "tuning", None)
        target_sl = 0.95
        if tuning is not None:
            try:
                target_sl = float(getattr(tuning, "target_service_level", 0.95))
            except:
                target_sl = 0.95

        def material_risk_components(code: str):
            r = sim_results_all.get(code, {}) if isinstance(sim_results_all, dict) else {}
            sim = r.get("simulation_results", {}) if isinstance(r, dict) else {}

            stockout = float(np.mean(sim.get("stockout_probability", [0.0])))
            tail = float(r.get("tail_risk", 0.0))
            service = float(sim.get("service_level_actual", 0.0))
            service_gap = max(0.0, target_sl - service)
            cvar = float(sim.get("cvar_95", 0.0))

            # tek bir risk skoruna indirgeme (istersen ağırlıkları tuning'e bağlarız)
            risk_score = (0.70 * stockout) + (0.30 * min(1.0, tail)) + (0.50 * service_gap)
            return risk_score, stockout, tail, service, service_gap, cvar

        rec_rows = []

        for code, mat in material_data.items():
            if not isinstance(mat, dict):
                continue

            sup_list = mat.get("suppliers", None)
            if not (isinstance(sup_list, list) and len(sup_list) >= 2):
                continue

            # mevcut risk metrikleri (malzeme bazlı)
            risk_score, stockout, tail, service, service_gap, cvar = material_risk_components(code)

            # supplier factor'lara göre supplier risk ayır: factor kötü ise risk artar
            # (core zaten factor üretiyor; burada öneri için kullanıyoruz)
            supplier_entries = []
            for s in sup_list:
                sid = s.get("supplier_id")
                share = float(s.get("share", 0) or 0.0)
                if not sid or share <= 0:
                    continue

                # supplier_factor_eff varsa onu kullan, yoksa 1.0
                # mat içinde supplier_factor_eff veya supplier_factors map varsa oradan alırız
                factor_eff = 1.0
                if "supplier_factor_eff" in mat:
                    try:
                        factor_eff = float(mat.get("supplier_factor_eff") or 1.0)
                    except:
                        factor_eff = 1.0

                # supplier'a özel factor map varsa daha iyi:
                factors_map = mat.get("supplier_factors", None)
                if isinstance(factors_map, dict) and sid in factors_map:
                    try:
                        factor_eff = float(factors_map.get(sid) or factor_eff)
                    except:
                        pass

                # supplier-specific risk: malzeme riski * supplier factor
                # factor >1 ise daha riskli (LT uzuyor)
                supplier_risk = risk_score * max(0.5, min(2.5, factor_eff))

                supplier_entries.append({
                    "supplier_id": sid,
                    "share_current": share,
                    "factor_eff": factor_eff,
                    "risk": supplier_risk
                })

            if len(supplier_entries) < 2:
                continue

            # Risk ile ters orantılı hedef pay
            # w_i = 1 / (risk_i + eps)
            weights = []
            for e in supplier_entries:
                w = 1.0 / (e["risk"] + risk_epsilon)
                weights.append(w)

            wsum = sum(weights) if sum(weights) > 0 else 1.0
            raw_shares = [w / wsum for w in weights]

            # min/max clamp + normalize
            clamped = []
            for sh in raw_shares:
                clamped.append(max(min_share, min(max_share, sh)))

            # normalize to 1
            ssum = sum(clamped) if sum(clamped) > 0 else 1.0
            clamped = [sh / ssum for sh in clamped]

            # değişim büyüklüğü kontrolü
            total_change = 0.0
            for e, new_sh in zip(supplier_entries, clamped):
                total_change += abs(new_sh - e["share_current"])

            if total_change < change_threshold:
                continue

            # satır üret
            for e, new_sh in zip(supplier_entries, clamped):
                rec_rows.append({
                    "Material_Code": code,
                    "Supplier_ID": e["supplier_id"],
                    "Share_Current": round(e["share_current"], 3),
                    "Share_Recommended": round(new_sh, 3),
                    "Delta": round(new_sh - e["share_current"], 3),
                    "Supplier_Factor": round(float(e["factor_eff"]), 3),
                    "RiskScore_Material": round(risk_score, 4),
                    "RiskScore_SupplierAdj": round(e["risk"], 4),
                    "StockoutProb": round(stockout, 4),
                    "TailRisk": round(tail, 4),
                    "ServiceLevel": round(service, 4),
                    "ServiceGap": round(service_gap, 4),
                    "CVaR95": round(cvar, 2),
                })

        return rec_rows

    def build_supplier_share_recommendations_scenario(self, min_share=0.10, max_share=0.90):
        """
        Faz 2.2: Scenario optimizer bazlı pay önerileri.
        Çıktı: rec_rows (export ve apply için)
        """
        material_data = getattr(self.simulator, "material_data", {}) or {}
        rec_rows = []

        # default weights (istersen UI'a açarız)
        weights = {"wr": 0.45, "wc": 0.25, "wh": 0.15, "ws": 0.15}

        for code, mat in material_data.items():
            sups = mat.get("suppliers")
            if not (isinstance(sups, list) and len(sups) >= 2):
                continue

            best_map, best_score, base_score = self.simulator.optimize_supplier_shares_for_material_scenario(
                code,
                min_share=min_share, max_share=max_share,
                delta_min=0.02, delta_max=0.15, delta_step=0.01,
                weights=weights
            )
            if not best_map or not best_score or not base_score:
                continue

            # iyileşme yoksa pas geç
            if best_score["J"] >= base_score["J"] - 1e-9:
                continue

            current_map = {str(s.get("supplier_id")): float(s.get("share", 0.0) or 0.0) for s in sups}

            for sid, cur in current_map.items():
                new = float(best_map.get(sid, cur))
                rec_rows.append({
                    "Material_Code": code,
                    "Supplier_ID": sid,
                    "Share_Current": round(cur, 3),
                    "Share_Recommended": round(new, 3),
                    "Delta": round(new - cur, 3),

                    "J_Base": round(base_score["J"], 6),
                    "J_Best": round(best_score["J"], 6),
                    "Risk_Base": round(base_score["risk"], 6),
                    "Risk_Best": round(best_score["risk"], 6),
                    "Cost_Base": round(base_score["purchase_cost"], 4),
                    "Cost_Best": round(best_score["purchase_cost"], 4),
                    "Holding_Base": round(base_score["holding_cost"], 4),
                    "Holding_Best": round(best_score["holding_cost"], 4),
                    "Service_Base": round(base_score["service"], 4),
                    "Service_Best": round(best_score["service"], 4),
                    "Gap_Base": round(base_score["service_gap"], 4),
                    "Gap_Best": round(best_score["service_gap"], 4),
                    "Stockout_Base": round(base_score["stockout"], 4),
                    "Stockout_Best": round(best_score["stockout"], 4),
                    "Tail_Base": round(base_score["tail"], 4),
                    "Tail_Best": round(best_score["tail"], 4),
                })

        return rec_rows

    def _populate_supplier_table(self, rows):
        """Supplier Treeview'i rows datasıyla doldurur."""
        if not hasattr(self, "supplier_tree") or self.supplier_tree is None:
            return

        # temizle
        for item in self.supplier_tree.get_children():
            self.supplier_tree.delete(item)

        self._supplier_row_map = {}
        self._supplier_detail_map = {}

        # exposure'a göre sırala (varsayılan)
        rows_sorted = sorted(rows, key=lambda x: x.get("exposure", 0.0), reverse=True)

        for r in rows_sorted:
            sid = r.get("sid", "")
            exposure = float(r.get("exposure", 0.0) or 0.0)
            risk = float(r.get("risk", 0.0) or 0.0)
            service = float(r.get("service", 0.0) or 0.0)
            gap = float(r.get("gap", 0.0) or 0.0)
            cvar = float(r.get("cvar", 0.0) or 0.0)
            tail = float(r.get("tail", 0.0) or 0.0)
            factor = r.get("factor", None)
            sri = float(r.get("sri", 0.0) or 0.0)
            sri_level = r.get("sri_level", "")
            mat_count = int(r.get("mat_count", 0) or 0)

            factor_txt = f"{float(factor):.2f}" if isinstance(factor, (int, float)) else "-"

            values = (
                sid,
                f"{exposure:.2f}",
                f"{risk:.3f}",
                f"{service*100:.1f}%",
                f"{gap*100:+.1f}%",
                f"{cvar:.1f}",
                f"{tail:.3f}",
                f"{sri:.3f}", 
                f"{sri_level}",
                factor_txt,
                str(mat_count),
            )

            item_id = self.supplier_tree.insert("", "end", values=values)
            self._supplier_row_map[item_id] = sid
            self._supplier_detail_map[sid] = r

    def _on_supplier_row_double_click(self, event=None):
        """Supplier tablosunda çift tık: kritik malzemeleri popup'ta göster."""
        if not hasattr(self, "supplier_tree"):
            return

        row_id = self.supplier_tree.identify_row(event.y) if event is not None else None
        if not row_id:
            return

        sid = self._supplier_row_map.get(row_id)
        if not sid:
            return

        detail = self._supplier_detail_map.get(sid, {}) or {}
        crit = detail.get("crit", []) or []

        # popup
        win = tk.Toplevel(self.root)
        win.title(f"Kritik Malzemeler - {sid}")
        win.geometry("700x380")

        txt = tk.Text(win, wrap="word")
        txt.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        txt.insert("end", f"TEDARİKÇİ: {sid}\n")
        txt.insert("end", "-" * 60 + "\n")
        txt.insert("end", f"Exposure: {detail.get('exposure', 0):.2f}\n")
        txt.insert("end", f"Risk: {detail.get('risk', 0):.3f}\n")
        txt.insert("end", f"Servis: {detail.get('service', 0)*100:.1f}% | Gap: {detail.get('gap', 0)*100:+.1f}%\n")
        txt.insert("end", f"CVaR95: {detail.get('cvar', 0):.1f} | Tail: {detail.get('tail', 0):.3f}\n\n")

        if not crit:
            txt.insert("end", "Kritik malzeme bulunamadı.\n")
        else:
            txt.insert("end", "Kritik Malzemeler (Top 10):\n")
            # crit bazen list[str] bazen list[(score, code)] olabilir; ikisini de handle edelim
            if crit and isinstance(crit[0], (tuple, list)) and len(crit[0]) == 2:
                crit_sorted = sorted(crit, key=lambda x: x[0], reverse=True)[:10]
                for score, code in crit_sorted:
                    txt.insert("end", f"  • {code} (score={float(score):.3f})\n")
            else:
                for code in crit[:10]:
                    txt.insert("end", f"  • {code}\n")

        txt.config(state="disabled")

    def update_status(self, message):
        """Durum güncelle (thread-safe)."""
        ts = datetime.now().strftime('%H:%M:%S')
        # _set_status hem alttaki status_var'ı hem global progress label'ı günceller
        self._set_status(f"{ts} - {message}")

    def get_optimization_recommendations(self, material_code, simulation_result):
        """Optimizasyon önerileri oluştur"""
        
        recommendations = []
        
        # 1. Safety Stock Artırımı
        current_service = simulation_result['simulation_results']['service_level_actual']
        ai_ss = simulation_result['ai_analysis']['ai_ss']
        
        if current_service < 0.95:
            # AI öğrenme güncellemesi varsa onu kullan
            if 'ai_learning_update' in simulation_result and simulation_result['ai_learning_update']:
                ai_update = simulation_result['ai_learning_update']
                recommended_ss = ai_update.get('recommended_ss', ai_ss * 1.15)
            else:
                recommended_ss = ai_ss * 1.15
            
            recommendations.append({
                'type': 'safety_stock',
                'current': ai_ss,
                'recommended': recommended_ss,
                'increase_percent': ((recommended_ss - ai_ss) / (ai_ss + 1e-10)) * 100,
                'reason': f'Servis seviyesini %{current_service*100:.1f} → %95 çıkarmak için',
                'expected_impact': 'Stok tükenme olasılığı %15-20 azalacak'
            })
        
        # 2. EOQ Optimizasyonu
        current_eoq = simulation_result['material_info']['eoq']
        mean_demand = np.mean(simulation_result['material_info']['historical_demand'])
        
        if current_eoq < mean_demand * 3:  # 3 haftadan az
            recommended_eoq = mean_demand * 4  # 4 haftalık talep
            recommendations.append({
                'type': 'eoq',
                'current': current_eoq,
                'recommended': recommended_eoq,
                'increase_percent': ((recommended_eoq - current_eoq) / (current_eoq + 1e-10)) * 100,
                'reason': 'EOQ çok küçük, sık sipariş maliyeti yüksek',
                'expected_impact': 'Sipariş sayısı %25 azalacak, toplam maliyet düşecek'
            })
        
        # 3. Başlangıç Stok Optimizasyonu
        initial_stock = simulation_result['material_info']['initial_stock']
        rop = simulation_result.get('ai_learning_update', {}).get('recommended_ss', ai_ss * 1.5)
        
        if initial_stock < rop * 0.5:
            recommended_stock = rop * 0.8
            recommendations.append({
                'type': 'initial_stock',
                'current': initial_stock,
                'recommended': recommended_stock,
                'increase_percent': ((recommended_stock - initial_stock) / (initial_stock + 1e-10)) * 100,
                'reason': 'Başlangıç stoku ROP değerinin çok altında',
                'expected_impact': 'İlk ay servis seviyesi %30 artacak'
            })
        
        return recommendations

    def _show_simulation_results(self, material_code, result):
        """Simülasyon sonuçlarını göster - KRİTİK UYARILAR EKLENDİ"""
        
        if not result:
            text = f"❌ {material_code} için simülasyon sonuçları bulunamadı!"
            risk_txt = "DÜŞÜK" if stockout_prob < 0.05 else ("ORTA" if stockout_prob < 0.15 else "YÜKSEK")
            summary = (
                f"📌 ÖZET: {material_code}\n"
                f"Servis: {service_level*100:.1f}% | Stockout: {stockout_prob*100:.1f}% | "
                f"CVaR95: {sim_results.get('cvar_95', 0):.1f} | Risk: {risk_txt}\n"
            )

            self._set_result_texts(summary_text=summary, detail_text=text)
            return
        
        # ---- KRİTİK UYARILAR ----
        warnings_list = []
        material = result['material_info']
        sim_results = result['simulation_results']
        
        if material['initial_stock'] == 0:
            warnings_list.append("⚠️ KRİTİK: Başlangıç stoğu SIFIR! Acilen stok girişi yapılmalı.")
        
        stockout_prob = np.mean(sim_results.get('stockout_probability', [0]))
        if stockout_prob > 0.15:
            warnings_list.append(f"⚠️ YÜKSEK RİSK: Stok tükenme olasılığı %{stockout_prob*100:.1f} (hedef %5)")
        elif stockout_prob > 0.10:
            warnings_list.append(f"⚠️ ORTA RİSK: Stok tükenme olasılığı %{stockout_prob*100:.1f} (hedef %5)")
        
        tail_risk = result.get('tail_risk', 0)
        if tail_risk > 0.7:
            warnings_list.append(f"⚠️ ÇOK YÜKSEK TAİL RİSK: {tail_risk:.2f} - Aşırı shortage riski var!")
        elif tail_risk > 0.5:
            warnings_list.append(f"⚠️ YÜKSEK TAİL RİSK: {tail_risk:.2f}")
        
        service_level = sim_results.get('service_level_actual', 0)
        if service_level < 0.85:
            warnings_list.append(f"⚠️ KRİTİK SERVİS SEVİYESİ: %{service_level*100:.1f} (hedef %95)")
        
        # ---- RAPOR METNİ OLUŞTUR ----
        text = f"📊 DETAYLI SIMÜLASYON RAPORU: {material_code}\n"
        text += "=" * 70 + "\n\n"
        
        if warnings_list:
            text += "🚨 KRİTİK UYARILAR:\n"
            for warning in warnings_list:
                text += f"  {warning}\n"
            text += "\n" + "=" * 70 + "\n\n"
        
        # Malzeme Bilgileri
        text += f"📦 MALZEME BİLGİLERİ:\n"
        text += f"  • Kod: {material_code}\n"
        text += f"  • Açıklama: {result['material_info']['description']}\n"
        text += f"  • Grup: {result['material_info']['group']}\n"
        text += f"  • Başlangıç Stok: {result['material_info']['initial_stock']}\n"
        text += f"  • Lead Time: {result['material_info']['lead_time_days']} gün\n"
        text += f"  • Mevcut EOQ: {result['material_info']['eoq']}\n\n"
        
        # Simülasyon Performansı
        sim_results = result['simulation_results']
        service_level = sim_results.get('service_level_actual', 0)
        stockout_prob = np.mean(sim_results.get('stockout_probability', [0]))
        self._update_model_usage_panel(sim_results)

        text += f"📈 SIMÜLASYON PERFORMANSI:\n"
        text += f"  • Servis Seviyesi: {service_level:.3f} "
        text += f"(%{service_level*100:.1f})\n"
        text += f"  • Stok Tükenme Olasılığı: {stockout_prob:.3f}\n"
        text += f"  • CVaR (95%): {sim_results.get('cvar_95', 0):.1f}\n"
        text += f"  • Ortalama Stok: {np.mean(sim_results.get('avg_stock', [0])):.1f}\n"
        text += f"  • Maksimum Açık: {np.max(sim_results.get('expected_shortage', [0])):.1f}\n\n"
        
        # AI Analizi
        ai_analysis = result['ai_analysis']
        text += f"🤖 AI ANALİZİ:\n"
        text += f"  • Pattern: {ai_analysis.get('pattern', 'STANDART')}\n"
        text += f"  • Safety Stock: {ai_analysis.get('ai_ss', 0):.1f}\n"
        text += f"  • CV: {ai_analysis.get('cv', 0):.3f}\n"
        text += f"  • Zero Ratio: {ai_analysis.get('zero_ratio', 0):.3f}\n\n"
        
        # Rejim Analizi
        if 'regime_analysis' in result:
            regime = result['regime_analysis']
            text += f"🔄 REJİM ANALİZİ:\n"
            text += f"  • Mevcut Rejim: {regime.get('name', 'Normal')}\n"
            text += f"  • Talep Çarpanı: {regime.get('demand_multiplier', 1.0)}\n"
            text += f"  • Volatilite Çarpanı: {regime.get('volatility_multiplier', 1.0)}\n\n"
        
        # Copula Analizi
        if 'copula_analysis' in result:
            copula = result['copula_analysis']
            text += f"📊 COPULA ANALİZİ:\n"
            text += f"  • Talep-Lead Time Korelasyonu: {copula.get('correlation', 0.7):.3f}\n\n"
        
        # AI Öğrenme Güncellemesi
        if 'ai_learning_update' in result and result['ai_learning_update']:
            ai_update = result['ai_learning_update']
            text += f"🧠 AI ÖĞRENME GÜNCELLEMESİ:\n"
            text += f"  • Eski Çarpan: {ai_update.get('old_multiplier', 1.0):.3f}\n"
            text += f"  • Yeni Çarpan: {ai_update.get('new_multiplier', 1.0):.3f}\n"
            text += f"  • Değişim: {ai_update.get('adjustment', 0):+.1f}%\n"
            text += f"  • Mevcut SS: {ai_update.get('current_ss', 0):.1f}\n"
            text += f"  • Önerilen SS: {ai_update.get('recommended_ss', 0):.1f}\n"
            text += f"  • Nedeni: {ai_update.get('reason', '')}\n"
            text += f"  • Aksiyon: {ai_update.get('action', '')}\n\n"
        
        # Risk Değerlendirmesi
        if stockout_prob < 0.05:
            risk_level = 'DÜŞÜK'
        elif stockout_prob < 0.15:
            risk_level = 'ORTA'
        else:
            risk_level = 'YÜKSEK'
        
        text += f"⚠️ RİSK DEĞERLENDİRMESİ:\n"
        text += f"  • Seviye: {risk_level}\n"
        text += f"  • Stok Tükenme Olasılığı: {stockout_prob:.3f}\n"
        text += f"  • CVaR (95%): {sim_results.get('cvar_95', 0):.1f}\n"
        text += f"  • Tail Risk: {result.get('tail_risk', 0):.3f}\n\n"
        
        # Optimizasyon Önerileri
        recommendations = self.get_optimization_recommendations(material_code, result)
        if recommendations:
            text += f"💡 OPTİMİZASYON ÖNERİLERİ:\n"
            for i, rec in enumerate(recommendations, 1):
                text += f"  {i}. {rec['type'].upper()}:\n"
                text += f"     • Mevcut: {rec['current']:.1f}\n"
                text += f"     • Önerilen: {rec['recommended']:.1f}\n"
                text += f"     • Artış: {rec['increase_percent']:.1f}%\n"
                text += f"     • Nedeni: {rec['reason']}\n"
                text += f"     • Beklenen Etki: {rec['expected_impact']}\n"
            text += "\n"
        
        # Sonraki Adımlar
        text += f"🎯 SONRAKİ ADIMLAR:\n"
        text += f"  • 1. AI önerilen Safety Stock değerini uygula\n"
        text += f"  • 2. EOQ değerini optimize et\n"
        text += f"  • 3. Başlangıç stok seviyesini gözden geçir\n"
        text += f"  • 4. 1 ay sonra simülasyonu tekrarla\n"
        
        text += f"\n📅 Rapor Tarihi: {datetime.now().strftime('%d.%m.%Y %H:%M')}"
        text += f"\n" + "=" * 70

        # --- NEW: Özet sekmesi varsa doldur (Tekli simülasyon) ---
        if hasattr(self, "summary_text") and self.summary_text is not None:
            cvar = sim_results.get('cvar_95', 0)
            risk_txt = "DÜŞÜK" if stockout_prob < 0.05 else ("ORTA" if stockout_prob < 0.15 else "YÜKSEK")

            summary = (
                f"📌 ÖZET: {material_code}\n"
                f"Servis: {service_level*100:.1f}% | "
                f"Stockout: {stockout_prob*100:.1f}% | "
                f"CVaR95: {cvar:.1f} | "
                f"Risk: {risk_txt}\n"
            )
            self.summary_text.delete(1.0, tk.END)
            self.summary_text.insert(1.0, summary)

        self.results_text.delete(1.0, tk.END)
        self.results_text.insert(1.0, text)

        # Öneri butonu ekle
        self.add_recommendation_button(material_code, result)
        self.refresh_analysis_table()

    def create_analytical_dashboard_gui(self):
        """Analitik dashboard oluştur"""
        if not hasattr(self.simulator, 'simulation_results') or not self.simulator.simulation_results:
            messagebox.showwarning("Uyarı", "Önce simülasyon çalıştırın!")
            return
        
        output_dir = filedialog.askdirectory(title="Dashboard'u kaydetmek için klasör seçin")
        if not output_dir:
            return
        
        try:
            success = self.simulator.create_analytical_dashboard(output_dir)
            if success:
                messagebox.showinfo("Başarılı", f"Analitik dashboard oluşturuldu!\n{output_dir}")
            else:
                messagebox.showwarning("Uyarı", "Dashboard oluşturulamadı!")
        except Exception as e:
            messagebox.showerror("Hata", f"Dashboard oluşturma hatası: {str(e)}")

    
        """Tüm görselleri ve dashboard'u oluştur"""
        if not hasattr(self.simulator, 'simulation_results') or not self.simulator.simulation_results:
            messagebox.showwarning("Uyarı", "Önce simülasyon çalıştırın!")
            return
        
        output_dir = filedialog.askdirectory(title="Görselleri kaydetmek için klasör seçin")
        if not output_dir:
            return
        
        # Progress dialog
        progress_dialog = tk.Toplevel(self.root)
        progress_dialog.title("Görsel Oluşturma İlerlemesi")
        progress_dialog.geometry("400x150")
        
        progress_var = tk.DoubleVar()
        progress_bar = ttk.Progressbar(progress_dialog, variable=progress_var, maximum=100)
        progress_bar.pack(fill=tk.X, padx=20, pady=20)
        
        progress_label = ttk.Label(progress_dialog, text="Hazırlanıyor...")
        progress_label.pack(pady=10)
        
        def update_progress(current, total, message):
            progress = (current / total) * 100
            progress_var.set(progress)
            progress_label.config(text=f"{message} ({current}/{total} - {progress:.1f}%)")
            progress_dialog.update()
        
        def worker():
            try:
                materials = list(self.simulator.simulation_results.keys())
                total_steps = len(materials) + 2  # Her malzeme + dashboard
                
                # 1. Bireysel görseller
                for i, material_code in enumerate(materials, 1):
                    update_progress(i, total_steps, "Bireysel görseller oluşturuluyor")
                    try:
                        self.simulator.create_visualizations(material_code, output_dir)
                    except:
                        pass
                
                # 2. Dashboard
                update_progress(len(materials) + 1, total_steps, "Analitik dashboard oluşturuluyor")
                self.simulator.create_analytical_dashboard(output_dir)
                
                # 3. Tamamlandı
                update_progress(total_steps, total_steps, "Tamamlandı")
                
                progress_dialog.after(1000, progress_dialog.destroy)
                self.root.after(0, lambda: messagebox.showinfo("Başarılı",
                    f"Tüm görseller ve dashboard oluşturuldu!\n{output_dir}\n\n"
                    f"Toplam {len(materials)} malzeme işlendi."))
                
            except Exception as e:
                progress_dialog.after(0, progress_dialog.destroy)
                self.root.after(0, lambda: messagebox.showerror("Hata",
                    f"Görsel oluşturma hatası: {str(e)}"))
        
        threading.Thread(target=worker, daemon=True).start()
        progress_dialog.transient(self.root)
        progress_dialog.grab_set()

    def show_last_recommendations(self):
        """Son simülasyon önerilerini göster"""
        if not hasattr(self.simulator, 'simulation_results') or not self.simulator.simulation_results:
            messagebox.showwarning("Uyarı", "Önce simülasyon çalıştırın!")
            return
        
        # Malzeme seçimi için dialog
        materials = list(self.simulator.simulation_results.keys())
        
        if not materials:
            messagebox.showwarning("Uyarı", "Simülasyon sonucu bulunamadı!")
            return
        
        dialog = tk.Toplevel(self.root)
        dialog.title("Son Simülasyon Önerileri")
        dialog.geometry("400x300")
        
        # Liste kutusu
        listbox = tk.Listbox(dialog, selectmode=tk.SINGLE, font=('Arial', 10))
        listbox.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        for material in materials[:50]:  # İlk 50'yi göster
            result = self.simulator.simulation_results[material]
            service_level = result['simulation_results'].get('service_level_actual', 0)
            stockout_prob = np.mean(result['simulation_results'].get('stockout_probability', [0]))
            display_text = f"{material[:15]}... - Servis: %{service_level*100:.1f} - Risk: %{stockout_prob*100:.1f}"
            listbox.insert(tk.END, display_text)
        
        selected = [None]
        
        def on_select():
            selection = listbox.curselection()
            if selection:
                selected[0] = materials[selection[0]]
                dialog.destroy()
        
        # Butonlar
        button_frame = ttk.Frame(dialog)
        button_frame.pack(fill=tk.X, padx=10, pady=10)
        
        ttk.Button(button_frame, text="Önerileri Göster", command=on_select).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="İptal", command=dialog.destroy).pack(side=tk.LEFT, padx=5)
        
        dialog.transient(self.root)
        dialog.grab_set()
        self.root.wait_window(dialog)
        
        if selected[0]:
            self.show_user_recommendations(selected[0], self.simulator.simulation_results[selected[0]])

    def show_high_risk_recommendations(self):
        """Riskli malzemeler için önerileri göster"""
        if not hasattr(self.simulator, 'simulation_results') or not self.simulator.simulation_results:
            messagebox.showwarning("Uyarı", "Önce simülasyon çalıştırın!")
            return
        
        high_risk_materials = []
        
        for material_code, result in self.simulator.simulation_results.items():
            if not result:
                continue
            
            # Risk kriterleri
            service_level = result['simulation_results'].get('service_level_actual', 0)
            stockout_prob = np.mean(result['simulation_results'].get('stockout_probability', [0]))
            tail_risk = result.get('tail_risk', 0)
            
            # Yüksek risk kriterleri
            if (service_level < 0.90 or 
                stockout_prob > 0.10 or 
                tail_risk > 0.7):
                
                risk_score = (0.90 - service_level) * 10 + stockout_prob * 5 + tail_risk * 3
                
                high_risk_materials.append({
                    'code': material_code,
                    'service_level': service_level,
                    'stockout_prob': stockout_prob,
                    'tail_risk': tail_risk,
                    'risk_score': risk_score
                })
        
        if not high_risk_materials:
            messagebox.showinfo("Bilgi", "Yüksek riskli malzeme bulunamadı!")
            return
        
        # Risk sırasına göre sırala
        high_risk_materials.sort(key=lambda x: x['risk_score'], reverse=True)
        
        # Dialog penceresi
        dialog = tk.Toplevel(self.root)
        dialog.title("Yüksek Riskli Malzemeler")
        dialog.geometry("600x400")
        
        # Başlık
        title_label = ttk.Label(dialog, text="⚠️ YÜKSEK RİSKLİ MALZEMELER", 
                            font=('Arial', 12, 'bold'))
        title_label.pack(pady=10)
        
        # Treeview
        tree_frame = ttk.Frame(dialog)
        tree_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        columns = ('Malzeme', 'Servis', 'Stok Tükenme', 'Tail Risk', 'Risk Skoru')
        tree = ttk.Treeview(tree_frame, columns=columns, show='headings', height=15)
        
        for col in columns:
            tree.heading(col, text=col)
            tree.column(col, width=100)
        
        tree.column('Malzeme', width=150)
        
        # Verileri ekle
        for material in high_risk_materials[:20]:  # İlk 20'yi göster
            tree.insert('', 'end', values=(
                material['code'][:15] + '...',
                f"%{material['service_level']*100:.1f}",
                f"%{material['stockout_prob']*100:.1f}",
                f"{material['tail_risk']:.2f}",
                f"{material['risk_score']:.1f}"
            ))
        
        # Scrollbar
        vsb = ttk.Scrollbar(tree_frame, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=vsb.set)
        
        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Butonlar
        button_frame = ttk.Frame(dialog)
        button_frame.pack(fill=tk.X, padx=10, pady=10)
        
        def show_selected():
            selection = tree.selection()
            if selection:
                item = tree.item(selection[0])
                material_code = high_risk_materials[int(selection[0][1:])-1]['code']
                result = self.simulator.simulation_results[material_code]
                dialog.destroy()
                self.show_user_recommendations(material_code, result)
        
        ttk.Button(button_frame, text="Seçileni Göster", 
                command=show_selected).pack(side=tk.LEFT, padx=5)
        
        ttk.Button(button_frame, text="Kapat", 
                command=dialog.destroy).pack(side=tk.RIGHT, padx=5)
        
        dialog.transient(self.root)
        dialog.grab_set()

    def _apply_tuning_from_gui(self):
        t = self.simulator.tuning

        # örnek okumalar
        t.target_service_level = float(self.entry_target_service.get())
        t.max_service_level = float(self.entry_max_service.get())
        t.tail_risk_factor = float(self.entry_tail_risk.get())
        t.tail_risk_max = float(self.entry_tail_risk_max.get())

        t.winsorize_p = float(self.entry_winsorize.get())
        t.max_eoq_coverage_weeks = float(self.entry_eoq_cov.get())
        t.max_initial_stock_coverage_weeks = float(self.entry_init_cov.get())
        t.adaptive_rop_max_multiplier = float(self.entry_adaptive_rop_max.get())

        t.clamp()

        # monte carlo da aynı tuning'i görsün
        self.simulator.monte_carlo.tuning = t

        # kullanıcıya göster
        self.status_var.set("Tuning parametreleri uygulandı (clamp edildi).")

    def _build_tuning_panel(self, parent):
        """Tuning ayarları panelini oluşturur (ideal aralık + kısa açıklama ile)."""
        # Not: simulator.tuning Sim_Stok_Core tarafında var
        t = getattr(self.simulator, "tuning", None)
        if t is None:
            return  # tuning yoksa panel açma

        tuning_frame = ttk.LabelFrame(parent, text="Tuning Ayarları (Güvenli Aralıklar)", padding=10)
        tuning_frame.pack(fill=tk.X, pady=(0, 10))

        # UI entry saklama
        self._tuning_entries = {}

        # --- NEW: Tuning Preset Seçimi (row=0) ---
        self.tuning_preset_var = tk.StringVar(value="Normal")

        preset_row = ttk.Frame(tuning_frame)
        preset_row.grid(row=0, column=0, columnspan=3, sticky="w", padx=6, pady=(0, 8))

        ttk.Label(preset_row, text="Preset:").pack(side=tk.LEFT)
        preset_combo = ttk.Combobox(
            preset_row,
            textvariable=self.tuning_preset_var,
            state="readonly",
            width=18,
            values=("Normal", "Servis Odaklı", "Maliyet Odaklı")
        )
        preset_combo.pack(side=tk.LEFT, padx=6)

        ttk.Button(preset_row, text="Preset Uygula", command=self.apply_tuning_preset).pack(side=tk.LEFT, padx=6)


        # Gösterilecek alanlar (sırayla)
        fields = [
            ("Hedef Servis Seviyesi", "target_service_level", "ideal: 0.93 – 0.97"),
            ("Servis Seviyesi Tavan", "max_service_level", "ideal: 0.95 – 0.99 (öneri: 0.97)"),
            ("Tail Risk (ana)", "tail_risk_factor", "ideal: 1.10 – 1.60"),
            ("Tail Risk Max", "tail_risk_max", "ideal: 1.40 – 1.80"),
            ("Outlier Winsorize p", "winsorize_p", "ideal: 0.90 – 0.98"),
            ("EOQ Max Coverage (hafta)", "max_eoq_coverage_weeks", "ideal: 4 – 10"),
            ("Init Stok Max Coverage (hafta)", "max_initial_stock_coverage_weeks", "ideal: 4 – 12"),
            ("Adaptive ROP Max Çarpanı", "adaptive_rop_max_multiplier", "ideal: 1.2 – 2.0"),
        ]

        base_row = 1  # row=0 preset için ayrıldı

        for r, (label, attr, hint) in enumerate(fields):
            rr = base_row + r
            ttk.Label(tuning_frame, text=label).grid(row=rr, column=0, sticky="w", padx=6, pady=3)

            e = ttk.Entry(tuning_frame, width=12)
            e.grid(row=rr, column=1, sticky="w", padx=6, pady=3)

            try:
                e.insert(0, str(getattr(t, attr)))
            except Exception:
                e.insert(0, "")

            ttk.Label(tuning_frame, text=hint, foreground="#666").grid(row=rr, column=2, sticky="w", padx=6, pady=3)
            self._tuning_entries[attr] = e


        # Outlier cap checkbox
        r = base_row + len(fields)
        self.var_use_outlier_cap = tk.BooleanVar(value=bool(getattr(t, "use_outlier_cap", True)))
        ttk.Checkbutton(tuning_frame, text="Outlier Cap (Winsorize) aktif", variable=self.var_use_outlier_cap)\
            .grid(row=r, column=0, columnspan=2, sticky="w", padx=6, pady=6)

        # Butonlar
        btn_frame = ttk.Frame(tuning_frame)
        btn_frame.grid(row=r+1, column=0, columnspan=3, sticky="w", padx=6, pady=6)

        ttk.Button(btn_frame, text="Tuning Uygula", command=self._apply_tuning_from_gui).pack(side=tk.LEFT, padx=4)
        ttk.Button(btn_frame, text="Varsayılana Dön", command=self._reset_tuning_defaults).pack(side=tk.LEFT, padx=4)

    def _apply_tuning_from_gui(self):
        """GUI'deki tuning değerlerini simulator.tuning'e uygular ve clamp eder."""
        try:
            t = getattr(self.simulator, "tuning", None)
            if t is None:
                messagebox.showerror("Hata", "Tuning objesi bulunamadı.")
                return

            # Entry -> tuning attribute
            for attr, entry in self._tuning_entries.items():
                raw = entry.get().strip()
                if raw == "":
                    continue
                setattr(t, attr, float(raw))

            # Checkbox
            setattr(t, "use_outlier_cap", bool(self.var_use_outlier_cap.get()))

            # Clamp (çok önemli)
            if hasattr(t, "clamp"):
                t.clamp()

            # MonteCarlo tuning sync
            if hasattr(self.simulator, "monte_carlo") and self.simulator.monte_carlo is not None:
                self.simulator.monte_carlo.tuning = t

            # Em_Stok tuning sync (multiplier clamp için)
            if hasattr(self.simulator, "ai_system") and self.simulator.ai_system is not None:
                try:
                    self.simulator.ai_system.tuning = t
                except Exception:
                    pass

            # clamp sonrası değerleri GUI'ye geri yaz (kullanıcı neye clamp edildiğini görsün)
            for attr, entry in self._tuning_entries.items():
                entry.delete(0, "end")
                entry.insert(0, str(getattr(t, attr)))

            messagebox.showinfo("Başarılı", "Tuning parametreleri uygulandı (clamp edildi).")

        except Exception as e:
            messagebox.showerror("Hata", f"Tuning uygulama hatası: {e}")

    def _reset_tuning_defaults(self):
        """Tuning'i varsayılana döndürür ve GUI'yi günceller."""
        try:
            old_t = getattr(self.simulator, "tuning", None)
            if old_t is None:
                messagebox.showerror("Hata", "Tuning objesi bulunamadı.")
                return

            # aynı sınıftan fresh default oluştur
            new_t = type(old_t)()
            if hasattr(new_t, "clamp"):
                new_t.clamp()

            self.simulator.tuning = new_t

            # MonteCarlo sync
            if self.simulator.monte_carlo is not None:
                self.simulator.monte_carlo.tuning = new_t

            # Em_Stok sync
            if self.simulator.ai_system is not None:
                try:
                    self.simulator.ai_system.tuning = new_t
                except Exception:
                    pass

            # GUI alanlarını güncelle
            for attr, entry in self._tuning_entries.items():
                entry.delete(0, "end")
                entry.insert(0, str(getattr(new_t, attr)))

            self.var_use_outlier_cap.set(bool(getattr(new_t, "use_outlier_cap", True)))

            messagebox.showinfo("Başarılı", "Tuning varsayılanlara döndürüldü.")
        except Exception as e:
            messagebox.showerror("Hata", f"Reset hatası: {e}")

    def _build_analysis_summary_table(self, parent):
        """Analiz sekmesine filtreli özet tablo (Treeview) kurar."""
        # --- Filtre barı ---
        filter_frame = ttk.LabelFrame(parent, text="Filtreler", padding=10)
        filter_frame.pack(fill=tk.X, padx=10, pady=(10, 6))

        self.filter_search_var = tk.StringVar(value="")
        self.filter_group_var = tk.StringVar(value="Tümü")
        self.filter_risk_var = tk.StringVar(value="Tümü")
        self.filter_stockout_min_var = tk.DoubleVar(value=0.0)

        ttk.Label(filter_frame, text="Ara (Kod/Açıklama):").grid(row=0, column=0, sticky="w")
        ttk.Entry(filter_frame, textvariable=self.filter_search_var, width=30).grid(row=0, column=1, padx=6)

        ttk.Label(filter_frame, text="Grup:").grid(row=0, column=2, sticky="w")
        self.group_combo = ttk.Combobox(filter_frame, textvariable=self.filter_group_var, width=18, state="readonly")
        self.group_combo["values"] = ("Tümü",)  # sonra dolduracağız
        self.group_combo.grid(row=0, column=3, padx=6)

        ttk.Label(filter_frame, text="Risk:").grid(row=0, column=4, sticky="w")
        self.risk_combo = ttk.Combobox(filter_frame, textvariable=self.filter_risk_var, width=12, state="readonly")
        self.risk_combo["values"] = ("Tümü", "DÜŞÜK", "ORTA", "YÜKSEK")
        self.risk_combo.grid(row=0, column=5, padx=6)

        ttk.Label(filter_frame, text="Min Stockout:").grid(row=0, column=6, sticky="w")
        ttk.Entry(filter_frame, textvariable=self.filter_stockout_min_var, width=8).grid(row=0, column=7, padx=6)

        btn_frame = ttk.Frame(filter_frame)
        btn_frame.grid(row=0, column=8, padx=6)

        ttk.Button(btn_frame, text="Uygula", command=self.refresh_analysis_table).pack(side=tk.LEFT, padx=3)
        ttk.Button(btn_frame, text="Temizle", command=self._reset_analysis_filters).pack(side=tk.LEFT, padx=3)

        ttk.Button(btn_frame, text="Sadece Riskli", command=self._filter_only_risky).pack(side=tk.LEFT, padx=3)
        ttk.Button(btn_frame, text="Stockout > 10%", command=lambda: self._set_stockout_filter(0.10)).pack(side=tk.LEFT, padx=3)

        ttk.Button(btn_frame, text="Excel'e Aktar", command=self.export_filtered_table_to_excel).pack(side=tk.LEFT, padx=3)


        # --- Tablo ---
        table_frame = ttk.Frame(parent)
        table_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        columns = (
            "Malzeme_Kodu", "Açıklama", "Grup",
            "MeanDem", "LTDemand", "ROPcalc", "SSLT",
            "Servis", "ServiceGap", "Stockout", "CVaR95", "TailRisk",
            "Risk", "RiskScore", "FB", "AdaptiveUpd", "Copula"
        )

        self.analysis_tree = ttk.Treeview(table_frame, columns=columns, show="headings", height=18)
        self.analysis_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        vsb = ttk.Scrollbar(table_frame, orient="vertical", command=self.analysis_tree.yview)
        vsb.pack(side=tk.RIGHT, fill=tk.Y)
        self.analysis_tree.configure(yscrollcommand=vsb.set)

        headings = {
            "Malzeme_Kodu": "Kod",
            "Açıklama": "Açıklama",
            "Grup": "Grup",
            "Servis": "Servis",
            "Stockout": "Stockout",
            "CVaR95": "CVaR95",
            "TailRisk": "Tail Risk",
            "Risk": "Risk",
            "Copula": "Copula",
            "FB": "LT-FB",
            "AdaptiveUpd": "Adaptive Upd",
            "MeanDem": "Mean (wk)",
            "LTDemand": "LT Demand",
            "ROPcalc": "ROP(calc)",
            "SSLT": "SS/LT",
            "ServiceGap": "Gap (%)",
            "RiskScore" : "RiskScore"
        }

        widths = {
            "Malzeme_Kodu": 110,
            "Açıklama": 260,
            "Grup": 120,
            "Servis": 70,
            "Stockout": 80,
            "CVaR95": 80,
            "TailRisk": 80,
            "Risk": 70,
            "Copula": 70,
            "FB": 60,
            "AdaptiveUpd": 95,
            "MeanDem": 85,
            "LTDemand": 95,
            "ROPcalc": 95,
            "SSLT": 75,
            "ServiceGap": 80,
            "RiskScore" : 90

        }

        for col in columns:
            self.analysis_tree.heading(col, text=headings[col],
                                    command=lambda c=col: self._sort_treeview(self.analysis_tree, c, False))
            self.analysis_tree.column(col, width=widths[col], anchor="w")

        self.analysis_tree.tag_configure("risk_high", background="#ffe5e5")
        self.analysis_tree.tag_configure("risk_medium", background="#fff5cc")
        self.analysis_tree.tag_configure("risk_low", background="#e8ffe8")

        # Çift tık: detay aç
        self.analysis_tree.bind("<Double-1>", lambda e: print("DOUBLE CLICK HIT") 
                                or self._on_analysis_row_double_click(e))


        # İlk dolum
        self.refresh_analysis_table()

    def _reset_analysis_filters(self):
        self.filter_search_var.set("")
        self.filter_group_var.set("Tümü")
        self.filter_risk_var.set("Tümü")
        self.filter_stockout_min_var.set(0.0)
        self.refresh_analysis_table()

    def refresh_analysis_table(self):
        """simulation_results içinden tabloyu filtreli şekilde doldurur."""
        if not hasattr(self, "analysis_tree"):
            return

        # tabloyu temizle
        for item in self.analysis_tree.get_children():
            self.analysis_tree.delete(item)

        results = getattr(self.simulator, "simulation_results", {}) or {}
        if not results:
            return

        # Grup combobox değerlerini güncelle
        groups = set()
        for _, r in results.items():
            if r and "material_info" in r:
                groups.add(r["material_info"].get("group", ""))
        groups = sorted([g for g in groups if g])
        if hasattr(self, "group_combo"):
            self.group_combo["values"] = tuple(["Tümü"] + groups)
            if self.filter_group_var.get() not in self.group_combo["values"]:
                self.filter_group_var.set("Tümü")

        # filtreleri al
        q = (self.filter_search_var.get() or "").strip().lower()
        grp = self.filter_group_var.get()
        risk = self.filter_risk_var.get()
        min_stockout = float(self.filter_stockout_min_var.get() or 0.0)

        def calc_risk(stockout_prob: float) -> str:
            if stockout_prob < 0.05:
                return "DÜŞÜK"
            if stockout_prob < 0.15:
                return "ORTA"
            return "YÜKSEK"

        # doldur
        for code, r in results.items():
            if not r:
                continue

            mat = r.get("material_info", {})
            sim = r.get("simulation_results", {}) or {}
            ai = r.get("ai_analysis", {}) or {}

            desc = (mat.get("description", "") or "")[:60]
            group = mat.get("group", "") or ""

            # --- NEW: Mean demand & LT demand (kontrol kolonları) ---
            hist = mat.get("historical_demand", None)

            # material_info içinde yoksa, simulator.material_data'dan çek
            if not hist and hasattr(self, "simulator") and hasattr(self.simulator, "material_data"):
                md = self.simulator.material_data.get(code, {}) or {}
                hist = md.get("historical_demand", []) or []

            # normalize
            hist = list(hist) if isinstance(hist, (list, tuple, np.ndarray)) else []

            mean_demand = float(np.mean(hist)) if len(hist) > 0 else 0.0
            lt_days = float(mat.get("lead_time_days", 0) or 0.0)
            lt_weeks = lt_days / 6.0
            lt_demand = mean_demand * lt_weeks

            # --- NEW: ROP(calc) = LT Demand + AI_SS ---
            ai_ss_val = float(ai.get("ai_ss", 0) or 0.0)
            rop_calc = lt_demand + ai_ss_val

            service = float(sim.get("service_level_actual", 0.0))
            stockout = float(np.mean(sim.get("stockout_probability", [0.0])))
            cvar = float(sim.get("cvar_95", 0.0))
            tail = float(r.get("tail_risk", 0.0))

            risk_level = calc_risk(stockout)

            # --- NEW: Service Gap hesap ---
            tuning = getattr(self.simulator, "tuning", None)
            target_sl = 0.95
            if tuning is not None:
                try:
                    target_sl = float(getattr(tuning, "target_service_level", 0.95))
                except:
                    target_sl = 0.95

            service_gap = (service - target_sl) * 100  # yüzde bazlı


            # model usage
            mu = sim.get("model_usage", {}) or {}
            copula_orders = int(mu.get("copula_orders", 0))
            fb_orders = int(mu.get("fallback_lt_orders", 0))
            adaptive_upd = int(mu.get("adaptive_updates", 0))

            copula_txt = "AÇIK" if bool(mu.get("use_copula", False)) else "KAPALI"

            # --- NEW: hedef servis seviyesi (tuning -> default 0.95) ---
            target_sl = 0.95
            if hasattr(self, "simulator") and hasattr(self.simulator, "tuning") and self.simulator.tuning is not None:
                try:
                    target_sl = float(getattr(self.simulator.tuning, "target_service_level", 0.95))
                except:
                    target_sl = 0.95
            
            ai_ss_val = float(ai.get("ai_ss", 0) or 0.0)

            ss_lt = (ai_ss_val / lt_demand) if lt_demand > 0 else 0.0
            gap = service - target_sl

            # filtre uygula
            if grp != "Tümü" and group != grp:
                continue
            if risk != "Tümü" and risk_level != risk:
                continue
            if stockout < min_stockout:
                continue
            if q:
                hay = f"{code} {desc} {group} {ai.get('pattern','')}".lower()
                if q not in hay:
                    continue

            risk_score = stockout * max(0.05, tail) * (1.0 + max(0.0, (0.95 - service)))
      
            values = (
                str(code).strip(), desc, group,
                f"{mean_demand:.1f}",
                f"{lt_demand:.1f}",
                f"{rop_calc:.1f}",
                f"{ss_lt:.2f}",
                f"{gap*100:+.1f}%",          # örn: -17.0%
                f"{service*100:.1f}%",
                f"{service_gap:+.1f}%",
                f"{stockout*100:.1f}%",
                f"{cvar:.1f}",
                f"{tail:.3f}",
                risk_level,
                copula_txt,
                str(fb_orders),
                str(adaptive_upd),
                f"{risk_score:.4f}"
            )

            tag = "risk_low"
            if risk_level == "YÜKSEK":
                tag = "risk_high"
            elif risk_level == "ORTA":
                tag = "risk_medium"

            self.analysis_tree.insert("", "end", values=values, tags=(tag,))

    def _on_analysis_row_double_click(self, event):
        try:
            row_id = self.analysis_tree.identify_row(event.y)
            print("DBG row_id:", row_id)

            col_id = self.analysis_tree.identify_column(event.x)
            print("DBG col:", col_id)

            if not row_id:
                print("DBG no row under cursor")
                return

            values = self.analysis_tree.item(row_id, "values")
            print("DBG values:", values)

            if not values:
                print("DBG empty values")
                return

            material_code = values[0]
            print("DBG material_code:", material_code)

            r = self.simulator.simulation_results.get(material_code)
            print("DBG found in sim_results:", bool(r))

            if r:
                self._show_simulation_results(material_code, r)
                if hasattr(self, "simulation_tab"):
                    self.notebook.select(self.simulation_tab)

 
        except Exception as e:
            print("Double click error:", e)

    def _filter_only_risky(self):
        self.filter_risk_var.set("YÜKSEK")
        self.refresh_analysis_table()

    def _set_stockout_filter(self, val):
        self.filter_stockout_min_var.set(float(val))
        self.refresh_analysis_table()

    def open_ai_pattern_manager(self):
        """AI/Pattern çarpan yönetimi için sade popup."""
        try:
            win = tk.Toplevel(self.root)
            win.title("AI / Pattern Yönetimi")
            win.geometry("520x240")
            win.transient(self.root)
            win.grab_set()

            frm = ttk.Frame(win, padding=12)
            frm.pack(fill=tk.BOTH, expand=True)

            ttk.Label(frm, text="Bu ekran gelişmiş kullanımdır.", font=("Arial", 11, "bold")).pack(anchor="w")
            ttk.Label(
                frm,
                text=(
                    "• Kaydet/Yükle: Pattern çarpan setini dosyaya aktar / dosyadan yükle\n"
                    "• AI Durumu: Öğrenme ve çarpanların mevcut durum özetini göster\n"
                    "• Zorla Yükle: Uyuşmazlık durumunda çarpanları manuel yükle"
                ),
                justify="left"
            ).pack(anchor="w", pady=(6, 12))

            btns = ttk.Frame(frm)
            btns.pack(fill=tk.X)

            ttk.Button(btns, text="Kaydet", command=self.save_pattern_multipliers_gui, width=16).pack(side=tk.LEFT, padx=4)
            ttk.Button(btns, text="Yükle", command=self.load_pattern_multipliers_gui, width=16).pack(side=tk.LEFT, padx=4)
            ttk.Button(btns, text="AI Durumu", command=self.show_ai_learning_status, width=16).pack(side=tk.LEFT, padx=4)

            btns2 = ttk.Frame(frm)
            btns2.pack(fill=tk.X, pady=(10, 0))

            ttk.Button(btns2, text="Zorla Yükle", command=self.force_load_pattern_multipliers_gui, width=16).pack(side=tk.LEFT, padx=4)
            ttk.Button(btns2, text="Kapat", command=win.destroy, width=16).pack(side=tk.RIGHT, padx=4)

        except Exception as e:
            messagebox.showerror("Hata", f"Popup açma hatası: {e}")

    def _set_tuning_entry_value(self, attr, value):
        """_tuning_entries içindeki Entry'ye değer yazar."""
        if value is None:
            return
        if not hasattr(self, "_tuning_entries"):
            return
        e = self._tuning_entries.get(attr)
        if e is None:
            return
        e.delete(0, tk.END)
        e.insert(0, str(value))

    def apply_tuning_preset(self):
        """Preset seçimine göre tuning Entry'lerini doldurur (GUI)."""
        preset = (getattr(self, "tuning_preset_var", tk.StringVar(value="Normal")).get() or "Normal").strip()

        # GUI'de mevcut attr isimleri: target_service_level, max_service_level, tail_risk_factor, tail_risk_max,
        # winsorize_p, max_eoq_coverage_weeks, max_initial_stock_coverage_weeks, adaptive_rop_max_multiplier
        presets = {
            "Normal": {},

            "Servis Odaklı": {
                "target_service_level": 0.97,
                "max_service_level": 0.99,
                "tail_risk_factor": 1.45,
                "tail_risk_max": 1.80,
                "winsorize_p": 0.97,
                "max_eoq_coverage_weeks": 10,
                "max_initial_stock_coverage_weeks": 12,
                "adaptive_rop_max_multiplier": 2.0,
            },

            "Maliyet Odaklı": {
                "target_service_level": 0.93,
                "max_service_level": 0.96,
                "tail_risk_factor": 1.15,
                "tail_risk_max": 1.40,
                "winsorize_p": 0.95,
                "max_eoq_coverage_weeks": 6,
                "max_initial_stock_coverage_weeks": 8,
                "adaptive_rop_max_multiplier": 1.4,
            },
        }

        cfg = presets.get(preset, {})

        if not cfg:
            messagebox.showinfo("Preset", "Normal preset seçildi. Mevcut değerler korunuyor.")
            return

        for attr, val in cfg.items():
            self._set_tuning_entry_value(attr, val)

        messagebox.showinfo("Preset", f"{preset} preset Entry'lere uygulandı.\nŞimdi 'Tuning Uygula' butonuna basabilirsin.")

    def build_supplier_share_recommendations_scenario(self, min_share=0.10, max_share=0.90):
        material_data = getattr(self.simulator, "material_data", {}) or {}
        rec_rows = []

        # weights UI’dan da alınabilir; şimdilik default
        weights = {"wr": 0.45, "wc": 0.25, "wh": 0.15, "ws": 0.15}

        for code, mat in material_data.items():
            sups = mat.get("suppliers")
            if not (isinstance(sups, list) and len(sups) >= 2):
                continue

            best_map, best_score, base_score = self.simulator.optimize_supplier_shares_for_material_scenario(
                code,
                min_share=min_share, max_share=max_share,
                delta_min=0.02, delta_max=0.15, delta_step=0.01,
                weights=weights
            )
            if not best_map or not base_score or not best_score:
                continue

            # iyileşme yoksa yazma (opsiyonel)
            if best_score["J"] >= base_score["J"] - 1e-9:
                continue

            # mevcut share’leri çek
            current_map = {str(s.get("supplier_id")): float(s.get("share", 0.0) or 0.0) for s in sups}

            for sid, cur in current_map.items():
                new = float(best_map.get(sid, cur))
                rec_rows.append({
                    "Material_Code": code,
                    "Supplier_ID": sid,
                    "Share_Current": round(cur, 3),
                    "Share_Recommended": round(new, 3),
                    "Delta": round(new - cur, 3),

                    # baseline vs best objective breakdown
                    "J_Base": round(base_score["J"], 6),
                    "J_Best": round(best_score["J"], 6),
                    "Risk_Base": round(base_score["risk"], 6),
                    "Risk_Best": round(best_score["risk"], 6),
                    "Cost_Base": round(base_score["purchase_cost"], 4),
                    "Cost_Best": round(best_score["purchase_cost"], 4),
                    "Holding_Base": round(base_score["holding_cost"], 4),
                    "Holding_Best": round(best_score["holding_cost"], 4),
                    "Service_Base": round(base_score["service"], 4),
                    "Service_Best": round(best_score["service"], 4),
                    "Gap_Base": round(base_score["service_gap"], 4),
                    "Gap_Best": round(best_score["service_gap"], 4),
                    "Stockout_Base": round(base_score["stockout"], 4),
                    "Stockout_Best": round(best_score["stockout"], 4),
                    "Tail_Base": round(base_score["tail"], 4),
                    "Tail_Best": round(best_score["tail"], 4),
                })

        return rec_rows

    def _apply_recommended_shares_for_material(self, mat: dict, rows: list, cfg: dict | None = None):
        """
        Bir malzeme için önerilen payları material_data içine uygular.
        Dönüş: changes list (boşsa hiç uygulanmadı demek)
        """
        if not isinstance(mat, dict):
            return []

        sup_list = mat.get("suppliers")
        if not isinstance(sup_list, list) or not sup_list:
            return []

        cfg = cfg or {}
        max_delta = float(cfg.get("MAX_DELTA", 1.0))
        min_share = float(cfg.get("MIN_SHARE", 0.0))
        max_share = float(cfg.get("MAX_SHARE", 1.0))

        # öneri satırlarını supplier_id'ye mapleyelim
        rec_map = {}
        for r in rows:
            sid = str(r.get("Supplier_ID") or "")
            if not sid:
                continue
            try:
                rec_map[sid] = float(r.get("Share_Recommended", 0.0) or 0.0)
            except:
                continue

        changes = []

        for s in sup_list:
            sid = str(s.get("supplier_id") or "")
            if not sid or sid not in rec_map:
                continue

            old = float(s.get("share", 0.0) or 0.0)
            new = float(rec_map[sid])

            # konservatif kısıtlar
            delta = new - old
            if abs(delta) > max_delta:
                # delta çok büyükse kırp
                new = old + (max_delta if delta > 0 else -max_delta)

            # pay sınırları
            new = max(min_share, min(max_share, new))

            # gerçekten değişti mi?
            if abs(new - old) >= 1e-6:
                s["share"] = float(new)
                changes.append({
                    "Material_Code": str(mat.get("material_code") or mat.get("Material_Code") or ""),
                    "Supplier_ID": sid,
                    "Share_Old": old,
                    "Share_New": new,
                    "Delta": new - old,
                })

        # normalize (toplam 1 olsun) - multi supplier için kritik
        total = sum(float(x.get("share", 0.0) or 0.0) for x in sup_list)
        if total > 0:
            for x in sup_list:
                x["share"] = float(x.get("share", 0.0) or 0.0) / total

        return changes

    def apply_supplier_share_recommendation_async(self):
        """UI donmasın diye thread üzerinden uygula."""
        t = threading.Thread(target=self._apply_supplier_share_recommendation_job, daemon=True)
        t.start()

    def _apply_supplier_share_recommendation_job(self):
        t0 = time.perf_counter()
        try:
            self._set_status("Pay önerisi uygulanıyor...")

            result = self._apply_supplier_share_recommendation_impl()  # asıl iş
            # result None dönebilir (erken çıkış)

            dt = time.perf_counter() - t0
            if isinstance(result, dict) and result.get("done"):
                self._set_status(f"Tamamlandı. (Pay önerisi) {dt:.1f} sn")
            else:
                # erken çıkış / uyarı vs sonrası
                self._set_status("Hazır")

        except Exception as e:
            self._set_status(f"Hata: {e}")
            import traceback
            traceback.print_exc()
            # UI'ya hata göster
            self._ui_show("error", "Hata", f"Pay önerisi uygulama hatası: {e}")

    def _safe_float(self, v, default=0.0):
        try:
            if v is None:
                return default
            if isinstance(v, (int, float)):
                return float(v)
            s = str(v).strip().replace(",", ".")
            return float(s)
        except:
            return default

    def _get_unit_cost_from_material(self, mat: dict) -> float:
        """Material dict içinden birim maliyeti yakalamaya çalışır."""
        if not isinstance(mat, dict):
            return 0.0

        candidates = [
            "unit_cost", "Unit_Cost",
            "Birim_Maliyet", "Birim_Fiyat",
            "cost", "price",
            "std_cost", "Standard_Cost",
            "malzeme_maliyeti",
            # sende varsa ekstra:
            "UnitPrice", "UNIT_PRICE", "BIRIM_FIYAT"
        ]
        for k in candidates:
            x = self._safe_float(mat.get(k, None), 0.0)
            if x > 0:
                return x
        return 0.0

    def _apply_supplier_share_recommendation_impl(self):
        """
        Pay önerilerini uygular (thread-safe, konservatif).
        Akış:
        1) Supplier seçimi
        2) Kapsam: seçili malzemeler varsa onları uygular; yoksa Kritik Top10 sorar
        3) Apply öncesi özet onayı (konservatif parametrelerle)
        4) Backup + Undo hazırlığı (disk'e de yazar)
        5) Payları uygular (clamp/min/max/normalize) + Applied_Changes log
        6) Opsiyonel rerun (sadece güncellenen malzemeler)
        7) Finansal delta özeti (Holding / CVaR / Service)
        8) UI refresh (async)
        """
        # 0) öneri var mı?
        rec_all = getattr(self, "supplier_share_recommendations", None) or []
        if not rec_all:
            self._ui_show(
                "warning",
                "Uyarı",
                "Uygulanacak pay önerisi bulunamadı.\n\n"
                "Önce 'Optimizasyon Analizini Güncelle' ile öneri üretmelisin."
            )
            return {"done": False}

        cfg = self._conservative_apply_cfg()

        # 1) Supplier seçimi
        if not hasattr(self, "supplier_tree") or self.supplier_tree is None:
            self._ui_show("warning", "Uyarı", "Supplier tablosu bulunamadı.")
            return {"done": False}

        sid = self._ui_get_selected_supplier_id()
        if not sid:
            self._ui_show("warning", "Uyarı", "Önce tedarikçi tablosundan bir satır seç.")
            return {"done": False}

        # 2) rec_by_mat hazırla
        rec_by_mat = {}
        for r in rec_all:
            mcode = r.get("Material_Code")
            if not mcode:
                continue
            rec_by_mat.setdefault(str(mcode).strip(), []).append(r)

        # --- SNAPSHOT (apply öncesi) ---
        # a) sim sonuçları
        old_results_snapshot = dict(getattr(self.simulator, "simulation_results", {}) or {})
        # b) material_data (unit_cost_weighted değişeceği için lazım)
        old_material_snapshot = self._material_data_snapshot()

        # 3) Hangi malzemelere uygulanacak?
        selected = self._get_selected_material_codes_from_analysis_tree()

        if selected:
            scope = "selected"
            target_materials = selected
        else:
            scope = self._ui_ask_apply_scope(sid)  # "top10" | "cancel"
            if scope == "cancel":
                self._set_status("İptal edildi.")
                return {"done": False}

            target_materials = self._get_top_critical_materials_for_supplier(sid, topk=cfg["TOPK"])

        if not target_materials:
            self._ui_show("warning", "Uyarı", "Uygulanacak malzeme bulunamadı.")
            return {"done": False}

        # 4) Apply öncesi özet + onay
        scenario_on = bool(getattr(self, "use_scenario_optimizer", None) and self.use_scenario_optimizer.get())
        summary = (
            f"Supplier: {sid}\n"
            f"Kapsam: {scope}\n"
            f"Hedef malzeme: {len(target_materials)}\n"
            f"Öneri satırı: {len(rec_all)}\n"
            f"Scenario Optimize: {'Açık' if scenario_on else 'Kapalı'}\n\n"
            f"Konservatif ayarlar:\n"
            f" - Max Δ: ±{cfg['MAX_DELTA']:.2f}\n"
            f" - Min pay: {cfg['MIN_SHARE']:.2f}\n"
            f" - Max pay: {cfg['MAX_SHARE']:.2f}\n"
            f" - TopK: {cfg['TOPK']}\n\n"
            "Devam edilsin mi?"
        )
        ok = self._ui_confirm_apply(summary)
        if not ok:
            self._set_status("İptal edildi.")
            return {"done": False}

        # 5) Backup al (Undo için) + disk'e yaz
        tag = self._now_tag()
        backup_md = old_material_snapshot  # apply öncesi snapshot zaten aldık
        backup_path = None
        try:
            backup_path = self._save_backup_to_disk(backup_md, tag)
        except Exception as e:
            print("backup write error:", e)

        self._last_apply_backup = {"tag": tag, "path": backup_path, "material_data": backup_md}

        # 6) Uygula
        md = getattr(self.simulator, "material_data", {}) or {}
        updated, skipped = 0, 0
        updated_materials = []
        applied_changes = []

        n_total = len(target_materials) if target_materials else 1
        self._set_status(f"Paylar uygulanıyor... 0/{n_total}", 5)

        for i, code in enumerate(target_materials, start=1):
            code = str(code).strip()
            if i == 1 or i % 10 == 0 or i == n_total:
                pct = 5 + (80 * (i / max(1, n_total)))
                self._set_status(f"Paylar uygulanıyor... {i}/{n_total}", pct)

            mat = md.get(code)
            if not isinstance(mat, dict):
                skipped += 1
                continue

            rows = rec_by_mat.get(code, [])
            if not rows:
                skipped += 1
                continue

            changes = self._apply_recommended_shares_for_material(mat, rows)
            if changes:
                applied_changes.extend(changes)
                updated += 1
                updated_materials.append(code)
            else:
                skipped += 1

        change_rows = len(applied_changes)

        # 7) Applied_Changes export
        export_path = None
        try:
            if applied_changes:
                self._set_status("Değişiklik raporu export ediliyor...", 90)
                os.makedirs("exports", exist_ok=True)
                export_path = os.path.join("exports", f"Applied_Changes_{tag}.xlsx")
                self.export_applied_changes_to_excel(applied_changes, export_path)
        except Exception as e:
            print("Applied_Changes export error:", e)

        # 8) Rerun sor
        rerun = False
        if updated > 0:
            rerun = self._ui_askyesno(
                "Simülasyonu Yeniden Çalıştır?",
                f"{updated} malzemenin payı güncellendi.\n\n"
                "Simülasyonu yeniden çalıştırmak ister misin?\n"
                "(Evet seçersen sadece güncellenen malzemeler yeniden simüle edilir.)"
            )

        rerun_ok, rerun_fail = 0, 0
        if rerun:
            self._set_status("Simülasyon yeniden çalıştırılıyor...", 92)
            for j, code in enumerate(updated_materials, start=1):
                if j == 1 or j % 5 == 0 or j == len(updated_materials):
                    self._set_status(f"Simülasyon yeniden çalıştırılıyor... {j}/{len(updated_materials)}", 92)
                try:
                    self.simulator.run_simulation_for_material(code)
                    rerun_ok += 1
                except Exception as e:
                    print(f"rerun sim error {code}: {e}")
                    rerun_fail += 1
        else:
            self._set_status("Rerun yapılmadı. Finansal özet çıkarılıyor...", 92)

        # 9) Finansal / Risk / Service delta (doğrudan core verilerinden)
        def _mean0(x):
            try:
                if x is None:
                    return 0.0
                if isinstance(x, (list, tuple, np.ndarray)):
                    return float(np.mean(x)) if len(x) else 0.0
                return float(x)
            except Exception:
                return 0.0

        def _extract_metrics(results_dict, material_code: str):
            r = (results_dict or {}).get(material_code, {}) or {}
            sim = r.get("simulation_results", {}) or {}
            avg_stock = _mean0(sim.get("avg_stock", 0.0))
            service = _mean0(sim.get("service_level_actual", 0.0))
            cvar = _mean0(sim.get("cvar_95", r.get("cvar_95", 0.0)))
            return {"avg_stock": avg_stock, "service": service, "cvar": cvar}

        def _unit_cost_weighted(mat: dict):
            # share * unit_cost
            try:
                suppliers = mat.get("suppliers", None)
                # ✅ FALLBACK: eğer hesap 0 döndüyse material'dan unit_cost yakala
                if not isinstance(mat, dict):
                    return 0.0

                # mevcut hesap sonucu (örnek değişken adı)
                # return ucw
                try:
                    ucw = float(ucw)
                except:
                    ucw = 0.0

                if ucw > 0:
                    return ucw

                return self._get_unit_cost_from_material(mat)
            
            
            except Exception:
                return 0.0

        total_delta_holding = 0.0
        total_delta_cvar = 0.0
        total_delta_service = 0.0

        # yeni sonuçlar rerun yaptıysan güncel; yapmadıysan old ile aynı say.
        new_results_snapshot = dict(getattr(self.simulator, "simulation_results", {}) or {})

        for code in updated_materials:
            
            # material old/new (share değişimi holding_cost'u etkiler)
            old_mat = (old_material_snapshot or {}).get(code, {}) or {}
            new_mat = (md or {}).get(code, {}) or {}

            old_m = _extract_metrics(old_results_snapshot, code)
            new_m = _extract_metrics(new_results_snapshot, code)

            holding_rate_old = float(old_mat.get("holding_rate", 0.02) or 0.02)
            holding_rate_new = float(new_mat.get("holding_rate", 0.02) or 0.02)

            ucw_old = _unit_cost_weighted(old_mat) if isinstance(old_mat, dict) else 0.0
            if ucw_old <= 0:
                ucw_old = self._get_unit_cost_from_material(old_mat)

            ucw_new = _unit_cost_weighted(new_mat) if isinstance(new_mat, dict) else 0.0
            if ucw_new <= 0:
                ucw_new = self._get_unit_cost_from_material(new_mat)

            holding_old = holding_rate_old * ucw_old * float(old_m["avg_stock"])
            holding_new = holding_rate_new * ucw_new * float(new_m["avg_stock"])

            if code == updated_materials[0]:
                print("DEBUG FIN:",
                    "code=", code,
                    "old_avg_stock=", old_m["avg_stock"],
                    "new_avg_stock=", new_m["avg_stock"],
                    "old_ucw=", ucw_old,
                    "new_ucw=", ucw_new,
                    "old_rate=", holding_rate_old,
                    "new_rate=", holding_rate_new)
                
                if ucw_old <= 0 or ucw_new <= 0:
                    print("DEBUG UNITCOST KEYS SAMPLE:", list((new_mat or {}).keys())[:30])
                    print("DEBUG UNITCOST CANDIDATES:",
                        {k: new_mat.get(k) for k in ["unit_cost","Unit_Cost","Birim_Maliyet","Birim_Fiyat","cost","price","std_cost","Standard_Cost"] if k in (new_mat or {})})

            total_delta_holding += (holding_new - holding_old)
            total_delta_cvar += (float(new_m["cvar"]) - float(old_m["cvar"]))
            total_delta_service += (float(new_m["service"]) - float(old_m["service"]))


        # 10) UI refresh
        self._set_status("Ekran güncelleniyor...", 95)
        self.root.after(0, self.refresh_analysis_table)
        self.root.after(0, self.update_supplier_analysis_async)

        # 11) Son mesaj
        extra_lines = []
        if export_path:
            extra_lines.append(f"Applied_Changes:\n{export_path}")
        if backup_path:
            extra_lines.append(f"Backup:\n{backup_path}")
        extra = ("\n\n" + "\n".join(extra_lines)) if extra_lines else ""

        if rerun:
            msg = (
                "Pay önerileri uygulandı ve simülasyon yeniden çalıştırıldı.\n\n"
                f"Supplier: {sid}\n"
                f"Uygulanan malzeme: {updated}\n"
                f"Atlanan: {skipped}\n"
                f"Değişiklik (satır): {change_rows}\n\n"
                f"Rerun başarılı: {rerun_ok}\n"
                f"Rerun hata: {rerun_fail}\n\n"
                f"Toplam Holding Cost Değişimi: {total_delta_holding:,.2f} ₺\n"
                f"Toplam CVaR Değişimi: {total_delta_cvar:,.2f}\n"
                f"Toplam Service Değişimi: {total_delta_service*100:,.2f} %"
                f"{extra}"
            )
        else:
            msg = (
                "Pay önerileri uygulandı.\n\n"
                f"Supplier: {sid}\n"
                f"Güncellenen malzeme: {updated}\n"
                f"Atlanan: {skipped}\n"
                f"Değişiklik (satır): {change_rows}\n\n"
                "Not: Simülasyon yeniden çalıştırılmadı.\n"
                "(Rerun yoksa holding/service/cvar delta doğal olarak 0'a yakın çıkar.)\n\n"
                f"Toplam Holding Cost Değişimi: {total_delta_holding:,.2f} ₺\n"
                f"Toplam CVaR Değişimi: {total_delta_cvar:,.2f}\n"
                f"Toplam Service Değişimi: {total_delta_service*100:,.2f} %"
                f"{extra}"
            )

        self._ui_show("info", "Tamam", msg)
        self._set_status("Hazır", 100)

        return {"done": True, "updated": updated, "skipped": skipped, "rerun": rerun} 

    def _sum_supplier_shares(self, mat: dict) -> float:
        """Kaba kontrol için: suppliers içindeki share toplamı."""
        try:
            sup_list = mat.get("suppliers") or []
            if not isinstance(sup_list, list):
                return 0.0
            return float(sum(float(s.get("share", 0.0) or 0.0) for s in sup_list))
        except:
            return 0.0


    def _material_data_snapshot(self) -> dict:
        """Undo için material_data deep copy."""
        import json
        md = getattr(self.simulator, "material_data", {}) or {}
        return json.loads(json.dumps(md, ensure_ascii=False))


    def _ui_confirm_apply(self, summary_text: str) -> bool:
        """Apply öncesi özet onayı."""
        return self._ui_askyesno("Pay Önerisini Uygula?", summary_text)


    
    def _ui_ask_apply_scope(self, sid: str) -> str:
        """
        Seçim yoksa hangi kapsam uygulanacak?
        Konservatif mod: sadece "top10" veya "cancel".
        Return: "top10" | "cancel"
        """
        top10 = self._ui_askyesno(
            "Kapsam Seçimi",
            f"Seçim yok.\n\n"
            f"Supplier: {sid}\n\n"
            "Kritik Top10 malzemeye uygulansın mı?\n\n"
            "Evet → Top10\n"
            "Hayır → İptal"
        )
        if top10:
            return "top10"
        return "cancel"



    def _set_busy(self, busy: bool):
        def _ui():
            try:
                state = "disabled" if busy else "normal"
                for b in ["btn_risk", "btn_opt", "btn_sup", "btn_apply"]:
                    if hasattr(self, b):
                        getattr(self, b).configure(state=state)
                # checkbox da kilitlenebilir
                if hasattr(self, "use_scenario_optimizer_cb"):
                    self.use_scenario_optimizer_cb.configure(state=state)
            except:
                pass
        self.root.after(0, _ui)

    def _ui_get_selected_supplier_id(self) -> str | None:
        if not hasattr(self, "supplier_tree") or self.supplier_tree is None:
            return None

        sel = self.supplier_tree.selection()
        if not sel:
            return None

        # ✅ konservatif: tek supplier
        if len(sel) > 1:
            self._ui_show("warning", "Uyarı", "Konservatif modda tek tedarikçi seçebilirsin. Lütfen 1 satır seç.")
            return None

        vals = self.supplier_tree.item(sel[0], "values")
        if not vals:
            return None

        sid = vals[0]
        return str(sid).strip() if sid else None

    def _now_tag(self):
        return datetime.now().strftime("%Y%m%d_%H%M%S")

    def _save_backup_to_disk(self, backup_obj: dict, tag: str):
        os.makedirs("backups", exist_ok=True)
        path = os.path.join("backups", f"material_data_backup_{tag}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(backup_obj, f, ensure_ascii=False)
        return path

    def _restore_material_data(self, md_obj: dict):
        self.simulator.material_data = md_obj

    def undo_last_apply_async(self):
        t = threading.Thread(target=self._undo_last_apply_job, daemon=True)
        t.start()

    def _undo_last_apply_job(self):
        try:
            b = getattr(self, "_last_apply_backup", None)
            if not b or not b.get("material_data"):
                self._ui_show("warning", "Uyarı", "Geri alınacak bir apply bulunamadı.")
                return

            ok = self._ui_askyesno("Geri Al", f"Son apply geri alınacak.\nBackup: {b.get('path')}\n\nDevam edilsin mi?")
            if not ok:
                return

            self._set_status("Geri alınıyor...")
            self._restore_material_data(b["material_data"])

            # UI refresh (ağır işleri async çağır)
            self._set_status("Ekran güncelleniyor...")
            self.root.after(0, self.refresh_analysis_table)
            self.root.after(0, self.update_supplier_analysis_async)

            self._ui_show("info", "Tamam", "Son apply geri alındı.")
            self._set_status("Hazır")
        except Exception as e:
            self._ui_show("error", "Hata", f"Geri alma hatası: {e}")
            self._set_status(f"Hata: {e}")

#Analiz Tablosu Short Yapma
    def _parse_sort_value(self, v, col=None):
        """Treeview hücre değerini sıralama için sayıya/str'ye çevirir.
        Kod kolonları her zaman string olarak sıralanır (başta 0 kaybolmasın).
        """
        if v is None:
            return ""

        s = str(v).strip()

        # Kod kolonunu KESİNLİKLE string sırala
        if col in ("Malzeme_Kodu", "Kod"):
            return s

        # yüzde: "77.0%" -> 77.0
        if s.endswith("%"):
            try:
                return float(s.replace("%", "").replace(",", "."))
            except:
                return s.lower()

        # sayısal görünümler
        try:
            s2 = s.replace(" ", "").replace(",", ".")
            return float(s2)
        except:
            return s.lower()

    def _sort_treeview(self, tree, col, descending=False):
        """Genel Treeview sıralama. Başlığa tıklayınca toggle eder."""
        try:
            items = [(self._parse_sort_value(tree.set(k, col), col=col), k) for k in tree.get_children("")]
            items.sort(reverse=descending, key=lambda x: x[0])

            for index, (_, k) in enumerate(items):
                tree.move(k, "", index)

            # toggle için heading command'ı güncelle
            tree.heading(col, command=lambda: self._sort_treeview(tree, col, not descending))
        except Exception as e:
            print("sort error:", e)

    def _get_selected_material_codes_from_analysis_tree(self):
        if not hasattr(self, "analysis_tree") or self.analysis_tree is None:
            return []
        sel = self.analysis_tree.selection()
        if not sel:
            return []
        codes = []
        for iid in sel:
            vals = self.analysis_tree.item(iid, "values")
            if vals:
                codes.append(str(vals[0]))
        return codes

    def _get_top_critical_materials_for_supplier(self, sid, topk=10):
        md = getattr(self.simulator, "material_data", {}) or {}
        sim_all = getattr(self.simulator, "simulation_results", {}) or {}

        def risk_score(code):
            r = sim_all.get(code, {}) if isinstance(sim_all, dict) else {}
            sim = r.get("simulation_results", {}) if isinstance(r, dict) else {}
            stockout = float(np.mean(sim.get("stockout_probability", [0.0])))
            tail = float(r.get("tail_risk", 0.0))
            service = float(sim.get("service_level_actual", 0.0))
            target_sl = 0.95
            tuning = getattr(self.simulator, "tuning", None)
            if tuning is not None:
                try:
                    target_sl = float(getattr(tuning, "target_service_level", 0.95))
                except:
                    target_sl = 0.95
            service_gap = max(0.0, target_sl - service)
            return (0.70 * stockout) + (0.30 * min(1.0, tail)) + (0.50 * service_gap)

        items = []
        for code, mat in md.items():
            if not isinstance(mat, dict):
                continue

            sup_list = mat.get("suppliers", None)
            hit = False
            share = 0.0

            if isinstance(sup_list, list) and sup_list:
                for s in sup_list:
                    if s.get("supplier_id") == sid:
                        share = float(s.get("share", 0.0) or 0.0)
                        hit = share > 0
                        break
            else:
                primary = mat.get("supplier_id") or mat.get("supplier_primary")
                hit = (primary == sid)
                share = 1.0 if hit else 0.0

            if not hit:
                continue

            rs = risk_score(code)
            # exposure = risk * share (pay ağırlıklı)
            items.append((rs * share, code))

        items.sort(reverse=True, key=lambda x: x[0])
        return [c for _, c in items[:topk]]

    def _apply_share_shift_for_material(self, mat: dict, target_sid: str, delta: float = 0.10) -> bool:
        """
        mat['suppliers'] üzerinde target supplier'a +delta verir.
        Diğerlerinden oransal düşer. Toplam 1.0 kalır.
        Eğer suppliers yoksa, create eder.
        """
        if not isinstance(mat, dict):
            return False

        # sınırlar
        delta = float(delta)
        if delta <= 0:
            return False

        # suppliers listesi yoksa oluştur
        sup_list = mat.get("suppliers", None)

        # mevcut primary
        primary = mat.get("supplier_id") or mat.get("supplier_primary")

        if not isinstance(sup_list, list) or not sup_list:
            # tek supplier varsayalım
            if not primary:
                # hiç supplier yoksa yapılamaz
                return False

            # target primary ise zaten %100, artıracak yer yok -> False
            if primary == target_sid:
                return False

            # create: primary 0.90, target 0.10 (delta'ya göre)
            add = min(0.30, max(0.05, delta))  # ilk eklemede çok agresif olmasın
            mat["suppliers"] = [
                {"supplier_id": primary, "share": 1.0 - add, "open_qty": 0.0, "planned_due": None},
                {"supplier_id": target_sid, "share": add, "open_qty": 0.0, "planned_due": None},
            ]
            return True

        # normal case: suppliers var
        # normalize + find target
        total = 0.0
        for s in sup_list:
            try:
                s["share"] = float(s.get("share", 0.0) or 0.0)
            except:
                s["share"] = 0.0
            total += s["share"]

        # total 0 ise eşit dağıt
        if total <= 1e-9:
            n = len(sup_list)
            for s in sup_list:
                s["share"] = 1.0 / n
            total = 1.0

        # normalize
        for s in sup_list:
            s["share"] /= total

        # target yoksa ekle
        idx_t = None
        for i, s in enumerate(sup_list):
            if s.get("supplier_id") == target_sid:
                idx_t = i
                break
        if idx_t is None:
            sup_list.append({"supplier_id": target_sid, "share": 0.0, "open_qty": 0.0, "planned_due": None})
            idx_t = len(sup_list) - 1

        # target payını artır
        cur_t = float(sup_list[idx_t].get("share", 0.0) or 0.0)
        new_t = min(0.95, cur_t + delta)
        inc = new_t - cur_t
        if inc <= 1e-9:
            return False  # zaten max'a yakın

        # diğerlerinden düşülecek toplam = inc
        other_sum = 0.0
        for i, s in enumerate(sup_list):
            if i == idx_t:
                continue
            other_sum += float(s.get("share", 0.0) or 0.0)

        if other_sum <= 1e-9:
            # başka supplier yoksa: tek supplier gibi, ayarlama yok
            return False

        for i, s in enumerate(sup_list):
            if i == idx_t:
                continue
            sh = float(s.get("share", 0.0) or 0.0)
            # oransal azalt
            s["share"] = max(0.0, sh - inc * (sh / other_sum))

        sup_list[idx_t]["share"] = new_t

        # tekrar normalize (floating error)
        total2 = sum(float(s.get("share", 0.0) or 0.0) for s in sup_list)
        if total2 > 1e-9:
            for s in sup_list:
                s["share"] = float(s.get("share", 0.0) or 0.0) / total2

        # çok küçük payları temizlemek istersen (opsiyonel)
        # sup_list[:] = [s for s in sup_list if s.get("share", 0.0) >= 0.01]

        mat["suppliers"] = sup_list
        return True

#Excel
    def export_all_recommendations(self):
        """Tüm önerileri Excel'e aktar"""
        try:
            if not self.simulator.simulation_results:
                messagebox.showwarning("Uyarı", "Önce simülasyon çalıştırın!")
                return
            
            filename = filedialog.asksaveasfilename(
                defaultextension=".xlsx",
                initialfile=f"stok_optimizasyon_raporu_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
                filetypes=[("Excel files", "*.xlsx"), ("All files", "*.*")]
            )
            
            if not filename:
                return
            
            
            
            data_list = []
            opt_lines = []  # NEW: Optimization_Analysis sheet verisi

            for material_code, result in self.simulator.simulation_results.items():
                if not result:
                    continue
                
                material = result['material_info']
                ai_analysis = result['ai_analysis']
                sim_results = result['simulation_results']
                mc_usage = sim_results.get("model_usage", {}) if isinstance(sim_results, dict) else {}

                # KRİTİK: Optimized params'ı doğru şekilde al
                # Eğer result'ta direkt 'optimized_params' varsa onu al, yoksa material_info içinden al
                if 'optimized_params' in result:
                    optimized = result['optimized_params']
                elif 'optimized_params' in material:
                    optimized = material['optimized_params']
                else:
                    optimized = {}
                
                # Mevcut değerler
                current_stock = material['initial_stock']
                current_eoq = material['eoq']
                current_ss = ai_analysis.get('ai_ss', 0)
                
                # Simülasyon sonuçları
                service_level = sim_results.get('service_level_actual', 0)
                stockout_prob = np.mean(sim_results.get('stockout_probability', [0]))
                cvar = sim_results.get('cvar_95', 0)
                tail_risk = result.get('tail_risk', 0)  # Simülasyon tail risk'i
                cv = ai_analysis.get('cv', 0)
                pattern = ai_analysis.get('pattern', 'STANDART')

                tuning = getattr(self.simulator, "tuning", None)

                #Gap Servis
                target_sl = 0.95
                if tuning is not None:
                    try:
                        target_sl = float(getattr(tuning, "target_service_level", 0.95))
                    except:
                        target_sl = 0.95

                service_gap = (service_level - target_sl)
                
                # AI analizi
                ai_multiplier = ai_analysis.get('ai_multiplier', 1.0)
                ai_recommended_ss = 0
                ai_multiplier_change = 0
                
                # AI öğrenme güncellemesi varsa
                ai_update = result.get('ai_learning_update', {})
                if ai_update:
                    ai_recommended_ss = ai_update.get('recommended_ss', current_ss)
                    ai_multiplier_change = ai_update.get('adjustment', 0)
                
                # Optimizasyon önerilerini al - KRİTİK DÜZELTME
                # Eğer optimized params'ta bu değerler yoksa, orijinal kodla hesapla
                if optimized:
                    recommended_initial_stock = optimized.get('recommended_initial_stock', current_stock * 1.5)
                    recommended_eoq = optimized.get('optimal_eoq', current_eoq * 1.5)
                    recommended_ss = optimized.get('safety_stock', current_ss * 1.2)
                    recommended_rop = optimized.get('optimal_rop', (material['lead_time_days'] / 6) * np.mean(material['historical_demand']) + recommended_ss)
                else:
                    # Fallback hesaplamalar
                    mean_demand = np.mean(material['historical_demand']) if material['historical_demand'] else 0
                    lead_time_weeks = material['lead_time_days'] / 6.0
                    lead_time_demand = mean_demand * lead_time_weeks
                    recommended_ss = max(current_ss, lead_time_demand * 0.5)
                    recommended_rop = lead_time_demand + recommended_ss
                    recommended_eoq = max(current_eoq, recommended_rop * 0.5)
                    recommended_initial_stock = max(current_stock, recommended_rop * 1.2)
                
                # Excel satırı oluştur
                row = {
                    # Temel bilgiler
                    'Malzeme_Kodu': material_code,
                    'Malzeme_Aciklama': material['description'][:50],
                    'Mal_Grubu': material['group'],
                    
                    # Mevcut değerler
                    'Dönem_Başı_Stok': int(current_stock),
                    'Termin_Süresi': int(material['lead_time_days']),
                    'EOQ': int(current_eoq),
                    'AI_Safety_Stock': round(current_ss, 2),
                    
                    # Simülasyon sonuçları
                    'Servis_Seviyesi': round(service_level, 6),
                    'Service_Gap': round(service_gap * 100, 2),
                    'Stok_Tükenme_Olasılığı': round(stockout_prob, 6),
                    'CVaR_95': round(cvar, 2),
                    'Tail_Risk': round(tail_risk, 3),
                    'CV': round(cv, 4),
                    
                    # AI analizi
                    'Pattern': pattern,
                    'AI_Çarpan': round(ai_multiplier, 2),
                    'AI_Önerilen_SS': round(ai_recommended_ss, 2),
                    'AI_Çarpan_Değişimi': round(ai_multiplier_change, 2),
                    
                    # OPTİMİZASYON ÖNERİLERİ
                    'Önerilen_Başlangıç_Stok': int(round(recommended_initial_stock)),
                    'Başlangıç_Stok_Fark': int(round(recommended_initial_stock - current_stock)),
                    'Önerilen_EOQ': int(round(recommended_eoq)),
                    'EOQ_Fark': int(round(recommended_eoq - current_eoq)),
                    'Önerilen_Safety_Stock': int(round(recommended_ss)),
                    'Safety_Stock_Fark': int(round(recommended_ss - current_ss)),
                    'Önerilen_ROP': int(round(recommended_rop)),
                    'Önerilen_ROP_Fark': int(round(recommended_rop - current_stock)),
                    
                    # Optimizasyon detayları - KRİTİK DÜZELTME
                    'Tail_Risk_Faktörü': round(optimized.get('tail_risk_factor', 1.0), 1) if optimized else 1.0,
                    'Pattern_Çarpanı': round(optimized.get('pattern_multiplier', 1.0), 3) if optimized else 1.0,
                    'Tarihsel_Tail_Risk': round(optimized.get('historical_tail_risk', 0.3), 3) if optimized else 0.3,
                    'Servis_Seviyesi_Öneri': round(optimized.get('service_level', 0.95), 2) if optimized else 0.95,
                    'Risk_Seviyesi': optimized.get('risk_level', 'NORMAL') if optimized else 'NORMAL',
                    
                    # NEW: Model kullanım kolonları (kanıt)
                    'Model_use_copula': bool(mc_usage.get('use_copula', False)),
                    'Model_copula_orders': int(mc_usage.get('copula_orders', 0)),
                    'Model_fallback_lt_orders': int(mc_usage.get('fallback_lt_orders', 0)),

                    'Model_use_regime': bool(mc_usage.get('use_regime', False)),

                    'Model_use_adaptive_ss': bool(mc_usage.get('use_adaptive_ss', False)),
                    'Model_adaptive_updates': int(mc_usage.get('adaptive_updates', 0)),

                    # Tarih
                    'Simülasyon_Tarihi': result.get('timestamp', datetime.now().isoformat())


                }
                
                # --- NEW: Optimization_Analysis için özet satır ---
                target_sl = 0.95
                tuning = getattr(self.simulator, "tuning", None)
                if tuning is not None:
                    try:
                        target_sl = float(getattr(tuning, "target_service_level", 0.95))
                    except:
                        target_sl = 0.95

                service_gap_pct = (service_level - target_sl) * 100

                # demand metrikleri (mean, lt_demand) – material_info'da yoksa material_data'dan çek
                hist = material.get("historical_demand", None)
                if not hist and hasattr(self.simulator, "material_data"):
                    md = self.simulator.material_data.get(material_code, {}) or {}
                    hist = md.get("historical_demand", []) or []
                hist = list(hist) if isinstance(hist, (list, tuple, np.ndarray)) else []

                mean_demand = float(np.mean(hist)) if len(hist) > 0 else 0.0
                lt_days = float(material.get("lead_time_days", 0) or 0.0)
                lt_weeks = lt_days / 6.0
                lt_demand = mean_demand * lt_weeks

                ai_ss_val = float(ai_analysis.get("ai_ss", 0) or 0.0)
                rop_calc = lt_demand + ai_ss_val
                stock_over_rop = (current_stock / rop_calc) if rop_calc > 0 else 0.0

                # --- NEW: Supplier performance impact (güvenli) ---
                supplier_factor = 1.0

                # 1) result içinde varsa al
                if isinstance(result, dict):
                    supplier_factor = max(0.5, min(2.5, supplier_factor))

                # 2) material_info içinde varsa al
                if isinstance(material, dict):
                    supplier_factor = float(material.get("supplier_factor_eff", 1.0) or 1.0)

                # 3) sim_params/ai_analysis içinden gelebilir
                if isinstance(ai_analysis, dict):
                    supplier_factor = float(ai_analysis.get("supplier_factor", supplier_factor) or supplier_factor)

                # clamp (çok uçmasın)
                supplier_factor = max(0.5, min(2.5, supplier_factor))

                eff_lt_days = eff_lt_days = float(material.get("lead_time_days", 0) or 0.0) * supplier_factor

                opt_lines.append({
                    "Malzeme_Kodu": material_code,
                    "Grup": material["group"],
                    "Servis_%": round(service_level * 100, 2),
                    "Gap_%": round(service_gap_pct, 2),
                    "Stockout_%": round(stockout_prob * 100, 2),
                    "Tail_Risk": round(tail_risk, 3),
                    "Mean_Demand_wk": round(mean_demand, 2),
                    "LT_Demand": round(lt_demand, 2),
                    "AI_SS": round(ai_ss_val, 2),
                    "ROPcalc": round(rop_calc, 2),
                    "Stok/ROP": round(stock_over_rop, 2),
                    "Copula": "AÇIK" if bool(sim_results.get("model_usage", {}).get("use_copula", False)) else "KAPALI",
                    "FB_LT_Orders": int(sim_results.get("model_usage", {}).get("fallback_lt_orders", 0)),
                    "Adaptive_Upd": int(sim_results.get("model_usage", {}).get("adaptive_updates", 0)),
                    "Supplier_Factor": round(supplier_factor, 3),
                    "Eff_LT_Days": round(eff_lt_days, 1),
                    "Supplier_Primary": str(material.get("supplier_primary", material.get("supplier_id", ""))),
                    "Supplier_Mix_Count": int(material.get("supplier_mix_count", 0) or 0),
                })

                data_list.append(row)
            
            # DataFrame oluştur
            df = pd.DataFrame(data_list)
            
            # Sıralama: Tail_Risk'e göre azalan
            if 'Tail_Risk' in df.columns:
                df = df.sort_values('Tail_Risk', ascending=False)
            
            # Excel'e yaz
            with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                df.to_excel(writer, sheet_name='Optimizasyon_Raporu', index=False)
                
                # --- NEW: OPTIMIZATION_ANALYSIS sheet ---
                df_opt = pd.DataFrame(opt_lines)
                if not df_opt.empty:
                    # stokout’a göre azalan (riskli üstte)
                    df_opt = df_opt.sort_values(["Stockout_%", "Tail_Risk"], ascending=False)
                    df_opt.to_excel(writer, sheet_name="OPTIMIZATION_ANALYSIS", index=False)

                # Formatlama - OPENPYXL UYUMLU
                workbook = writer.book
                worksheet = writer.sheets['Optimizasyon_Raporu']
                
                # Kolon genişlikleri
                from openpyxl.utils import get_column_letter
                
                for i, col in enumerate(df.columns, 1):
                    column_width = max(df[col].astype(str).map(len).max(), len(col)) + 2
                    column_letter = get_column_letter(i)
                    
                    # Maksimum genişlik sınırı
                    column_width = min(column_width, 50)
                    worksheet.column_dimensions[column_letter].width = column_width
                
                # Başlık satırı formatı (ilk satır)
                from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
                
                # Başlık font ve dolgu rengi
                header_font = Font(bold=True, color="FFFFFF", size=11)
                header_fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
                header_alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
                
                # Başlık satırı için border
                thin_border = Border(
                    left=Side(style='thin'),
                    right=Side(style='thin'),
                    top=Side(style='thin'),
                    bottom=Side(style='thin')
                )
                
                # Başlık satırına stil uygula
                for cell in worksheet[1]:
                    cell.font = header_font
                    cell.fill = header_fill
                    cell.alignment = header_alignment
                    cell.border = thin_border
                
                # Tüm hücrelere border ekle
                for row in worksheet.iter_rows(min_row=2, max_row=worksheet.max_row, 
                                            min_col=1, max_col=worksheet.max_column):
                    for cell in row:
                        cell.border = thin_border
                
                # Risk seviyesine göre renklendirme (opsiyonel)
                if 'Risk_Seviyesi' in df.columns:
                    risk_col_index = df.columns.get_loc('Risk_Seviyesi') + 1
                    
                    # Risk seviyelerine göre renkler
                    risk_colors = {
                        'ÇOK YÜKSEK': PatternFill(start_color="FF0000", end_color="FF0000", fill_type="solid"),  # Kırmızı
                        'YÜKSEK': PatternFill(start_color="FF9900", end_color="FF9900", fill_type="solid"),  # Turuncu
                        'ORTA-YÜKSEK': PatternFill(start_color="FFFF00", end_color="FFFF00", fill_type="solid"),  # Sarı
                        'ORTA': PatternFill(start_color="FFFF99", end_color="FFFF99", fill_type="solid"),  # Açık Sarı
                        'DÜŞÜK': PatternFill(start_color="00FF00", end_color="00FF00", fill_type="solid"),  # Yeşil
                        'NORMAL': PatternFill(start_color="FFFFFF", end_color="FFFFFF", fill_type="solid")  # Beyaz
                    }
                    
                    # Risk seviyesi hücrelerini renklendir
                    for row_idx, risk_value in enumerate(df['Risk_Seviyesi'], start=2):  # start=2 çünkü başlık satırı 1
                        cell = worksheet.cell(row=row_idx, column=risk_col_index)
                        if risk_value in risk_colors:
                            cell.fill = risk_colors[risk_value]
            
            messagebox.showinfo("Başarılı", f"Excel raporu oluşturuldu:\n{filename}")
            print(f"\n✅ Excel raporu oluşturuldu: {filename}")
            print(f"   Toplam {len(data_list)} malzeme")
            
        except Exception as e:
            messagebox.showerror("Hata", f"Excel oluşturma hatası: {str(e)}")
            import traceback
            traceback.print_exc()


        """Analiz tablosunda görünen satırları Excel'e aktarır."""
        try:
            if not hasattr(self, "analysis_tree"):
                messagebox.showwarning("Uyarı", "Analiz tablosu bulunamadı.")
                return

            rows = []
            for item in self.analysis_tree.get_children():
                rows.append(self.analysis_tree.item(item, "values"))

            if not rows:
                messagebox.showwarning("Uyarı", "Tabloda aktarılacak veri yok.")
                return

            filename = filedialog.asksaveasfilename(
                defaultextension=".xlsx",
                initialfile=f"analiz_ozet_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
                filetypes=[("Excel files", "*.xlsx"), ("All files", "*.*")]
            )
            if not filename:
                return

            cols = [self.analysis_tree.heading(c)["text"] for c in self.analysis_tree["columns"]]
            df = pd.DataFrame(rows, columns=cols)

            with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                df.to_excel(writer, sheet_name='Analiz_Ozet', index=False)

            messagebox.showinfo("Başarılı", f"Excel oluşturuldu:\n{filename}")

        except Exception as e:
            messagebox.showerror("Hata", f"Excel export hatası: {e}")

    def export_filtered_table_to_excel(self):
        """Analiz tablosunda görünen satırları Excel'e aktarır."""
        try:
            if not hasattr(self, "analysis_tree"):
                messagebox.showwarning("Uyarı", "Analiz tablosu bulunamadı.")
                return

            rows = []
            for item in self.analysis_tree.get_children():
                rows.append(self.analysis_tree.item(item, "values"))

            if not rows:
                messagebox.showwarning("Uyarı", "Tabloda aktarılacak veri yok.")
                return

            filename = filedialog.asksaveasfilename(
                defaultextension=".xlsx",
                initialfile=f"analiz_ozet_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
                filetypes=[("Excel files", "*.xlsx"), ("All files", "*.*")]
            )
            if not filename:
                return

            cols = [self.analysis_tree.heading(c)["text"] for c in self.analysis_tree["columns"]]
            df = pd.DataFrame(rows, columns=cols)

            with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                df.to_excel(writer, sheet_name='Analiz_Ozet', index=False)
                # --- NEW: Pay Önerileri (Supplier bazlı önerilen paylar) ---
                rec_rows = self.build_supplier_share_recommendations()

                df_rec = pd.DataFrame(rec_rows) if rec_rows else pd.DataFrame(columns=[
                    "Material_Code","Supplier_ID","Share_Current","Share_Recommended","Delta",
                    "Supplier_Factor","RiskScore_Material","RiskScore_SupplierAdj",
                    "StockoutProb","TailRisk","ServiceLevel","ServiceGap","CVaR95"
                ])

                df_rec.to_excel(writer, sheet_name="Supplier_Share_Recommendations", index=False)

                # kolon genişlikleri
                ws_rec = writer.sheets["Supplier_Share_Recommendations"]
                for i, col in enumerate(df_rec.columns, 1):
                    if df_rec.empty:
                        max_len = len(str(col))
                    else:
                        max_len = max([len(str(col))] + [len(str(x)) for x in df_rec.iloc[:, i-1].astype(str).tolist()])
                    ws_rec.column_dimensions[get_column_letter(i)].width = min(max_len + 2, 45)

                # başlık formatı
                header_font = Font(bold=True, color="FFFFFF")
                header_fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
                header_alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

                for cell in ws_rec[1]:
                    cell.font = header_font
                    cell.fill = header_fill
                    cell.alignment = header_alignment

            messagebox.showinfo("Başarılı", f"Excel oluşturuldu:\n{filename}")

        except Exception as e:
            messagebox.showerror("Hata", f"Excel export hatası: {e}")

    def build_supplier_share_recommendations_legacy(self):
        """
        Material bazlı supplier pay önerileri üretir.
        - Mevcut pay: material_data[code]['suppliers'] içinden gelir (yoksa tek supplier=1)
        - Önerilen pay: supplier_factor düşük olan tedarikçiye daha çok pay (1/factor ile normalize)
        Çıktı: Excel sheet’e yazılacak satır listesi (list[dict])
        """
        material_data = getattr(self.simulator, "material_data", {}) or {}
        sim_results_all = getattr(self.simulator, "simulation_results", {}) or {}

        # Supplier master (factor) kaynağı
        supplier_analyzer = getattr(self.simulator, "supplier_analyzer", None)
        supplier_master = getattr(supplier_analyzer, "supplier_data", {}) if supplier_analyzer else {}

        # hedef servis seviyesi
        tuning = getattr(self.simulator, "tuning", None)
        target_sl = 0.95
        if tuning is not None:
            try:
                target_sl = float(getattr(tuning, "target_service_level", 0.95))
            except:
                target_sl = 0.95

        def _get_factor(supplier_id: str) -> float:
            f = 1.0
            try:
                if supplier_id in supplier_master:
                    f = float(supplier_master[supplier_id].get("supplier_factor", 1.0) or 1.0)
            except:
                f = 1.0
            return max(0.5, min(2.5, f))

        def _material_risk_metrics(code: str):
            r = sim_results_all.get(code, {}) if isinstance(sim_results_all, dict) else {}
            sim = r.get("simulation_results", {}) if isinstance(r, dict) else {}

            stockout = float(np.mean(sim.get("stockout_probability", [0.0])))
            tail = float(r.get("tail_risk", 0.0))
            service = float(sim.get("service_level_actual", 0.0))
            cvar95 = float(sim.get("cvar_95", 0.0))

            service_gap = max(0.0, target_sl - service)

            # Basit bir malzeme risk skoru (senin kullandığın formülle uyumlu)
            risk_material = (0.70 * stockout) + (0.30 * min(1.0, tail)) + (0.50 * service_gap)
            return stockout, tail, service, service_gap, cvar95, risk_material

        # --- NEW: supplier risk havuzu (pay ağırlıklı) ---
        # supplier_risk[sid] = (risk_exposure_sum, share_sum)
        supplier_risk = {}

        def _acc_supplier_risk(sid: str, risk_material: float, share: float):
            if sid not in supplier_risk:
                supplier_risk[sid] = [0.0, 0.0]
            supplier_risk[sid][0] += float(risk_material) * float(share)
            supplier_risk[sid][1] += float(share)

        def _get_supplier_risk(sid: str) -> float:
            if sid not in supplier_risk:
                return 0.0
            s, w = supplier_risk[sid]
            return (s / w) if w > 0 else 0.0


        rows = []

        for code, mat in material_data.items():
            if not isinstance(mat, dict):
                continue

            # malzeme metrikleri
            stockout, tail, service, service_gap, cvar95, risk_material = _material_risk_metrics(code)

            # supplier list
            sup_list = mat.get("suppliers", None)

            # fallback: tek supplier
            if not isinstance(sup_list, list) or not sup_list:
                sid = mat.get("supplier_id") or mat.get("supplier_primary")
                if not sid:
                    continue
                sup_list = [{"supplier_id": sid, "share": 1.0}]

            # mevcut paylar
            cur = []
            for s in sup_list:
                sid = s.get("supplier_id")
                share = float(s.get("share", 0) or 0.0)
                if sid and share > 0:
                    cur.append((sid, share))

            # --- NEW: supplier_risk biriktir (mevcut paylarla) ---
            for sid, cur_share in cur:
                _acc_supplier_risk(sid, risk_material, cur_share)

            if not cur:
                continue

            # önerilen paylar: 1/factor normalize
            weights = []
            for sid, cur_share in cur:
                factor = _get_factor(sid)
                # --- NEW: risk + factor + exposure guard ağırlığı ---
                alpha = 1.0   # factor etkisi
                beta  = 1.5   # supplier risk etkisi
                gamma = 0.7   # exposure guard

                supplier_r = _get_supplier_risk(sid)          # 0..1+ arası olabilir
                w_factor = 1.0 / factor
                w_risk = 1.0 / (1.0 + supplier_r)             # risk arttıkça düşer
                w_guard = 1.0 - min(0.6, float(cur_share))    # pay yüksekse koruma

                w = (w_factor ** alpha) * (w_risk ** beta) * ((0.4 + w_guard) ** gamma)

                weights.append((sid, cur_share, factor, w))

            wsum = sum(w for _, _, _, w in weights) or 1.0

            # önerilen pay (yuvarla + normalize düzeltmesi)
            rec_list = []
            for sid, cur_share, factor, w in weights:
                rec_share = w / wsum
                rec_list.append([sid, cur_share, factor, rec_share])

            # 3 hane rounding
            for r in rec_list:
                r[3] = round(float(r[3]), 3)

            # toplamı 1 yap (son elemana farkı ekle)
            ssum = sum(r[3] for r in rec_list) or 1.0
            rec_list[-1][3] = round(rec_list[-1][3] + (1.0 - ssum), 3)

            # satırları üret
            for sid, cur_share, factor, rec_share in rec_list:
                delta = float(rec_share) - float(cur_share)
                # --- NEW: Delta aralığını sınırla ---
                MIN_DELTA = 0.02
                MAX_DELTA = 0.15

                if delta > 0:
                    delta = min(MAX_DELTA, max(MIN_DELTA, delta))
                else:
                    delta = -min(MAX_DELTA, max(MIN_DELTA, abs(delta)))

                rec_share = float(cur_share) + delta     
                
                total_rec = sum(r[3] for r in rec_list) or 1.0
                for r in rec_list:
                    r[3] = r[3] / total_rec

                risk_supplier_adj = risk_material * factor  # basit “supplier etkili risk” göstergesi

                rows.append({
                    "Material_Code": code,
                    "Supplier_ID": sid,
                    "Share_Current": round(float(cur_share), 3),
                    "Share_Recommended": round(float(rec_share), 3),
                    "Delta": round(delta, 3),
                    "Supplier_Factor": round(float(factor), 3),
                    "RiskScore_Material": round(float(risk_material), 4),
                    "RiskScore_SupplierAdj": round(float(risk_supplier_adj), 4),
                    "StockoutProb": round(float(stockout), 4),
                    "TailRisk": round(float(tail), 4),
                    "ServiceLevel": round(float(service), 4),
                    "ServiceGap": round(float(service_gap), 4),
                    "CVaR95": round(float(cvar95), 2),
                })

        return rows

    def export_supplier_table_to_excel(self, only_selected=False):
        """Tedarikçi özet + mix + kritik + pay önerileri Excel'e aktarır (tek dosya, çok sheet)."""
        try:
            import pandas as pd
            import numpy as np
            from openpyxl.styles import Font, PatternFill, Alignment
            from openpyxl.utils import get_column_letter
            from tkinter import messagebox, filedialog
            from datetime import datetime

            if not hasattr(self, "supplier_tree") or self.supplier_tree is None:
                messagebox.showwarning("Uyarı", "Tedarikçi tablosu bulunamadı!")
                return

            # Satırlar
            if only_selected:
                item_ids = self.supplier_tree.selection()
                if not item_ids:
                    messagebox.showwarning("Uyarı", "Önce tablodan satır seçin!")
                    return
            else:
                item_ids = self.supplier_tree.get_children()
                if not item_ids:
                    messagebox.showwarning("Uyarı", "Tedarikçi tablosu boş!")
                    return

            filename = filedialog.asksaveasfilename(
                defaultextension=".xlsx",
                initialfile=f"tedarikci_analizi_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx",
                filetypes=[("Excel files", "*.xlsx"), ("All files", "*.*")]
            )
            if not filename:
                return

            # ------------------------------------------------------------
            # 1) Supplier_Performance (Treeview özet)  ✅ mismatch fix
            # ------------------------------------------------------------
            cols = list(self.supplier_tree["columns"])  # gerçek kolon anahtarları
            headers = [(self.supplier_tree.heading(c).get("text") or c) for c in cols]

            summary_rows = []
            for iid in item_ids:
                vals = list(self.supplier_tree.item(iid, "values") or [])
                # Treeview bazen extra value döndürebilir → kolon sayısına uydur
                if len(vals) > len(cols):
                    vals = vals[:len(cols)]
                elif len(vals) < len(cols):
                    vals = vals + [""] * (len(cols) - len(vals))
                summary_rows.append(vals)

            df_summary = pd.DataFrame(summary_rows, columns=headers)

            # ------------------------------------------------------------
            # 2) Supplier_Material_Mix + Supplier_Critical_Items
            # ------------------------------------------------------------
            material_data = getattr(self.simulator, "material_data", {}) or {}
            sim_results_all = getattr(self.simulator, "simulation_results", {}) or {}

            tuning = getattr(self.simulator, "tuning", None)
            target_sl = 0.95
            if tuning is not None:
                try:
                    target_sl = float(getattr(tuning, "target_service_level", 0.95))
                except Exception:
                    target_sl = 0.95

            def _material_risk_score(code: str) -> float:
                r = sim_results_all.get(code, {}) if isinstance(sim_results_all, dict) else {}
                sim = r.get("simulation_results", {}) if isinstance(r, dict) else {}
                stockout = float(np.mean(sim.get("stockout_probability", [0.0])))
                tail = float(r.get("tail_risk", 0.0))
                service = float(sim.get("service_level_actual", 0.0))
                service_gap = max(0.0, target_sl - service)
                return (0.70 * stockout) + (0.30 * min(1.0, tail)) + (0.50 * service_gap)

            mix_rows = []
            for code, mat in material_data.items():
                if not isinstance(mat, dict):
                    continue

                desc = (mat.get("description") or "")[:80]
                grp = mat.get("group") or ""
                lt_days = float(mat.get("lead_time_days", 0) or 0.0)

                r = sim_results_all.get(code, {}) if isinstance(sim_results_all, dict) else {}
                sim = r.get("simulation_results", {}) if isinstance(r, dict) else {}
                stockout = float(np.mean(sim.get("stockout_probability", [0.0])))
                service = float(sim.get("service_level_actual", 0.0))
                tail = float(r.get("tail_risk", 0.0))
                cvar95 = float(sim.get("cvar_95", 0.0)) if isinstance(sim, dict) else 0.0

                risk_skor = _material_risk_score(code)

                sup_list = mat.get("suppliers", None)
                if isinstance(sup_list, list) and sup_list:
                    for s in sup_list:
                        sid = s.get("supplier_id")
                        share = float(s.get("share", 0) or 0.0)
                        if not sid or share <= 0:
                            continue
                        mix_rows.append({
                            "Supplier_ID": sid,
                            "Material_Code": code,
                            "Description": desc,
                            "Group": grp,
                            "Share": share,
                            "LeadTime_Days": lt_days,
                            "ServiceLevel": service,
                            "ServiceGap": (target_sl - service),
                            "StockoutProb": stockout,
                            "TailRisk": tail,
                            "CVaR95": cvar95,
                            "Material_RiskSkor": risk_skor,
                            "Risk_Exposure": risk_skor * share,
                        })
                else:
                    sid = mat.get("supplier_id") or mat.get("supplier_primary")
                    if not sid:
                        continue
                    share = 1.0
                    mix_rows.append({
                        "Supplier_ID": sid,
                        "Material_Code": code,
                        "Description": desc,
                        "Group": grp,
                        "Share": share,
                        "LeadTime_Days": lt_days,
                        "ServiceLevel": service,
                        "ServiceGap": (target_sl - service),
                        "StockoutProb": stockout,
                        "TailRisk": tail,
                        "CVaR95": cvar95,
                        "Material_RiskSkor": risk_skor,
                        "Risk_Exposure": risk_skor * share,
                    })

            df_mix = pd.DataFrame(mix_rows) if mix_rows else pd.DataFrame(columns=[
                "Supplier_ID","Material_Code","Description","Group","Share","LeadTime_Days",
                "ServiceLevel","ServiceGap","StockoutProb","TailRisk","CVaR95",
                "Material_RiskSkor","Risk_Exposure"
            ])

            # Supplier bazlı kritik ilk 10 (Risk_Exposure)
            critical_rows = []
            if not df_mix.empty:
                df_mix_sorted = df_mix.sort_values(["Supplier_ID", "Risk_Exposure"], ascending=[True, False])
                for sid, g in df_mix_sorted.groupby("Supplier_ID", sort=True):
                    topk = g.head(10)
                    for _, row in topk.iterrows():
                        critical_rows.append({
                            "Supplier_ID": sid,
                            "Material_Code": row["Material_Code"],
                            "Share": row["Share"],
                            "Risk_Exposure": row["Risk_Exposure"],
                            "Material_RiskSkor": row["Material_RiskSkor"],
                            "StockoutProb": row["StockoutProb"],
                            "TailRisk": row["TailRisk"],
                            "ServiceLevel": row["ServiceLevel"],
                            "ServiceGap": row["ServiceGap"],
                            "LeadTime_Days": row["LeadTime_Days"],
                            "CVaR95": row["CVaR95"],
                            "Description": row["Description"],
                        })

            df_critical = pd.DataFrame(critical_rows) if critical_rows else pd.DataFrame(columns=[
                "Supplier_ID","Material_Code","Share","Risk_Exposure","Material_RiskSkor",
                "StockoutProb","TailRisk","ServiceLevel","ServiceGap","LeadTime_Days","CVaR95","Description"
            ])

            # ------------------------------------------------------------
            # 3) Supplier_Share_Recommendations (+ TopChanges + Summary)
            # ------------------------------------------------------------
            rec_rows = getattr(self, "supplier_share_recommendations", None)
            if rec_rows is None and hasattr(self, "build_supplier_share_recommendations"):
                rec_rows = self.build_supplier_share_recommendations()

            df_rec = pd.DataFrame(rec_rows) if rec_rows else pd.DataFrame(columns=[
                "Material_Code","Supplier_ID","Share_Current","Share_Recommended","Delta",
                "Supplier_Factor","RiskScore_Material","RiskScore_SupplierAdj",
                "StockoutProb","TailRisk","ServiceLevel","ServiceGap","CVaR95"
            ])

            if not df_rec.empty and "Delta" in df_rec.columns:
                df_top_inc = df_rec.sort_values("Delta", ascending=False).head(30).copy()
                df_top_dec = df_rec.sort_values("Delta", ascending=True).head(30).copy()
                df_top_inc["ChangeType"] = "Increase"
                df_top_dec["ChangeType"] = "Decrease"
                df_top = pd.concat([df_top_inc, df_top_dec], ignore_index=True)
            else:
                df_top = pd.DataFrame(columns=list(df_rec.columns) + ["ChangeType"])

            if not df_rec.empty and "Supplier_ID" in df_rec.columns:
                df_share_sum = (df_rec.groupby("Supplier_ID", as_index=False)
                                .agg(Net_Delta=("Delta","sum"),
                                    Avg_Factor=("Supplier_Factor","mean"),
                                    Avg_RiskMat=("RiskScore_Material","mean"),
                                    Rows=("Material_Code","count")))
                df_share_sum = df_share_sum.sort_values("Net_Delta", ascending=False)
            else:
                df_share_sum = pd.DataFrame(columns=["Supplier_ID","Net_Delta","Avg_Factor","Avg_RiskMat","Rows"])

            # ------------------------------------------------------------
            # Excel write + basit format
            # ------------------------------------------------------------
            with pd.ExcelWriter(filename, engine="openpyxl") as writer:
                df_summary.to_excel(writer, sheet_name="Supplier_Performance", index=False)
                df_mix.to_excel(writer, sheet_name="Supplier_Material_Mix", index=False)
                df_critical.to_excel(writer, sheet_name="Supplier_Critical_Items", index=False)

                df_rec.to_excel(writer, sheet_name="Supplier_Share_Recommendations", index=False)
                df_top.to_excel(writer, sheet_name="Supplier_Share_TopChanges", index=False)
                df_share_sum.to_excel(writer, sheet_name="Supplier_Share_Summary", index=False)

                # Header format helper
                def _format_header(ws):
                    header_font = Font(bold=True, color="FFFFFF")
                    header_fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
                    header_alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
                    for cell in ws[1]:
                        cell.font = header_font
                        cell.fill = header_fill
                        cell.alignment = header_alignment

                def _autosize(ws, df, max_w=45):
                    for i, col in enumerate(df.columns, 1):
                        if df.empty:
                            max_len = len(str(col))
                        else:
                            max_len = max([len(str(col))] + [len(str(x)) for x in df.iloc[:, i-1].astype(str).tolist()])
                        ws.column_dimensions[get_column_letter(i)].width = min(max_len + 2, max_w)

                sheets = {
                    "Supplier_Performance": df_summary,
                    "Supplier_Material_Mix": df_mix,
                    "Supplier_Critical_Items": df_critical,
                    "Supplier_Share_Recommendations": df_rec,
                    "Supplier_Share_TopChanges": df_top,
                    "Supplier_Share_Summary": df_share_sum,
                }

                for sh, df in sheets.items():
                    ws = writer.sheets[sh]
                    _format_header(ws)
                    _autosize(ws, df, max_w=50)

                # İsteğin: “olması gereken aralık” label'ı (üstte açıklama satırı)
                # Share önerileri sheet’ine 1 satır ekleyelim:
                if "Supplier_Share_Recommendations" in writer.sheets:
                    ws = writer.sheets["Supplier_Share_Recommendations"]
                    ws.insert_rows(1)
                    ws["A1"] = "Not: Share_Recommended 0-1 aralığında olmalı ve her Material_Code için toplam share = 1.00 olacak şekilde normalize edilir."
                    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=max(1, ws.max_column))
                    ws["A1"].alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
                    ws["A1"].font = Font(bold=True)

            messagebox.showinfo("Başarılı", f"Tedarikçi raporu oluşturuldu:\n{filename}")
            print(f"✅ Supplier Excel export: {filename}")

        except Exception as e:
            from tkinter import messagebox
            messagebox.showerror("Hata", f"Supplier Excel export hatası: {str(e)}")
            import traceback
            traceback.print_exc()

    def export_applied_changes_to_excel(self, changes: list, filepath: str):
        from openpyxl import Workbook
        from openpyxl.utils import get_column_letter

        wb = Workbook()
        ws = wb.active
        ws.title = "Applied_Changes"

        headers = ["Material_Code", "Supplier_ID", "OldShare", "NewShare", "Delta"]
        ws.append(headers)

        for c in changes:
            ws.append([
                c.get("Material_Code",""),
                c.get("Supplier_ID",""),
                float(c.get("OldShare",0.0) or 0.0),
                float(c.get("NewShare",0.0) or 0.0),
                float(c.get("Delta",0.0) or 0.0),
            ])

        # basit kolon genişliği
        for col in range(1, len(headers)+1):
            ws.column_dimensions[get_column_letter(col)].width = 18

        wb.save(filepath)

    #Excel

    def create_visualizations(self):
        """Seçilen malzeme için görselleştirme oluştur (GUI için)"""
        if not hasattr(self.simulator, 'simulation_results') or not self.simulator.simulation_results:
            messagebox.showwarning("Uyarı", "Önce simülasyon çalıştırın!")
            return
        
        # Malzeme kodu al
        material_code = self.viz_material_var.get()
        if not material_code:
            messagebox.showwarning("Uyarı", "Lütfen bir malzeme seçin!")
            return
        
        if material_code not in self.simulator.simulation_results:
            messagebox.showwarning("Uyarı", f"{material_code} için simülasyon sonucu yok!")
            return
        
        # Çıktı dizini seç
        output_dir = filedialog.askdirectory(title="Görselleştirmeleri kaydetmek için klasör seçin")
        if not output_dir:
            return
        
        try:
            # AIInventorySimulator'daki create_visualizations metodunu çağır
            success = self.simulator.create_visualizations(material_code, output_dir)
            
            if success:
                messagebox.showinfo("Başarılı", 
                    f"Görselleştirmeler oluşturuldu!\n{output_dir}")
                
                # Oluşturulan resmi göster
                img_path = os.path.join(output_dir, f'{material_code}_viz.png')
                if os.path.exists(img_path):
                    self.display_visualization(img_path)
            else:
                messagebox.showerror("Hata", "Görselleştirmeler oluşturulamadı!")
                
        except Exception as e:
            messagebox.showerror("Hata", f"Görselleştirme hatası: {str(e)}")
            import traceback
            traceback.print_exc()

    def create_all_visualizations(self):
        """Tüm malzemeler için görselleştirme oluştur (GUI için)"""
        if not hasattr(self.simulator, 'simulation_results') or not self.simulator.simulation_results:
            messagebox.showwarning("Uyarı", "Önce simülasyon çalıştırın!")
            return
        
        # Çıktı dizini seç
        output_dir = filedialog.askdirectory(title="Görselleştirmeleri kaydetmek için klasör seçin")
        if not output_dir:
            return
        
        materials = list(self.simulator.simulation_results.keys())
        total = len(materials)
        
        if total == 0:
            messagebox.showwarning("Uyarı", "Simülasyon sonucu bulunamadı!")
            return
        
        # Progress dialog
        progress_dialog = tk.Toplevel(self.root)
        progress_dialog.title("Görselleştirme İlerlemesi")
        progress_dialog.geometry("400x150")
        
        progress_var = tk.DoubleVar()
        progress_bar = ttk.Progressbar(progress_dialog, variable=progress_var, maximum=100)
        progress_bar.pack(fill=tk.X, padx=20, pady=20)
        
        progress_label = ttk.Label(progress_dialog, text="Hazırlanıyor...")
        progress_label.pack(pady=10)
        
        def update_progress(current, total):
            progress = (current / total) * 100
            progress_var.set(progress)
            progress_label.config(text=f"{current}/{total} ({progress:.1f}%)")
            progress_dialog.update()
        
        # Thread'de çalıştır
        def worker():
            try:
                for i, material_code in enumerate(materials, 1):
                    progress_dialog.after(0, update_progress, i, total)
                    
                    try:
                        self.simulator.create_visualizations(material_code, output_dir)
                    except Exception as e:
                        print(f"{material_code} görselleştirme hatası: {e}")
                
                progress_dialog.after(0, progress_dialog.destroy)
                self.root.after(0, lambda: messagebox.showinfo("Başarılı",
                    f"Tüm görselleştirmeler oluşturuldu!\n{output_dir}\nToplam: {total} malzeme"))
                
            except Exception as e:
                progress_dialog.after(0, progress_dialog.destroy)
                self.root.after(0, lambda: messagebox.showerror("Hata",
                    f"Görselleştirme hatası: {str(e)}"))
        
        threading.Thread(target=worker, daemon=True).start()
        progress_dialog.transient(self.root)
        progress_dialog.grab_set()

    def show_ai_learning_status(self):
        """AI öğrenme durumunu göster"""
        text = "🤖 AI ÖĞRENME DURUMU\n"
        text += "=" * 50 + "\n\n"
        
        # Pattern çarpanlarını göster
        pattern_multipliers = {}
        
        # Çarpanları topla
        if hasattr(self.simulator.ai_system, 'learning_system'):
            pattern_multipliers = self.simulator.ai_system.learning_system.pattern_multipliers
        elif hasattr(self.simulator.ai_system, 'pattern_multipliers'):
            pattern_multipliers = self.simulator.ai_system.pattern_multipliers
        
        if pattern_multipliers:
            text += "📊 PATTERN ÇARPANLARI:\n"
            for key, value in list(pattern_multipliers.items())[:20]:  # İlk 20'yi göster
                # Güvenli formatlama
                if isinstance(value, (int, float, np.floating)):
                    text += f"  • {key}: {float(value):.3f}\n"
                elif isinstance(value, dict):
                    # dict'i tek satır kısa göster
                    try:
                        import json
                        text += f"  • {key}: {json.dumps(value, ensure_ascii=False)[:300]}\n"
                    except:
                        text += f"  • {key}: {str(value)[:300]}\n"
                elif isinstance(value, list):
                    text += f"  • {key}: list(len={len(value)})\n"
                else:
                    text += f"  • {key}: {str(value)}\n"
        else:
            text += "⚠️ Pattern çarpanı bulunamadı\n"
        
        # Simulation learner durumu
        if hasattr(self.simulator, 'simulation_learner'):
            text += f"\n🎲 SIMÜLASYON ÖĞRENME:\n"
            text += f"  • Öğrenme kayıtları: {len(self.simulator.simulation_learner.simulation_loss_history)}\n"
            
            if self.simulator.simulation_learner.simulation_loss_history:
                last_record = self.simulator.simulation_learner.simulation_loss_history[-1]
                text += f"  • Son güncelleme: {last_record.get('timestamp', '')}\n"
                text += f"  • Pattern: {last_record.get('pattern', '')}\n"
                text += f"  • Eski çarpan: {last_record.get('old_multiplier', 0):.3f}\n"
                text += f"  • Yeni çarpan: {last_record.get('new_multiplier', 0):.3f}\n"
        
        # Simülasyon sonuçları
        if self.simulator.simulation_results:
            text += f"\n📈 SIMÜLASYON SONUÇLARI:\n"
            text += f"  • Simüle edilen malzeme: {len(self.simulator.simulation_results)}\n"
            
            # Servis seviyesi ortalaması
            service_levels = []
            for result in self.simulator.simulation_results.values():
                if result:
                    service_levels.append(result['simulation_results'].get('service_level_actual', 0))
            
            if service_levels:
                text += f"  • Ortalama servis seviyesi: {np.mean(service_levels):.3f}\n"
        
        # Bilgi mesajı olarak göster
        messagebox.showinfo("AI Öğrenme Durumu", text)

    def schedule_next_check(self, material_code):
        """1 ay sonra kontrol için hatırlatma ayarla"""
        from datetime import datetime, timedelta
        
        next_check = datetime.now() + timedelta(days=30)
        
        # Hatırlatma dosyasına kaydet
        try:
            reminder_file = "stok_kontrol_hatirlatmalari.json"
            reminders = []
            
            if os.path.exists(reminder_file):
                with open(reminder_file, 'r', encoding='utf-8') as f:
                    reminders = json.load(f)
            
            new_reminder = {
                'material_code': material_code,
                'check_date': next_check.strftime('%Y-%m-%d'),
                'set_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'status': 'pending'
            }
            
            reminders.append(new_reminder)
            
            with open(reminder_file, 'w', encoding='utf-8') as f:
                json.dump(reminders, f, indent=2, ensure_ascii=False)
            
            messagebox.showinfo("Hatırlatma Ayarlandı", 
                f"{material_code} için bir sonraki kontrol tarihi: {next_check.strftime('%d.%m.%Y')}\n"
                f"Hatırlatma kaydedildi.")
            
        except Exception as e:
            messagebox.showwarning("Uyarı", 
                f"Hatırlatma kaydedilemedi: {str(e)}\n"
                f"Lütfen {next_check.strftime('%d.%m.%Y')} tarihini not alın.")

# parametre
    def _conservative_apply_cfg(self):
        return {
            "TOPK": 10,          # konservatifte maksimum uygulanacak malzeme sayısı
            "MAX_DELTA": 0.10,   # tek apply’da +/-%10’dan fazla oynama yok
            "MIN_SHARE": 0.05,   # supplier payı %5 altına düşmesin (multi-supplier ise)
            "MAX_SHARE": 0.80,   # supplier payı %80 üstüne çıkmasın (multi-supplier ise)
            "NORMALIZE_TOL": 1e-6,
        }
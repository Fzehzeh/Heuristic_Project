"""
Yardımcı fonksiyonlar
Graf Boyama Genetik Algoritma Projesi
src/utils.py
"""

import os
import json
import time
import logging
from datetime import datetime
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd

def ensure_directories():
    """Gerekli dizinleri oluştur"""
    dirs = [
        'results', 
        'results/plots', 
        'results/reports', 
        'results/experiments',
        'results/csv',
        'data/graphs',
        'data/benchmark'
    ]
    
    created_dirs = []
    for directory in dirs:
        if not os.path.exists(directory):
            os.makedirs(directory)
            created_dirs.append(directory)
    
    if created_dirs:
        print(f"📁 Oluşturulan dizinler: {', '.join(created_dirs)}")
    
    return created_dirs

def save_results(results: Dict, filename: str, directory: str = 'results'):
    """Sonuçları JSON dosyasına kaydet"""
    ensure_directories()
    filepath = os.path.join(directory, filename)
    
    # Datetime ve numpy objelerini serialize et
    def json_serializer(obj):
        if isinstance(obj, datetime):
            return obj.isoformat()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(f"Object {obj} is not JSON serializable")
    
    try:
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, default=json_serializer, ensure_ascii=False)
        
        print(f"💾 Sonuçlar kaydedildi: {filepath}")
        return filepath
    except Exception as e:
        print(f"❌ Dosya kaydetme hatası: {e}")
        return None

def load_results(filename: str, directory: str = 'results') -> Optional[Dict]:
    """JSON dosyasından sonuçları yükle"""
    filepath = os.path.join(directory, filename)
    
    if not os.path.exists(filepath):
        print(f"⚠️ Dosya bulunamadı: {filepath}")
        return None
    
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"❌ Dosya yükleme hatası: {e}")
        return None

def create_timestamp() -> str:
    """Zaman damgası oluştur (dosya adları için)"""
    return datetime.now().strftime('%Y%m%d_%H%M%S')

def create_readable_timestamp() -> str:
    """Okunabilir zaman damgası oluştur"""
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')

def print_banner(title: str, width: int = 60):
    """Başlık banner'ı yazdır"""
    print("\n" + "=" * width)
    print(f"  {title}".center(width))
    print("=" * width)

def print_section(title: str, width: int = 50):
    """Bölüm başlığı yazdır"""
    print(f"\n{'-' * width}")
    print(f"  {title}")
    print(f"{'-' * width}")

def print_results_summary(results: Dict, graph_name: str = ""):
    """Sonuç özetini yazdır"""
    print_banner("SONUÇ ÖZETİ")
    
    if graph_name:
        print(f"📊 Graf: {graph_name}")
    
    print(f"🎨 Kullanılan renk sayısı: {results.get('colors_used', 'N/A')}")
    print(f"✅ Geçerli çözüm: {'Evet' if results.get('is_valid_coloring', False) else 'Hayır'}")
    print(f"⚠️ Çakışma sayısı: {results.get('conflicts', 'N/A')}")
    print(f"⏱️ Çalışma süresi: {results.get('total_time', 0):.2f} saniye")
    print(f"🔄 Nesil sayısı: {results.get('generations_run', 'N/A')}")
    print(f"📊 En iyi fitness: {results.get('best_fitness', 'N/A'):.2f}")
    
    # Benchmark karşılaştırması
    if 'colors_used' in results:
        colors = results['colors_used']
        if colors <= 10:
            quality = "🏆 Mükemmel"
        elif colors <= 15:
            quality = "👍 İyi"
        elif colors <= 20:
            quality = "👌 Kabul edilebilir"
        else:
            quality = "⚠️ Geliştirilmeli"
        
        print(f"🎯 Çözüm kalitesi: {quality}")

def setup_matplotlib():
    """Matplotlib ayarlarını yap"""
    try:
        import matplotlib.pyplot as plt
        plt.style.use('default')
        plt.rcParams['figure.figsize'] = (12, 8)
        plt.rcParams['font.size'] = 10
        plt.rcParams['axes.grid'] = True
        plt.rcParams['grid.alpha'] = 0.3
        plt.rcParams['savefig.dpi'] = 300
        plt.rcParams['savefig.bbox'] = 'tight'
        print("🎨 Matplotlib ayarları yapıldı")
    except ImportError:
        print("⚠️ Matplotlib yüklenmemiş")

def setup_logging(log_file: str = 'results/ga_log.txt'):
    """Logging ayarlarını yap"""
    ensure_directories()
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    
    return logging.getLogger(__name__)

class Timer:
    """Basit timer sınıfı"""
    
    def __init__(self):
        self.start_time = None
        self.end_time = None
    
    def start(self):
        """Timer'ı başlat"""
        self.start_time = time.time()
        return self
    
    def stop(self):
        """Timer'ı durdur ve süreyi döndür"""
        if self.start_time is None:
            return 0
        
        self.end_time = time.time()
        return self.end_time - self.start_time
    
    def elapsed(self):
        """Geçen süreyi döndür (timer durmadan)"""
        if self.start_time is None:
            return 0
        
        return time.time() - self.start_time
    
    def __enter__(self):
        """Context manager için"""
        return self.start()
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager için"""
        elapsed = self.stop()
        print(f"⏱️ İşlem süresi: {elapsed:.2f} saniye")

class ProgressTracker:
    """İlerleme takip sınıfı"""
    
    def __init__(self, total_steps: int, description: str = "İşlem"):
        self.total_steps = total_steps
        self.current_step = 0
        self.description = description
        self.start_time = time.time()
    
    def update(self, step: int = None):
        """İlerlemeyi güncelle"""
        if step is not None:
            self.current_step = step
        else:
            self.current_step += 1
        
        # İlerleme yüzdesi
        progress = (self.current_step / self.total_steps) * 100
        
        # Tahmini kalan süre
        elapsed = time.time() - self.start_time
        if self.current_step > 0:
            estimated_total = (elapsed / self.current_step) * self.total_steps
            remaining = estimated_total - elapsed
        else:
            remaining = 0
        
        # Progress bar
        bar_length = 30
        filled = int(bar_length * progress / 100)
        bar = "█" * filled + "-" * (bar_length - filled)
        
        print(f"\r{self.description}: [{bar}] {progress:.1f}% "
              f"({self.current_step}/{self.total_steps}) "
              f"Kalan: {remaining:.0f}s", end="", flush=True)
        
        if self.current_step >= self.total_steps:
            print()  # Yeni satır

def format_time(seconds: float) -> str:
    """Süreyi okunabilir formatta döndür"""
    if seconds < 60:
        return f"{seconds:.2f} saniye"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes} dakika {secs:.1f} saniye"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours} saat {minutes} dakika {secs:.0f} saniye"

def calculate_statistics(data: List[float]) -> Dict[str, float]:
    """Temel istatistikleri hesapla"""
    if not data:
        return {}
    
    data_array = np.array(data)
    
    return {
        'mean': float(np.mean(data_array)),
        'std': float(np.std(data_array)),
        'min': float(np.min(data_array)),
        'max': float(np.max(data_array)),
        'median': float(np.median(data_array)),
        'q25': float(np.percentile(data_array, 25)),
        'q75': float(np.percentile(data_array, 75)),
        'count': len(data)
    }

def compare_algorithms(results_dict: Dict[str, Dict]) -> pd.DataFrame:
    """Algoritma sonuçlarını karşılaştır"""
    comparison_data = []
    
    for algo_name, result in results_dict.items():
        comparison_data.append({
            'Algorithm': algo_name,
            'Colors_Used': result.get('colors_used', float('inf')),
            'Is_Valid': result.get('is_valid_coloring', False),
            'Conflicts': result.get('conflicts', float('inf')),
            'Runtime': result.get('total_time', float('inf')),
            'Generations': result.get('generations_run', 0),
            'Fitness': result.get('best_fitness', float('-inf'))
        })
    
    df = pd.DataFrame(comparison_data)
    
    # En iyi sonuçları vurgula
    if not df.empty:
        df['Rank_Colors'] = df['Colors_Used'].rank(method='min')
        df['Rank_Runtime'] = df['Runtime'].rank(method='min')
    
    return df

def export_to_csv(data: Dict, filename: str, directory: str = 'results/csv'):
    """Verileri CSV formatında dışa aktar"""
    ensure_directories()
    filepath = os.path.join(directory, filename)
    
    try:
        if isinstance(data, dict):
            # Dict'i DataFrame'e çevir
            df = pd.DataFrame([data])
        elif isinstance(data, list):
            df = pd.DataFrame(data)
        else:
            df = data
        
        df.to_csv(filepath, index=False, encoding='utf-8')
        print(f"📊 CSV dosyası kaydedildi: {filepath}")
        return filepath
    
    except Exception as e:
        print(f"❌ CSV kaydetme hatası: {e}")
        return None

def print_system_info():
    """Sistem bilgilerini yazdır"""
    import platform
    import sys
    
    print_section("SİSTEM BİLGİLERİ")
    print(f"🖥️ İşletim Sistemi: {platform.system()} {platform.release()}")
    print(f"🐍 Python Sürümü: {sys.version.split()[0]}")
    print(f"📦 Platform: {platform.platform()}")
    print(f"💾 Çalışma Dizini: {os.getcwd()}")
    
    # Paket sürümlerini kontrol et
    try:
        import numpy
        print(f"🔢 NumPy: {numpy.__version__}")
    except ImportError:
        print("⚠️ NumPy yüklenmemiş")
    
    try:
        import matplotlib
        print(f"📊 Matplotlib: {matplotlib.__version__}")
    except ImportError:
        print("⚠️ Matplotlib yüklenmemiş")
    
    try:
        import pandas
        print(f"🐼 Pandas: {pandas.__version__}")
    except ImportError:
        print("⚠️ Pandas yüklenmemiş")

def validate_environment():
    """Çevre geçerliliğini kontrol et"""
    issues = []
    
    # Gerekli paketleri kontrol et
    required_packages = ['numpy', 'matplotlib', 'networkx', 'pandas']
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            issues.append(f"Eksik paket: {package}")
    
    # Dizinleri kontrol et
    required_dirs = ['data/graphs']
    for directory in required_dirs:
        if not os.path.exists(directory):
            issues.append(f"Eksik dizin: {directory}")
    
    if issues:
        print("⚠️ Çevre sorunları:")
        for issue in issues:
            print(f"  - {issue}")
        return False
    else:
        print("✅ Çevre geçerli!")
        return True

def main():
    """Test için ana fonksiyon"""
    print_banner("YARDIMCI FONKSİYONLAR TEST")
    
    # Sistem bilgilerini yazdır
    print_system_info()
    
    # Çevreyi doğrula
    validate_environment()
    
    # Dizinleri oluştur
    ensure_directories()
    
    # Matplotlib'i ayarla
    setup_matplotlib()
    
    # Test verisi
    test_data = {
        'test_timestamp': create_readable_timestamp(),
        'test_results': [1, 2, 3, 4, 5],
        'test_stats': calculate_statistics([1, 2, 3, 4, 5])
    }
    
    # Dosya kaydetme testi
    filename = f"test_utils_{create_timestamp()}.json"
    save_results(test_data, filename)
    
    # Dosya yükleme testi
    loaded_data = load_results(filename)
    if loaded_data:
        print("✅ Dosya kaydetme/yükleme testi başarılı!")
    
    # Timer testi
    print("\n⏱️ Timer testi...")
    with Timer():
        time.sleep(0.1)
    
    print("\n✅ Tüm testler tamamlandı!")

if __name__ == "__main__":
    main()
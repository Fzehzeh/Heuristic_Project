#!/usr/bin/env python3
"""
Graf Boyama GA Projesi - Kolay Başlatma Script'i
Bu script projenin ilk kurulum ve testini yapar
"""

import os
import sys
import subprocess
import importlib

def check_python_version():
    """Python versiyonunu kontrol et"""
    if sys.version_info < (3, 7):
        print("❌ Python 3.7+ gerekli!")
        print(f"   Mevcut versiyon: {sys.version}")
        return False
    
    print(f"✅ Python {sys.version.split()[0]} - Uygun!")
    return True

def install_requirements():
    """Gerekli paketleri yükle"""
    print("\n📦 Gerekli paketler kontrol ediliyor...")
    
    required_packages = [
        'numpy', 'matplotlib', 'networkx', 'pandas', 'seaborn'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            importlib.import_module(package)
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package} - Eksik!")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n🚀 Eksik paketler yükleniyor: {', '.join(missing_packages)}")
        
        try:
            # requirements.txt varsa onu kullan
            if os.path.exists('requirements.txt'):
                subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'])
            else:
                # Temel paketleri yükle
                basic_requirements = [
                    'numpy>=1.21.0',
                    'matplotlib>=3.4.0', 
                    'networkx>=2.6.0',
                    'pandas>=1.3.0',
                    'seaborn>=0.11.0'
                ]
                for package in basic_requirements:
                    subprocess.check_call([sys.executable, '-m', 'pip', 'install', package])
            
            print("✅ Paket yükleme tamamlandı!")
            return True
            
        except subprocess.CalledProcessError:
            print("❌ Paket yükleme başarısız!")
            print("Manuel yükleme: pip install -r requirements.txt")
            return False
    
    print("✅ Tüm gerekli paketler mevcut!")
    return True

def setup_directories():
    """Gerekli dizinleri oluştur"""
    print("\n📁 Dizin yapısı oluşturuluyor...")
    
    directories = [
        'data',
        'data/graphs', 
        'data/benchmark',
        'results',
        'results/plots',
        'results/reports', 
        'results/experiments',
        'results/csv'
    ]
    
    created = []
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            created.append(directory)
            print(f"📁 Oluşturuldu: {directory}")
        else:
            print(f"✅ Mevcut: {directory}")
    
    if created:
        print(f"✅ {len(created)} yeni dizin oluşturuldu!")
    else:
        print("✅ Tüm dizinler zaten mevcut!")
    
    return True

def create_sample_graphs():
    """Örnek graf dosyaları oluştur"""
    print("\n📊 Örnek graf dosyaları oluşturuluyor...")
    
    try:
        # Basit graflar oluştur
        graphs_to_create = {
            'triangle': [(0, 1), (1, 2), (2, 0)],  # 3 renk
            'square': [(0, 1), (1, 2), (2, 3), (3, 0)],  # 2 renk  
            'complete_4': [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)],  # 4 renk
            'wheel_5': [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)]  # 4 renk
        }
        
        for name, edges in graphs_to_create.items():
            filename = f'data/graphs/test_{name}.txt'
            
            if not os.path.exists(filename):
                # Düğüm sayısını hesapla
                vertices = set()
                for u, v in edges:
                    vertices.add(u)
                    vertices.add(v)
                
                n_vertices = len(vertices)
                n_edges = len(edges)
                
                with open(filename, 'w') as f:
                    f.write(f"{n_vertices} {n_edges}\n")
                    for u, v in edges:
                        f.write(f"{u} {v}\n")
                
                print(f"📊 Oluşturuldu: {filename}")
            else:
                print(f"✅ Mevcut: {filename}")
        
        print("✅ Örnek graflar hazır!")
        return True
        
    except Exception as e:
        print(f"⚠️ Graf oluşturma hatası: {e}")
        return False

def test_imports():
    """Import testleri yap"""
    print("\n🧪 Import testleri...")
    
    imports_to_test = [
        ('src', 'Ana paket'),
        ('src.utils', 'Yardımcı fonksiyonlar'),
        ('src.config', 'Konfigürasyon'), 
        ('src.core', 'Çekirdek modül'),
        ('src.core.graph_loader', 'Graf yükleyici'),
        ('src.core.genetic_operators', 'Genetik operatörler')
    ]
    
    success_count = 0
    
    for module_name, description in imports_to_test:
        try:
            importlib.import_module(module_name)
            print(f"✅ {description}")
            success_count += 1
        except ImportError as e:
            print(f"❌ {description}: {e}")
    
    success_rate = success_count / len(imports_to_test) * 100
    print(f"\n📊 Import başarı oranı: {success_rate:.1f}%")
    
    return success_rate >= 80

def run_quick_test():
    """Hızlı test çalıştır"""
    print("\n⚡ Hızlı test çalıştırılıyor...")
    
    try:
        # Temel sınıfları test et
        from src.core.graph_loader import GraphLoader, GraphGenerator
        from src.core.genetic_operators import OperatorFactory
        from src.utils import Timer
        
        print("✅ Temel sınıflar yüklendi")
        
        # Graf oluştur ve yükle
        test_graph = GraphGenerator.create_complete_graph(4)
        test_file = 'data/graphs/test_startup.txt'
        GraphGenerator.save_graph_to_file(test_graph, test_file)
        
        loader = GraphLoader()
        loaded_graph = loader.load_dimacs_format(test_file)
        
        print("✅ Graf yükleme/kaydetme çalışıyor")
        
        # Operatör factory test
        factory = OperatorFactory()
        selector = factory.create_selection_operator('tournament')
        crossover = factory.create_crossover_operator('uniform')
        mutator = factory.create_mutation_operator('random')
        
        print("✅ Genetik operatörler çalışıyor")
        
        # Timer test
        with Timer():
            import time
            time.sleep(0.01)
        
        print("✅ Yardımcı fonksiyonlar çalışıyor")
        
        return True
        
    except Exception as e:
        print(f"❌ Test hatası: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Ana setup fonksiyonu"""
    print("🚀 Graf Boyama GA Projesi - Otomatik Kurulum")
    print("=" * 60)
    
    # 1. Python versiyon kontrolü
    if not check_python_version():
        return False
    
    # 2. Paket yükleme
    if not install_requirements():
        print("\n⚠️ Paket yükleme başarısız, manuel yükleme gerekli!")
        return False
    
    # 3. Dizin oluşturma
    if not setup_directories():
        return False
    
    # 4. Örnek graflar
    create_sample_graphs()
    
    # 5. Import testleri
    if not test_imports():
        print("\n⚠️ Import sorunları var, lütfen kontrol edin!")
        return False
    
    # 6. Hızlı test
    if not run_quick_test():
        print("\n⚠️ Temel testlerde sorun var!")
        return False
    
    # Başarı mesajı
    print("\n" + "=" * 60)
    print("🎉 KURULUM BAŞARILI!")
    print("=" * 60)
    
    print("\n🚀 Projeyi çalıştırmak için:")
    print("   python -m src.main")
    
    print("\n🧪 Testleri çalıştırmak için:")
    print("   python -c \"from src.tests import run_quick_tests; run_quick_tests()\"")
    
    print("\n📚 Yardım için:")
    print("   README.md dosyasını okuyun")
    
    print("\n✨ Hazırsınız! İyi çalışmalar!")
    
    # Ana programı çalıştırmak isteyip istemediğini sor
    try:
        response = input("\n🤔 Ana programı şimdi çalıştırmak ister misiniz? (y/n): ").strip().lower()
        if response in ['y', 'yes', 'evet', 'e']:
            print("\n🚀 Ana program başlatılıyor...")
            from src.main import main as main_program
            main_program()
    except KeyboardInterrupt:
        print("\n👋 Görüşürüz!")
    
    return True

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n👋 Kurulum iptal edildi!")
    except Exception as e:
        print(f"\n❌ Beklenmeyen hata: {e}")
        import traceback
        traceback.print_exc()
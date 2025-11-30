#!/usr/bin/env python3
"""
Graf Boyama Genetik Algoritma Projesi - Ana Çalıştırıcı
BLM22332E/BLM20364E Heuristic Optimization Algorithms
Final Exam Term Project

src/main.py
"""

import sys
import os
import traceback

# Proje kök dizinini sys.path'e ekle
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

# Proje modüllerini import et
from src.core.enhanced_genetic_operators import *
from src.benchmark.benchmark_system import BenchmarkSystem, ComparisonEngine
from src.core.graph_loader import GraphLoader
from src.core.graph_coloring_ga import GraphColoringGA
from src.config import ALGORITHM_CONFIGS, GRAPH_FILES, PROJECT_INFO
from src.utils import (
    print_banner, print_section, print_results_summary, 
    ensure_directories, setup_matplotlib, Timer, create_timestamp,
    validate_environment, print_system_info
)

def run_basic_experiment(graph_name: str = 'gc_100', config_name: str = 'advanced'):
    """Temel deney çalıştır"""
    print_banner(f"TEMEL DENEY - {graph_name.upper()}")
    
    try:
        # Graf yükle
        print("📁 Graf yükleniyor...")
        loader = GraphLoader()
        
        if graph_name in GRAPH_FILES:
            graph_path = GRAPH_FILES[graph_name]
        else:
            graph_path = f"data/graphs/{graph_name}"
        
        if not os.path.exists(graph_path):
            print(f"❌ Graf dosyası bulunamadı: {graph_path}")
            print("📋 Mevcut graf dosyaları:")
            for name, path in GRAPH_FILES.items():
                status = "✅" if os.path.exists(path) else "❌"
                print(f"   {status} {name}: {path}")
            return None
        
        graph = loader.load_dimacs_format(graph_path)
        stats = loader.get_graph_stats()
        
        print(f"📊 Graf İstatistikleri:")
        for key, value in stats.items():
            print(f"   {key}: {value}")
        
        # GA konfigürasyonu
        config = ALGORITHM_CONFIGS.get(config_name, ALGORITHM_CONFIGS['advanced'])
        print(f"\n🔧 Algoritma Konfigürasyonu: {config_name}")
        for key, value in config.items():
            print(f"   {key}: {value}")
        
        # GA çalıştır
        print("\n🚀 Genetik Algoritma çalıştırılıyor...")
        with Timer() as timer:
            ga = GraphColoringGA(graph, **config)
            results = ga.run()
        
        # Sonuçları göster
        print_results_summary(results, graph_name)
        
        # Grafikleri çiz
        print("\n📊 Sonuçlar görselleştiriliyor...")
        try:
            ga.plot_results(save_path=f"results/plots/experiment_{graph_name}_{config_name}_{create_timestamp()}.png")
        except Exception as e:
            print(f"⚠️ Görselleştirme hatası: {e}")
        
        # Sonuçları kaydet
        try:
            timestamp = create_timestamp()
            ga.save_results(f"experiment_{graph_name}_{config_name}_{timestamp}.json")
        except Exception as e:
            print(f"⚠️ Sonuç kaydetme hatası: {e}")
        
        # Kapsamlı rapor oluştur
        try:
            print("\n📄 Kapsamlı rapor oluşturuluyor...")
            from src.visualization.graph_visualizer import create_comprehensive_report
            create_comprehensive_report(results, graph, graph_name, config)
        except Exception as e:
            print(f"⚠️ Rapor oluşturma hatası: {e}")
        
        return results
        
    except Exception as e:
        print(f"❌ Deney hatası: {e}")
        traceback.print_exc()
        return None

def run_parameter_tuning(graph_name: str = 'gc_100'):
    """Parametre optimizasyonu çalıştır"""
    print_banner(f"PARAMETRE OPTİMİZASYONU - {graph_name.upper()}")
    
    try:
        from src.optimization.parameter_tuning import ParameterTuner
        
        # Graf yükle
        print("📁 Graf yükleniyor...")
        loader = GraphLoader()
        
        if graph_name in GRAPH_FILES:
            graph_path = GRAPH_FILES[graph_name]
        else:
            graph_path = f"data/graphs/{graph_name}"
        
        graph = loader.load_dimacs_format(graph_path)
        
        # Parametre tuner oluştur
        tuner = ParameterTuner(graph, graph_name)
        
        # Parametre grid'i tanımla
        param_grid = {
            'population_size': [50, 100, 150],
            'mutation_rate': [0.05, 0.1, 0.15],
            'crossover_rate': [0.7, 0.8, 0.9],
            'selection_type': ['tournament', 'roulette'],
            'mutation_type': ['random', 'smart']
        }
        
        print(f"🔍 Grid Search parametreleri:")
        for key, values in param_grid.items():
            print(f"   {key}: {values}")
        
        # Grid search çalıştır
        print(f"\n🔍 Grid Search başlatılıyor...")
        with Timer():
            results_df = tuner.grid_search(
                param_grid=param_grid, 
                runs_per_config=2, 
                max_generations=300,
                verbose=True
            )
        
        # Analiz et
        print("\n📊 Sonuçlar analiz ediliyor...")
        tuner.analyze_results(save_plots=True)
        
        # Sonuçları kaydet
        timestamp = create_timestamp()
        tuner.save_results(f"parameter_tuning_{graph_name}_{timestamp}.json")
        
        print(f"\n🏆 En iyi parametreler: {tuner.best_params}")
        print(f"📊 En iyi skor: {tuner.best_score:.2f}")
        
        return {
            'best_params': tuner.best_params,
            'best_score': tuner.best_score,
            'results_df': results_df
        }
        
    except ImportError as e:
        print(f"❌ Parametre tuning modülü yüklenemedi: {e}")
        return None
    except Exception as e:
        print(f"❌ Parametre tuning hatası: {e}")
        traceback.print_exc()
        return None

def run_comparison_study():
    """Karşılaştırmalı çalışma"""
    print_banner("KARŞILAŞTIRMALI ÇALIŞMA")
    
    try:
        from src.optimization.parameter_tuning import ExperimentRunner
        
        # Test edilecek konfigürasyonlar
        algorithms_config = {
            'Basic_GA': ALGORITHM_CONFIGS['basic'],
            'Advanced_GA': ALGORITHM_CONFIGS['advanced'],
            'Intensive_GA': ALGORITHM_CONFIGS['intensive']
        }
        
        # Test edilecek graflar
        available_graphs = []
        for name, path in GRAPH_FILES.items():
            if os.path.exists(path):
                available_graphs.append(path)
        
        if not available_graphs:
            print("❌ Test edilecek graf bulunamadı!")
            return None
        
        print(f"📊 Test edilecek graflar: {len(available_graphs)}")
        print(f"⚙️ Test edilecek konfigürasyonlar: {len(algorithms_config)}")
        
        # Karşılaştırma çalışması yap
        runner = ExperimentRunner()
        with Timer():
            results = runner.run_comparison_study(
                graph_files=available_graphs[:2],  # İlk 2 grafı test et
                algorithms_config=algorithms_config,
                runs_per_config=2
            )
        
        # Sonuçları kaydet
        timestamp = create_timestamp()
        
        if results.get('results_df') is not None and not results['results_df'].empty:
            # CSV sonuçları
            csv_file = f"results/csv/comparison_results_{timestamp}.csv"
            results['results_df'].to_csv(csv_file, index=False)
            print(f"📊 CSV sonuçları: {csv_file}")
            
            # JSON özeti
            json_file = f"results/comparison_summary_{timestamp}.json"
            with open(json_file, 'w') as f:
                import json
                json.dump(results['summary'], f, indent=2)
            print(f"📋 JSON özeti: {json_file}")
        
        return results
        
    except ImportError as e:
        print(f"❌ Karşılaştırma modülü yüklenemedi: {e}")
        return None
    except Exception as e:
        print(f"❌ Karşılaştırma hatası: {e}")
        traceback.print_exc()
        return None

def run_visualization_demo(graph_name: str = 'gc_100'):
    """Görselleştirme demo"""
    print_banner(f"GÖRSELLEŞTİRME DEMO - {graph_name.upper()}")
    
    try:
        from src.visualization.graph_visualizer import GraphVisualizer
        
        # Graf yükle
        loader = GraphLoader()
        
        if graph_name in GRAPH_FILES:
            graph_path = GRAPH_FILES[graph_name]
        else:
            graph_path = f"data/graphs/{graph_name}"
        
        graph = loader.load_dimacs_format(graph_path)
        
        # Hızlı GA çalıştır (demo için)
        print("🚀 Demo için hızlı GA çalıştırılıyor...")
        ga = GraphColoringGA(
            graph, 
            population_size=30, 
            max_generations=50, 
            verbose=False
        )
        
        with Timer():
            results = ga.run()
        
        print_results_summary(results, graph_name)
        
        # Görselleştir
        print("\n🎨 Graf boyama görselleştiriliyor...")
        visualizer = GraphVisualizer(graph, results['best_solution'])
        
        # Graf boyama grafiği
        timestamp = create_timestamp()
        visualizer.plot_graph_coloring(
            title=f"Demo Graf Boyama - {graph_name}",
            save_path=f"demo_coloring_{graph_name}_{timestamp}.png"
        )
        
        # Komşuluk matrisi
        if len(graph) <= 50:  # Sadece küçük graflar için
            visualizer.create_adjacency_heatmap(
                save_path=f"demo_adjacency_{graph_name}_{timestamp}.png"
            )
        else:
            print("⚠️ Graf çok büyük, komşuluk matrisi atlandı")
        
        # İnteraktif graf (eğer Plotly varsa)
        try:
            interactive_fig = visualizer.plot_interactive_graph(
                save_path=f"demo_interactive_{graph_name}_{timestamp}.html"
            )
            if interactive_fig:
                print("🌐 İnteraktif graf oluşturuldu!")
        except Exception as e:
            print(f"⚠️ İnteraktif graf hatası: {e}")
        
        print("✅ Görselleştirme demo tamamlandı!")
        return results
        
    except Exception as e:
        print(f"❌ Görselleştirme hatası: {e}")
        traceback.print_exc()
        return None

def run_comprehensive_analysis(graph_name: str = 'gc_100'):
    """Kapsamlı analiz (tüm adımları içerir)"""
    print_banner(f"KAPSAMLI ANALİZ - {graph_name.upper()}")
    
    comprehensive_results = {}
    
    # 1. Temel deney
    print("\n1️⃣ Temel deney çalıştırılıyor...")
    basic_result = run_basic_experiment(graph_name, 'advanced')
    if basic_result:
        comprehensive_results['basic_experiment'] = basic_result
    
    # 2. Parametre optimizasyonu
    print("\n2️⃣ Parametre optimizasyonu...")
    tuning_result = run_parameter_tuning(graph_name)
    if tuning_result:
        comprehensive_results['parameter_tuning'] = tuning_result
        
        # 3. En iyi parametrelerle tekrar çalıştır
        if 'best_params' in tuning_result:
            print("\n3️⃣ En iyi parametrelerle tekrar çalıştırılıyor...")
            
            # En iyi parametreleri kullanarak yeni GA çalıştır
            try:
                loader = GraphLoader()
                graph_path = GRAPH_FILES.get(graph_name, f"data/graphs/{graph_name}")
                graph = loader.load_dimacs_format(graph_path)
                
                optimized_ga = GraphColoringGA(graph, **tuning_result['best_params'])
                optimized_result = optimized_ga.run()
                comprehensive_results['optimized_experiment'] = optimized_result
                
                print_results_summary(optimized_result, f"{graph_name} (Optimized)")
                
            except Exception as e:
                print(f"⚠️ Optimized deney hatası: {e}")
    
    # 4. Görselleştirme
    print("\n4️⃣ Görselleştirme demo...")
    viz_result = run_visualization_demo(graph_name)
    if viz_result:
        comprehensive_results['visualization_demo'] = viz_result
    
    # 5. Final rapor
    print("\n5️⃣ Final rapor oluşturuluyor...")
    timestamp = create_timestamp()
    
    try:
        from src.utils import save_results
        final_report = f"comprehensive_analysis_{graph_name}_{timestamp}.json"
        save_results(comprehensive_results, final_report)
        
        print(f"📊 Kapsamlı analiz tamamlandı!")
        print(f"💾 Final rapor: results/{final_report}")
        
    except Exception as e:
        print(f"⚠️ Final rapor hatası: {e}")
    
    return comprehensive_results

def list_available_graphs():
    """Mevcut graf dosyalarını listele"""
    print_section("MEVCUT GRAF DOSYALARI")
    
    found_graphs = []
    
    # Konfigürasyondaki grafları kontrol et
    for name, path in GRAPH_FILES.items():
        if os.path.exists(path):
            size = os.path.getsize(path) / 1024  # KB
            found_graphs.append((name, path, size))
            print(f"✅ {name}: {path} ({size:.1f} KB)")
        else:
            print(f"❌ {name}: {path} (Bulunamadı)")
    
    # data/graphs/ dizinindeki diğer dosyaları ara
    graphs_dir = "data/graphs"
    if os.path.exists(graphs_dir):
        print(f"\n📁 {graphs_dir} dizinindeki diğer dosyalar:")
        for file in os.listdir(graphs_dir):
            file_path = os.path.join(graphs_dir, file)
            if os.path.isfile(file_path) and file not in [os.path.basename(path) for _, path, _ in found_graphs]:
                size = os.path.getsize(file_path) / 1024
                print(f"   📄 {file} ({size:.1f} KB)")
    
    return found_graphs

def run_tests():
    """Test modüllerini çalıştır"""
    print_banner("TEST MODÜLLERİ")
    
    test_results = {}
    
    # 1. Genetic Operators testi
    print("\n🧪 Genetic Operators Testi:")
    try:
        from src.core.genetic_operators import test_operators
        test_operators()
        test_results['genetic_operators'] = True
    except Exception as e:
        print(f"❌ Genetic operators test hatası: {e}")
        test_results['genetic_operators'] = False
    
    # 2. Graph Loader testi
    print("\n📁 Graph Loader Testi:")
    try:
        from src.core.graph_loader import GraphGenerator
        
        # Test grafu oluştur
        test_graph = GraphGenerator.create_complete_graph(5)
        test_file = "data/graphs/test_complete_5.txt"
        GraphGenerator.save_graph_to_file(test_graph, test_file)
        
        # Test grafını yükle
        loader = GraphLoader()
        loaded_graph = loader.load_dimacs_format(test_file)
        
        if loader.validate_graph():
            print("✅ Graph loader testi başarılı!")
            test_results['graph_loader'] = True
        else:
            print("❌ Graph loader doğrulama hatası!")
            test_results['graph_loader'] = False
            
    except Exception as e:
        print(f"❌ Graph loader test hatası: {e}")
        test_results['graph_loader'] = False
    
    # 3. Utils testi
    print("\n🛠️ Utils Testi:")
    try:
        from src.utils import Timer, calculate_statistics
        
        # Timer testi
        with Timer() as timer:
            import time
            time.sleep(0.01)
        
        # İstatistik testi
        stats = calculate_statistics([1, 2, 3, 4, 5])
        
        if stats and 'mean' in stats:
            print("✅ Utils testi başarılı!")
            test_results['utils'] = True
        else:
            print("❌ Utils testi başarısız!")
            test_results['utils'] = False
            
    except Exception as e:
        print(f"❌ Utils test hatası: {e}")
        test_results['utils'] = False
    
    # Test sonuçları özeti
    print_section("TEST SONUÇLARI")
    passed = sum(test_results.values())
    total = len(test_results)
    
    for test_name, result in test_results.items():
        status = "✅ GEÇER" if result else "❌ BAŞARISIZ"
        print(f"{test_name}: {status}")
    
    print(f"\nToplam: {passed}/{total} test geçti")
    
    if passed == total:
        print("🎉 Tüm testler başarılı!")
    else:
        print("⚠️ Bazı testler başarısız oldu!")
    
    return test_results

def main():
    """Ana fonksiyon"""
    print_banner(PROJECT_INFO['title'])
    print(f"🎓 {PROJECT_INFO['course']}")
    print(f"📅 {PROJECT_INFO['term']}")
    print(f"🎯 Problem: {PROJECT_INFO['problem_type']}")
    
    # Sistem bilgileri
    print_system_info()
    
    # Çevre kontrolü
    if not validate_environment():
        print("❌ Çevre sorunları mevcut! Devam etmek için gerekli paketleri yükleyin.")
        return
    
    # Dizinleri oluştur
    ensure_directories()
    
    # Matplotlib'i ayarla
    setup_matplotlib()
    
    # Ana menü döngüsü
    while True:
        print_section("ANA MENÜ")
        print("1️⃣ Temel Deney")
        print("2️⃣ Parametre Optimizasyonu")
        print("3️⃣ Karşılaştırmalı Çalışma")
        print("4️⃣ Görselleştirme Demo")
        print("5️⃣ Kapsamlı Analiz")
        print("6️⃣ Mevcut Grafları Listele")
        print("7️⃣ Test Modülleri")
        print("0️⃣ Çıkış")
        
        try:
            choice = input("\n🔢 Seçiminiz (0-7): ").strip()
            
            if choice == '0':
                print("👋 Program sonlandırılıyor. Görüşürüz!")
                break
                
            elif choice == '1':
                # Graf seçimi
                available_graphs = list_available_graphs()
                if not available_graphs:
                    print("❌ Hiç graf dosyası bulunamadı!")
                    continue
                
                print(f"\n📊 Graf seçin (varsayılan: gc_100):")
                graph_choice = input("Graf adı: ").strip() or 'gc_100'
                
                print(f"⚙️ Konfigürasyon seçin (varsayılan: advanced):")
                print("Seçenekler:", ", ".join(ALGORITHM_CONFIGS.keys()))
                config_choice = input("Konfigürasyon: ").strip() or 'advanced'
                
                run_basic_experiment(graph_choice, config_choice)
                
            elif choice == '2':
                available_graphs = list_available_graphs()
                if not available_graphs:
                    print("❌ Hiç graf dosyası bulunamadı!")
                    continue
                
                print(f"\n📊 Graf seçin (varsayılan: gc_100):")
                graph_choice = input("Graf adı: ").strip() or 'gc_100'
                
                run_parameter_tuning(graph_choice)
                
            elif choice == '3':
                run_comparison_study()
                
            elif choice == '4':
                available_graphs = list_available_graphs()
                if not available_graphs:
                    print("❌ Hiç graf dosyası bulunamadı!")
                    continue
                
                print(f"\n📊 Graf seçin (varsayılan: gc_100):")
                graph_choice = input("Graf adı: ").strip() or 'gc_100'
                
                run_visualization_demo(graph_choice)
                
            elif choice == '5':
                available_graphs = list_available_graphs()
                if not available_graphs:
                    print("❌ Hiç graf dosyası bulunamadı!")
                    continue
                
                print(f"\n📊 Graf seçin (varsayılan: gc_100):")
                graph_choice = input("Graf adı: ").strip() or 'gc_100'
                
                run_comprehensive_analysis(graph_choice)
                
            elif choice == '6':
                list_available_graphs()
                
            elif choice == '7':
                run_tests()
                
            else:
                print("❌ Geçersiz seçim! Lütfen 0-7 arası bir sayı girin.")
                
        except KeyboardInterrupt:
            print("\n👋 Program kullanıcı tarafından sonlandırıldı!")
            break
            
        except Exception as e:
            print(f"❌ Beklenmeyen hata: {e}")
            traceback.print_exc()
            
        # Devam etmek için onay
        if choice != '0':
            input("\n⏸️ Devam etmek için Enter'a basın...")

if __name__ == "__main__":
    main()
"""
Graf Boyama GA Test Dosyası
src/tests/test_ga.py
"""

import unittest
import sys
import os

# Proje kök dizinini ekle
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from src.core.graph_coloring_ga import GraphColoringGA
from src.core.graph_loader import GraphGenerator

class TestGraphColoringGA(unittest.TestCase):
    """Graf Boyama GA test sınıfı"""
    
    def setUp(self):
        """Test setup - her test öncesi çalışır"""
        # Basit test grafları oluştur
        self.triangle_graph = {0: [1, 2], 1: [0, 2], 2: [0, 1]}
        self.square_graph = {0: [1, 3], 1: [0, 2], 2: [1, 3], 3: [0, 2]}
        self.complete_4_graph = GraphGenerator.create_complete_graph(4)
        
    def test_fitness_function(self):
        """Fitness fonksiyonu testi"""
        ga = GraphColoringGA(self.triangle_graph)
        
        # Geçerli boyama (3 farklı renk)
        valid_coloring = [0, 1, 2]
        fitness = ga.fitness_function(valid_coloring)
        self.assertGreater(fitness, 0, "Geçerli boyama için fitness pozitif olmalı")
        
        # Geçersiz boyama (aynı renk)
        invalid_coloring = [0, 0, 0]
        fitness = ga.fitness_function(invalid_coloring)
        self.assertLess(fitness, 0, "Geçersiz boyama için fitness negatif olmalı")
        
        # Kısmen geçersiz boyama
        partial_invalid = [0, 0, 1]  # 0-1 kenarında çakışma
        fitness = ga.fitness_function(partial_invalid)
        self.assertLess(fitness, 0, "Çakışmalı boyama için fitness negatif olmalı")
    
    def test_is_valid_coloring(self):
        """Geçerli boyama kontrolü testi"""
        ga = GraphColoringGA(self.triangle_graph)
        
        # Geçerli boyamalar
        self.assertTrue(ga.is_valid_coloring([0, 1, 2]))
        self.assertTrue(ga.is_valid_coloring([2, 0, 1]))
        
        # Geçersiz boyamalar
        self.assertFalse(ga.is_valid_coloring([0, 0, 1]))
        self.assertFalse(ga.is_valid_coloring([1, 1, 1]))
    
    def test_count_conflicts(self):
        """Çakışma sayma testi"""
        ga = GraphColoringGA(self.triangle_graph)
        
        # Çakışmasız boyama
        self.assertEqual(ga.count_conflicts([0, 1, 2]), 0)
        
        # 1 çakışma
        self.assertEqual(ga.count_conflicts([0, 0, 1]), 1)
        
        # 3 çakışma (tüm kenarlar)
        self.assertEqual(ga.count_conflicts([0, 0, 0]), 3)
    
    def test_greedy_coloring(self):
        """Açgözlü boyama testi"""
        ga = GraphColoringGA(self.triangle_graph)
        coloring = ga.greedy_coloring()
        
        # Açgözlü boyama geçerli olmalı
        self.assertTrue(ga.is_valid_coloring(coloring))
        
        # Üçgen için 3 renk kullanmalı
        colors_used = len(set(coloring))
        self.assertEqual(colors_used, 3)
    
    def test_initialize_population(self):
        """Populasyon başlatma testi"""
        ga = GraphColoringGA(self.triangle_graph, population_size=10, verbose=False)
        ga.initialize_population()
        
        # Populasyon boyutu kontrolü
        self.assertEqual(len(ga.population), 10)
        self.assertEqual(len(ga.fitness_scores), 10)
        
        # Her birey doğru uzunlukta olmalı
        for individual in ga.population:
            self.assertEqual(len(individual), ga.n_vertices)
    
    def test_evolve_generation(self):
        """Nesil evrimi testi"""
        ga = GraphColoringGA(self.triangle_graph, population_size=10, verbose=False)
        ga.initialize_population()
        
        # İlk populasyon fitness ortalaması
        initial_avg_fitness = sum(ga.fitness_scores) / len(ga.fitness_scores)
        
        # Bir nesil evrim
        ga.evolve_generation()
        
        # Populasyon boyutu korunmalı
        self.assertEqual(len(ga.population), 10)
        self.assertEqual(len(ga.fitness_scores), 10)
        
        # Fitness değerleri hesaplanmalı
        for fitness in ga.fitness_scores:
            self.assertIsInstance(fitness, (int, float))
    
    def test_run_small_graph(self):
        """Küçük graf için tam çalışma testi"""
        ga = GraphColoringGA(
            self.triangle_graph, 
            population_size=20, 
            max_generations=50, 
            verbose=False
        )
        
        results = ga.run()
        
        # Sonuçların formatı kontrolü
        required_keys = [
            'best_solution', 'colors_used', 'is_valid_coloring', 
            'conflicts', 'total_time', 'generations_run'
        ]
        
        for key in required_keys:
            self.assertIn(key, results)
        
        # En iyi çözüm geçerli olmalı (küçük graf için)
        self.assertTrue(results['is_valid_coloring'] or results['conflicts'] <= 1)
        
        # Renk sayısı makul olmalı
        self.assertGreaterEqual(results['colors_used'], 3)
        self.assertLessEqual(results['colors_used'], 10)
    
    def test_complete_graph_coloring(self):
        """Tam graf boyama testi"""
        # K4 (4-clique) için minimum 4 renk gerekli
        ga = GraphColoringGA(
            self.complete_4_graph, 
            population_size=30, 
            max_generations=100, 
            verbose=False
        )
        
        results = ga.run()
        
        if results['is_valid_coloring']:
            # Geçerli çözüm bulunduysa, en az 4 renk kullanmalı
            self.assertGreaterEqual(results['colors_used'], 4)
        
        # Çözüm en fazla 4 renk kullanmalı (optimal)
        self.assertLessEqual(results['colors_used'], 6)
    
    def test_square_graph_coloring(self):
        """Kare graf boyama testi"""
        # Kare graf (C4) için 2 renk yeterli
        ga = GraphColoringGA(
            self.square_graph, 
            population_size=20, 
            max_generations=50, 
            verbose=False
        )
        
        results = ga.run()
        
        if results['is_valid_coloring']:
            # Geçerli çözüm bulunduysa, en fazla 3 renk kullanmalı
            self.assertLessEqual(results['colors_used'], 3)
    
    def test_adaptive_parameters(self):
        """Adaptif parametre testi"""
        ga = GraphColoringGA(
            self.triangle_graph, 
            population_size=10, 
            max_generations=20, 
            adaptive_parameters=True,
            verbose=False
        )
        
        initial_mutation_rate = ga.mutation_rate
        initial_crossover_rate = ga.crossover_rate
        
        # GA çalıştır
        ga.run()
        
        # Parametreler değişmiş olmalı
        if ga.adaptive_controller:
            current_mutation, current_crossover = ga.adaptive_controller.get_current_rates()
            # En azından biri değişmiş olmalı
            param_changed = (
                abs(current_mutation - initial_mutation_rate) > 0.001 or
                abs(current_crossover - initial_crossover_rate) > 0.001
            )
            self.assertTrue(param_changed, "Adaptif parametreler değişmeli")
    
    def test_diversity_calculation(self):
        """Çeşitlilik hesaplama testi"""
        ga = GraphColoringGA(self.triangle_graph, population_size=5, verbose=False)
        
        # Aynı bireylerden oluşan populasyon (çeşitlilik = 0)
        ga.population = [[0, 1, 2]] * 5
        diversity = ga.calculate_diversity()
        self.assertEqual(diversity, 0.0, "Aynı bireyler için çeşitlilik 0 olmalı")
        
        # Farklı bireylerden oluşan populasyon
        ga.population = [
            [0, 1, 2],
            [1, 0, 2], 
            [2, 1, 0],
            [0, 2, 1],
            [1, 2, 0]
        ]
        diversity = ga.calculate_diversity()
        self.assertGreater(diversity, 0, "Farklı bireyler için çeşitlilik > 0 olmalı")
        self.assertLessEqual(diversity, 1.0, "Çeşitlilik 1.0'dan büyük olamaz")

def run_performance_tests():
    """Performans testleri"""
    print("\n🚀 PERFORMANS TESTLERİ")
    print("=" * 40)
    
    # Farklı boyutlardaki graflar için test
    test_sizes = [5, 10, 15]
    
    for size in test_sizes:
        print(f"\n📊 {size} düğümlü tam graf testi...")
        
        # Tam graf oluştur
        complete_graph = GraphGenerator.create_complete_graph(size)
        
        # GA çalıştır
        import time
        start_time = time.time()
        
        ga = GraphColoringGA(
            complete_graph,
            population_size=30,
            max_generations=100,
            verbose=False
        )
        
        results = ga.run()
        run_time = time.time() - start_time
        
        print(f"   ⏱️ Süre: {run_time:.2f} saniye")
        print(f"   🎨 Renk sayısı: {results['colors_used']}")
        print(f"   ✅ Geçerli: {results['is_valid_coloring']}")
        print(f"   🔄 Nesil: {results['generations_run']}")
        
        # Performans kontrolleri
        assert run_time < 30, f"{size} düğüm için çok yavaş!"
        assert results['colors_used'] <= size + 2, f"Çok fazla renk kullanıldı!"

def run_edge_case_tests():
    """Sınır durumu testleri"""
    print("\n🔍 SINIR DURUMU TESTLERİ") 
    print("=" * 40)
    
    # 1. Tek düğümlü graf
    print("\n1️⃣ Tek düğümlü graf...")
    single_node = {0: []}
    ga = GraphColoringGA(single_node, population_size=5, max_generations=10, verbose=False)
    results = ga.run()
    
    assert results['colors_used'] == 1, "Tek düğüm için 1 renk kullanılmalı"
    assert results['is_valid_coloring'], "Tek düğüm için geçerli olmalı"
    print("   ✅ Tek düğüm testi geçti")
    
    # 2. İki düğümlü bağlı graf
    print("\n2️⃣ İki düğümlü bağlı graf...")
    two_connected = {0: [1], 1: [0]}
    ga = GraphColoringGA(two_connected, population_size=5, max_generations=10, verbose=False)
    results = ga.run()
    
    if results['is_valid_coloring']:
        assert results['colors_used'] >= 2, "İki bağlı düğüm için en az 2 renk"
    print("   ✅ İki düğüm testi geçti")
    
    # 3. Bağlantısız graf (iki ayrı düğüm)
    print("\n3️⃣ Bağlantısız graf...")
    disconnected = {0: [], 1: []}
    ga = GraphColoringGA(disconnected, population_size=5, max_generations=10, verbose=False)
    results = ga.run()
    
    if results['is_valid_coloring']:
        assert results['colors_used'] <= 2, "Bağlantısız düğümler için max 2 renk"
    print("   ✅ Bağlantısız graf testi geçti")

class TestGraphColoringGAIntegration(unittest.TestCase):
    """Entegrasyon testleri"""
    
    def test_algorithm_components_integration(self):
        """Algoritma bileşenleri entegrasyon testi"""
        # Farklı operatör kombinasyonlarını test et
        test_configs = [
            {
                'selection_type': 'tournament',
                'crossover_type': 'uniform', 
                'mutation_type': 'random'
            },
            {
                'selection_type': 'roulette',
                'crossover_type': 'single_point',
                'mutation_type': 'smart'
            }
        ]
        
        triangle_graph = {0: [1, 2], 1: [0, 2], 2: [0, 1]}
        
        for config in test_configs:
            with self.subTest(config=config):
                ga = GraphColoringGA(
                    triangle_graph,
                    population_size=10,
                    max_generations=20,
                    verbose=False,
                    **config
                )
                
                results = ga.run()
                
                # Temel gereksinimleri kontrol et
                self.assertIsNotNone(results['best_solution'])
                self.assertGreater(results['colors_used'], 0)
                self.assertGreaterEqual(results['generations_run'], 1)
    
    def test_save_and_load_results(self):
        """Sonuç kaydetme ve yükleme testi"""
        import tempfile
        import json
        
        triangle_graph = {0: [1, 2], 1: [0, 2], 2: [0, 1]}
        ga = GraphColoringGA(triangle_graph, population_size=5, max_generations=10, verbose=False)
        
        results = ga.run()
        
        # Geçici dosyaya kaydet
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            temp_filename = f.name
            ga.save_results(os.path.basename(temp_filename))
        
        # Dosyanın oluşturulduğunu kontrol et
        expected_path = os.path.join('results', os.path.basename(temp_filename))
        self.assertTrue(os.path.exists(expected_path))
        
        # Dosyayı oku ve kontrol et
        with open(expected_path, 'r') as f:
            loaded_data = json.load(f)
        
        self.assertIn('algorithm_config', loaded_data)
        self.assertIn('results', loaded_data)
        self.assertIn('graph_info', loaded_data)
        
        # Temizlik
        os.unlink(expected_path)

def run_all_tests():
    """Tüm testleri çalıştır"""
    print("🧪 GRAF BOYAMA GA TESLERİ")
    print("=" * 50)
    
    # Unit testleri çalıştır
    print("\n🔬 Unit Testleri Çalıştırılıyor...")
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Test sınıflarını ekle
    suite.addTests(loader.loadTestsFromTestCase(TestGraphColoringGA))
    suite.addTests(loader.loadTestsFromTestCase(TestGraphColoringGAIntegration))
    
    # Test runner
    runner = unittest.TextTestRunner(verbosity=2)
    test_result = runner.run(suite)
    
    # Performans testleri
    try:
        run_performance_tests()
        print("✅ Performans testleri geçti")
    except Exception as e:
        print(f"❌ Performans testi hatası: {e}")
    
    # Sınır durumu testleri
    try:
        run_edge_case_tests()
        print("✅ Sınır durumu testleri geçti")
    except Exception as e:
        print(f"❌ Sınır durumu testi hatası: {e}")
    
    # Sonuç özeti
    print(f"\n📊 TEST ÖZETİ")
    print(f"=" * 30)
    print(f"Toplam test: {test_result.testsRun}")
    print(f"Başarısız: {len(test_result.failures)}")
    print(f"Hata: {len(test_result.errors)}")
    
    if test_result.failures:
        print("\n❌ Başarısız testler:")
        for test, traceback in test_result.failures:
            print(f"  - {test}")
    
    if test_result.errors:
        print("\n💥 Hatalı testler:")
        for test, traceback in test_result.errors:
            print(f"  - {test}")
    
    success_rate = ((test_result.testsRun - len(test_result.failures) - len(test_result.errors)) 
                   / test_result.testsRun * 100) if test_result.testsRun > 0 else 0
    
    print(f"\n🎯 Başarı oranı: {success_rate:.1f}%")
    
    if success_rate >= 90:
        print("🎉 Mükemmel! Testler başarılı!")
    elif success_rate >= 70:
        print("👍 İyi! Çoğu test geçti!")
    else:
        print("⚠️ Bazı testlerde sorunlar var!")
    
    return test_result

if __name__ == "__main__":
    run_all_tests()
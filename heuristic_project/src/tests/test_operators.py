"""
Genetik Operatörler Test Dosyası
src/tests/test_operators.py
"""

import unittest
import sys
import os
import random

# Proje kök dizinini ekle
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from src.core.genetic_operators import (
    TournamentSelection, RouletteWheelSelection,
    UniformCrossover, SinglePointCrossover, OrderCrossover,
    RandomMutation, SmartMutation, GuidedMutation,
    OperatorFactory, AdaptiveParameterController
)

class TestSelectionOperators(unittest.TestCase):
    """Seçim operatörleri test sınıfı"""
    
    def setUp(self):
        """Test setup"""
        self.population = [
            [0, 1, 2, 0, 1],
            [1, 0, 1, 2, 0],
            [2, 2, 0, 1, 1],
            [0, 2, 1, 0, 2],
            [1, 1, 0, 2, 2]
        ]
        self.fitness_scores = [10, 15, 8, 12, 5]  # İkinci birey en iyi
    
    def test_tournament_selection(self):
        """Tournament selection testi"""
        selector = TournamentSelection(tournament_size=3)
        
        # Birden fazla seçim yap
        selections = []
        for _ in range(100):
            selected = selector.select(self.population, self.fitness_scores)
            selections.append(tuple(selected))  # Karşılaştırma için tuple'a çevir
        
        # En iyi birey (index 1) daha sık seçilmeli
        best_individual = tuple(self.population[1])
        selection_count = selections.count(best_individual)
        
        # En az %20 oranında seçilmeli (stokastik olduğu için kesin değil)
        self.assertGreater(selection_count, 15, "En iyi birey yeterince seçilmedi")
        
        # Seçilen birey populasyonda olmalı
        for selected in selections[:5]:  # İlk 5'ini kontrol et
            self.assertIn(list(selected), self.population)
    
    def test_tournament_size_edge_cases(self):
        """Tournament size sınır durumları"""
        # Tournament size = 1 (rastgele seçim)
        selector = TournamentSelection(tournament_size=1)
        selected = selector.select(self.population, self.fitness_scores)
        self.assertIn(selected, self.population)
        
        # Tournament size > population size
        selector = TournamentSelection(tournament_size=10)
        selected = selector.select(self.population, self.fitness_scores)
        self.assertIn(selected, self.population)
    
    def test_roulette_wheel_selection(self):
        """Roulette wheel selection testi"""
        selector = RouletteWheelSelection()
        
        # Birden fazla seçim yap
        selections = []
        for _ in range(100):
            selected = selector.select(self.population, self.fitness_scores)
            selections.append(tuple(selected))
        
        # En iyi birey daha sık seçilmeli
        best_individual = tuple(self.population[1])
        worst_individual = tuple(self.population[4])
        
        best_count = selections.count(best_individual)
        worst_count = selections.count(worst_individual)
        
        # En iyi birey en kötüden daha sık seçilmeli
        self.assertGreater(best_count, worst_count, "En iyi birey en kötüden daha sık seçilmeli")
    
    def test_roulette_wheel_negative_fitness(self):
        """Negatif fitness değerleri ile roulette wheel"""
        negative_fitness = [-10, -5, -15, -8, -20]
        selector = RouletteWheelSelection()
        
        # Hata vermemeli
        selected = selector.select(self.population, negative_fitness)
        self.assertIn(selected, self.population)

class TestCrossoverOperators(unittest.TestCase):
    """Çaprazlama operatörleri test sınıfı"""
    
    def setUp(self):
        """Test setup"""
        self.parent1 = [0, 1, 2, 0, 1, 2]
        self.parent2 = [2, 0, 1, 2, 0, 1]
    
    def test_uniform_crossover(self):
        """Uniform crossover testi"""
        crossover = UniformCrossover(exchange_probability=0.5)
        child1, child2 = crossover.crossover(self.parent1, self.parent2)
        
        # Çocuklar doğru uzunlukta olmalı
        self.assertEqual(len(child1), len(self.parent1))
        self.assertEqual(len(child2), len(self.parent2))
        
        # Çocuklar ebeveynlerden farklı olmalı (yüksek ihtimalle)
        self.assertTrue(child1 != self.parent1 or child2 != self.parent2)
        
        # Her pozisyonda çocuklar ebeveynlerden gelen değerlere sahip olmalı
        for i in range(len(child1)):
            self.assertIn(child1[i], [self.parent1[i], self.parent2[i]])
            self.assertIn(child2[i], [self.parent1[i], self.parent2[i]])
    
    def test_uniform_crossover_extreme_probabilities(self):
        """Extreme olasılıklar ile uniform crossover"""
        # %0 değiş tokuş
        crossover = UniformCrossover(exchange_probability=0.0)
        child1, child2 = crossover.crossover(self.parent1, self.parent2)
        self.assertEqual(child1, self.parent2)
        self.assertEqual(child2, self.parent1)
        
        # %100 değiş tokuş
        crossover = UniformCrossover(exchange_probability=1.0)
        child1, child2 = crossover.crossover(self.parent1, self.parent2)
        self.assertEqual(child1, self.parent1)
        self.assertEqual(child2, self.parent2)
    
    def test_single_point_crossover(self):
        """Single point crossover testi"""
        crossover = SinglePointCrossover()
        child1, child2 = crossover.crossover(self.parent1, self.parent2)
        
        # Çocuklar doğru uzunlukta olmalı
        self.assertEqual(len(child1), len(self.parent1))
        self.assertEqual(len(child2), len(self.parent2))
        
        # Çocuklar ebeveynlerden farklı olmalı (uzunluk > 1 ise)
        if len(self.parent1) > 1:
            self.assertTrue(child1 != self.parent1 or child2 != self.parent2)
    
    def test_order_crossover(self):
        """Order crossover testi"""
        crossover = OrderCrossover()
        child1, child2 = crossover.crossover(self.parent1, self.parent2)
        
        # Çocuklar doğru uzunlukta olmalı
        self.assertEqual(len(child1), len(self.parent1))
        self.assertEqual(len(child2), len(self.parent2))
    
    def test_crossover_edge_cases(self):
        """Crossover sınır durumları"""
        # Tek elemanlı ebeveynler
        single_parent1 = [5]
        single_parent2 = [7]
        
        crossover = UniformCrossover()
        child1, child2 = crossover.crossover(single_parent1, single_parent2)
        
        self.assertEqual(len(child1), 1)
        self.assertEqual(len(child2), 1)
        
        # Boş ebeveynler
        empty_parent1 = []
        empty_parent2 = []
        
        child1, child2 = crossover.crossover(empty_parent1, empty_parent2)
        self.assertEqual(child1, [])
        self.assertEqual(child2, [])

class TestMutationOperators(unittest.TestCase):
    """Mutasyon operatörleri test sınıfı"""
    
    def setUp(self):
        """Test setup"""
        self.individual = [0, 1, 2, 0, 1]
        self.graph = {0: [1, 2], 1: [0, 2], 2: [0, 1], 3: [4], 4: [3]}
    
    def test_random_mutation(self):
        """Random mutation testi"""
        mutator = RandomMutation(mutation_rate=1.0)  # %100 mutasyon
        mutated = mutator.mutate(self.individual)
        
        # Uzunluk korunmalı
        self.assertEqual(len(mutated), len(self.individual))
        
        # En az bir gen değişmeli (%100 mutasyon ile)
        self.assertNotEqual(mutated, self.individual)
        
        # Mutasyon rate = 0 testi
        mutator_zero = RandomMutation(mutation_rate=0.0)
        unmutated = mutator_zero.mutate(self.individual)
        self.assertEqual(unmutated, self.individual)
    
    def test_smart_mutation(self):
        """Smart mutation testi"""
        # Çakışmalı birey oluştur
        conflicted_individual = [0, 0, 1, 2, 2]  # 0-1 ve 3-4 kenarlarında çakışma
        
        mutator = SmartMutation(mutation_rate=0.1, conflict_probability=1.0)
        mutated = mutator.mutate(conflicted_individual, graph=self.graph)
        
        # Uzunluk korunmalı
        self.assertEqual(len(mutated), len(conflicted_individual))
        
        # Smart mutation graf olmadan çalışmalı (fallback)
        mutated_no_graph = mutator.mutate(self.individual)
        self.assertEqual(len(mutated_no_graph), len(self.individual))
    
    def test_guided_mutation(self):
        """Guided mutation testi"""
        def dummy_fitness(individual):
            """Basit fitness fonksiyonu - çeşitliliği ödüllendir"""
            return len(set(individual))
        
        mutator = GuidedMutation(mutation_rate=1.0)
        mutated = mutator.mutate(self.individual, fitness_function=dummy_fitness)
        
        # Uzunluk korunmalı
        self.assertEqual(len(mutated), len(self.individual))
        
        # Fitness fonksiyonu olmadan çalışmalı (fallback)
        mutated_no_fitness = mutator.mutate(self.individual)
        self.assertEqual(len(mutated_no_fitness), len(self.individual))
    
    def test_mutation_preserves_structure(self):
        """Mutasyon yapı koruma testi"""
        mutators = [
            RandomMutation(mutation_rate=0.5),
            SmartMutation(mutation_rate=0.5),
            GuidedMutation(mutation_rate=0.5)
        ]
        
        for mutator in mutators:
            with self.subTest(mutator=type(mutator).__name__):
                mutated = mutator.mutate(self.individual, graph=self.graph)
                
                # Uzunluk korunmalı
                self.assertEqual(len(mutated), len(self.individual))
                
                # Tüm değerler geçerli renk indeksleri olmalı
                for color in mutated:
                    self.assertIsInstance(color, int)
                    self.assertGreaterEqual(color, 0)

class TestOperatorFactory(unittest.TestCase):
    """Operator Factory test sınıfı"""
    
    def test_create_selection_operators(self):
        """Selection operator factory testi"""
        # Tournament selection
        tournament = OperatorFactory.create_selection_operator('tournament', tournament_size=3)
        self.assertIsInstance(tournament, TournamentSelection)
        
        # Roulette wheel selection
        roulette = OperatorFactory.create_selection_operator('roulette')
        self.assertIsInstance(roulette, RouletteWheelSelection)
        
        # Bilinmeyen operatör
        with self.assertRaises(ValueError):
            OperatorFactory.create_selection_operator('unknown')
    
    def test_create_crossover_operators(self):
        """Crossover operator factory testi"""
        # Uniform crossover
        uniform = OperatorFactory.create_crossover_operator('uniform')
        self.assertIsInstance(uniform, UniformCrossover)
        
        # Single point crossover
        single_point = OperatorFactory.create_crossover_operator('single_point')
        self.assertIsInstance(single_point, SinglePointCrossover)
        
        # Order crossover
        order = OperatorFactory.create_crossover_operator('order')
        self.assertIsInstance(order, OrderCrossover)
        
        # Bilinmeyen operatör
        with self.assertRaises(ValueError):
            OperatorFactory.create_crossover_operator('unknown')
    
    def test_create_mutation_operators(self):
        """Mutation operator factory testi"""
        # Random mutation
        random_mut = OperatorFactory.create_mutation_operator('random')
        self.assertIsInstance(random_mut, RandomMutation)
        
        # Smart mutation
        smart_mut = OperatorFactory.create_mutation_operator('smart')
        self.assertIsInstance(smart_mut, SmartMutation)
        
        # Guided mutation
        guided_mut = OperatorFactory.create_mutation_operator('guided')
        self.assertIsInstance(guided_mut, GuidedMutation)
        
        # Bilinmeyen operatör
        with self.assertRaises(ValueError):
            OperatorFactory.create_mutation_operator('unknown')

class TestAdaptiveParameterController(unittest.TestCase):
    """Adaptive Parameter Controller test sınıfı"""
    
    def test_parameter_initialization(self):
        """Parametre başlatma testi"""
        controller = AdaptiveParameterController(
            initial_mutation_rate=0.1,
            initial_crossover_rate=0.8
        )
        
        self.assertEqual(controller.initial_mutation_rate, 0.1)
        self.assertEqual(controller.initial_crossover_rate, 0.8)
        self.assertEqual(controller.current_mutation_rate, 0.1)
        self.assertEqual(controller.current_crossover_rate, 0.8)
    
    def test_parameter_updates(self):
        """Parametre güncelleme testi"""
        controller = AdaptiveParameterController(
            initial_mutation_rate=0.1,
            initial_crossover_rate=0.8
        )
        
        # İlerleme yok (generation = 0)
        controller.update_parameters(0, 100)
        mutation_rate, crossover_rate = controller.get_current_rates()
        self.assertEqual(mutation_rate, 0.1)
        self.assertEqual(crossover_rate, 0.8)
        
        # Yarıya geldi (generation = 50)
        controller.update_parameters(50, 100)
        mutation_rate, crossover_rate = controller.get_current_rates()
        
        # Mutasyon azalmalı, crossover artmalı
        self.assertLess(mutation_rate, 0.1)
        self.assertGreater(crossover_rate, 0.8)
        
        # Son nesil (generation = 100)
        controller.update_parameters(100, 100)
        mutation_rate, crossover_rate = controller.get_current_rates()
        
        # Daha da değişmeli
        self.assertLess(mutation_rate, 0.05)
        self.assertGreater(crossover_rate, 0.85)
    
    def test_diversity_based_adaptation(self):
        """Çeşitlilik tabanlı adaptasyon testi"""
        controller = AdaptiveParameterController(
            initial_mutation_rate=0.1,
            initial_crossover_rate=0.8
        )
        
        # Düşük çeşitlilik - mutasyon artmalı
        controller.update_parameters(50, 100, population_diversity=0.1)
        mutation_rate, _ = controller.get_current_rates()
        
        # Yeni controller ile karşılaştır
        controller2 = AdaptiveParameterController(0.1, 0.8)
        controller2.update_parameters(50, 100, population_diversity=0.8)
        mutation_rate2, _ = controller2.get_current_rates()
        
        # Düşük çeşitlilik durumunda mutasyon daha yüksek olmalı
        self.assertGreater(mutation_rate, mutation_rate2)

def run_operator_benchmarks():
    """Operatör performans testleri"""
    print("\n🚀 OPERATÖR PERFORMANS TESTLERİ")
    print("=" * 40)
    
    # Test verisi
    large_population = [[random.randint(0, 10) for _ in range(50)] for _ in range(100)]
    fitness_scores = [random.random() * 100 for _ in range(100)]
    
    import time
    
    # Selection operatörleri
    selectors = [
        ('Tournament', TournamentSelection(5)),
        ('Roulette', RouletteWheelSelection())
    ]
    
    for name, selector in selectors:
        start_time = time.time()
        for _ in range(1000):
            selector.select(large_population, fitness_scores)
        elapsed = time.time() - start_time
        print(f"   {name} Selection: {elapsed:.3f}s (1000 seçim)")
    
    # Crossover operatörleri
    crossovers = [
        ('Uniform', UniformCrossover()),
        ('Single Point', SinglePointCrossover()),
        ('Order', OrderCrossover())
    ]
    
    parent1 = [random.randint(0, 10) for _ in range(50)]
    parent2 = [random.randint(0, 10) for _ in range(50)]
    
    for name, crossover in crossovers:
        start_time = time.time()
        for _ in range(1000):
            crossover.crossover(parent1, parent2)
        elapsed = time.time() - start_time
        print(f"   {name} Crossover: {elapsed:.3f}s (1000 çaprazlama)")
    
    # Mutation operatörleri
    mutations = [
        ('Random', RandomMutation(0.1)),
        ('Smart', SmartMutation(0.1)),
    ]
    
    individual = [random.randint(0, 10) for _ in range(50)]
    test_graph = {i: [j for j in range(50) if j != i and random.random() < 0.1] for i in range(50)}
    
    for name, mutator in mutations:
        start_time = time.time()
        for _ in range(1000):
            mutator.mutate(individual, graph=test_graph)
        elapsed = time.time() - start_time
        print(f"   {name} Mutation: {elapsed:.3f}s (1000 mutasyon)")

def run_operator_stress_tests():
    """Operatör stres testleri"""
    print("\n💪 OPERATÖR STRES TESTLERİ")
    print("=" * 40)
    
    # Çok büyük populasyon
    huge_population = [[random.randint(0, 20) for _ in range(100)] for _ in range(500)]
    huge_fitness = [random.random() * 1000 for _ in range(500)]
    
    print("\n📊 Büyük populasyon testi (500 birey, 100 gen)...")
    
    try:
        # Tournament selection stres testi
        selector = TournamentSelection(20)
        for _ in range(100):
            selector.select(huge_population, huge_fitness)
        print("   ✅ Tournament selection: OK")
        
        # Roulette wheel stres testi
        roulette = RouletteWheelSelection()
        for _ in range(100):
            roulette.select(huge_population, huge_fitness)
        print("   ✅ Roulette wheel: OK")
        
        # Crossover stres testi
        crossover = UniformCrossover()
        parent1 = huge_population[0]
        parent2 = huge_population[1]
        
        for _ in range(100):
            crossover.crossover(parent1, parent2)
        print("   ✅ Crossover operations: OK")
        
        # Mutation stres testi
        mutator = RandomMutation(0.05)
        for _ in range(100):
            mutator.mutate(parent1)
        print("   ✅ Mutation operations: OK")
        
    except Exception as e:
        print(f"   ❌ Stres testi hatası: {e}")

def run_all_operator_tests():
    """Tüm operatör testlerini çalıştır"""
    print("🧪 GENETİK OPERATÖR TESTLERİ")
    print("=" * 50)
    
    # Unit testleri çalıştır
    print("\n🔬 Unit Testleri...")
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Test sınıflarını ekle
    test_classes = [
        TestSelectionOperators,
        TestCrossoverOperators, 
        TestMutationOperators,
        TestOperatorFactory,
        TestAdaptiveParameterController
    ]
    
    for test_class in test_classes:
        suite.addTests(loader.loadTestsFromTestCase(test_class))
    
    # Test runner
    runner = unittest.TextTestRunner(verbosity=1)
    test_result = runner.run(suite)
    
    # Performans testleri
    try:
        run_operator_benchmarks()
        print("✅ Performans testleri tamamlandı")
    except Exception as e:
        print(f"❌ Performans testi hatası: {e}")
    
    # Stres testleri
    try:
        run_operator_stress_tests()
        print("✅ Stres testleri tamamlandı")
    except Exception as e:
        print(f"❌ Stres testi hatası: {e}")
    
    # Sonuç özeti
    print(f"\n📊 OPERATÖR TEST ÖZETİ")
    print(f"=" * 35)
    print(f"Toplam test: {test_result.testsRun}")
    print(f"Başarısız: {len(test_result.failures)}")
    print(f"Hata: {len(test_result.errors)}")
    
    success_rate = ((test_result.testsRun - len(test_result.failures) - len(test_result.errors)) 
                   / test_result.testsRun * 100) if test_result.testsRun > 0 else 0
    
    print(f"🎯 Başarı oranı: {success_rate:.1f}%")
    
    if success_rate >= 95:
        print("🎉 Mükemmel! Tüm operatörler çalışıyor!")
    elif success_rate >= 80:
        print("👍 İyi! Operatörler genel olarak çalışıyor!")
    else:
        print("⚠️ Operatörlerde sorunlar var!")
    
    return test_result

if __name__ == "__main__":
    run_all_operator_tests()
"""
Graf Boyama Problemi için Genetik Algoritma Implementasyonu
src/core/graph_coloring_ga.py
"""

import random
import numpy as np
import matplotlib.pyplot as plt
import time
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
import json
from datetime import datetime
import sys
import os

# Proje modüllerini import et
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

# YENİ (DOĞRU) import kısmı:
try:
    from .genetic_operators import (
        OperatorFactory, AdaptiveParameterController,
        SelectionOperator, CrossoverOperator, MutationOperator
    )
except ImportError:
    from genetic_operators import (
        OperatorFactory, AdaptiveParameterController,
        SelectionOperator, CrossoverOperator, MutationOperator
    )

# Enhanced operatörler opsiyonel
try:
    from .enhanced_genetic_operators import (
        EnhancedLocalSearch, ColorClassCrossover, 
        AdaptiveMutation, HybridGeneticAlgorithm
    )
    ENHANCED_AVAILABLE = True
except ImportError:
    ENHANCED_AVAILABLE = False
class GraphColoringGA:
    """Graf Boyama Problemi için Genetik Algoritma sınıfı"""
    
    def __init__(self, 
                 graph: Dict[int, List[int]],
                 population_size: int = 100,
                 max_generations: int = 1000,
                 crossover_rate: float = 0.8,
                 mutation_rate: float = 0.1,
                 elitism_rate: float = 0.1,
                 selection_type: str = 'tournament',
                 crossover_type: str = 'uniform',
                 mutation_type: str = 'smart',
                 adaptive_parameters: bool = True,
                 verbose: bool = True):
        
        self.graph = graph
        self.n_vertices = max(graph.keys()) + 1 if graph else 0
        self.population_size = population_size
        self.max_generations = max_generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.elitism_rate = elitism_rate
        self.verbose = verbose
        
        # Operatörleri oluştur
        self.selection_operator = OperatorFactory.create_selection_operator(
            selection_type, tournament_size=min(5, population_size//10)
        )
        self.crossover_operator = OperatorFactory.create_crossover_operator(crossover_type)
        self.mutation_operator = OperatorFactory.create_mutation_operator(mutation_type)
        
        # Adaptif parametre kontrolü
        self.adaptive_controller = AdaptiveParameterController(
            mutation_rate, crossover_rate
        ) if adaptive_parameters else None
        
        # İstatistikler
        self.best_fitness_history = []
        self.avg_fitness_history = []
        self.diversity_history = []
        self.colors_used_history = []
        self.generation_times = []
        
        # En iyi çözüm
        self.best_solution = None
        self.best_fitness = float('-inf')
        self.best_colors_used = float('inf')
        
        # Populasyon
        self.population = []
        self.fitness_scores = []
    
    def fitness_function(self, individual: List[int]) -> float:
        """
        Fitness fonksiyonu: Çakışma sayısını minimize et ve kullanılan renk sayısını penalize et
        """
        conflicts = 0
        colors_used = len(set(individual))
        
        # Çakışmaları say
        for vertex in self.graph:
            for neighbor in self.graph[vertex]:
                if vertex < neighbor and individual[vertex] == individual[neighbor]:
                    conflicts += 1
        
        # Fitness = -conflicts - penalty_for_colors
        # Çakışma yoksa sadece renk sayısını minimize et
        if conflicts == 0:
            return 1000 - colors_used  # Çakışma olmadığında yüksek fitness
        else:
            return -conflicts - 0.1 * colors_used  # Çakışmalar varsa negatif fitness
    
    def is_valid_coloring(self, individual: List[int]) -> bool:
        """Geçerli bir boyama olup olmadığını kontrol et"""
        for vertex in self.graph:
            for neighbor in self.graph[vertex]:
                if individual[vertex] == individual[neighbor]:
                    return False
        return True
    
    def count_conflicts(self, individual: List[int]) -> int:
        """Çakışma sayısını hesapla"""
        conflicts = 0
        for vertex in self.graph:
            for neighbor in self.graph[vertex]:
                if vertex < neighbor and individual[vertex] == individual[neighbor]:
                    conflicts += 1
        return conflicts
    
    def greedy_coloring(self) -> List[int]:
        """Açgözlü boyama algoritması ile başlangıç çözümü"""
        coloring = [-1] * self.n_vertices
        
        for vertex in range(self.n_vertices):
            # Komşu renkleri bul
            neighbor_colors = set()
            if vertex in self.graph:
                for neighbor in self.graph[vertex]:
                    if neighbor < vertex and coloring[neighbor] != -1:
                        neighbor_colors.add(coloring[neighbor])
            
            # En küçük mevcut rengi ata
            color = 0
            while color in neighbor_colors:
                color += 1
            coloring[vertex] = color
        
        return coloring
    
    def initialize_population(self) -> None:
        """Populasyonu başlat"""
        self.population = []
        
        # %30 açgözlü çözümler
        greedy_count = max(1, self.population_size // 3)
        for _ in range(greedy_count):
            # Düğümleri karıştır ve açgözlü boyama yap
            vertices = list(range(self.n_vertices))
            random.shuffle(vertices)
            
            coloring = [-1] * self.n_vertices
            for vertex in vertices:
                neighbor_colors = set()
                if vertex in self.graph:
                    for neighbor in self.graph[vertex]:
                        if coloring[neighbor] != -1:
                            neighbor_colors.add(coloring[neighbor])
                
                color = 0
                while color in neighbor_colors:
                    color += 1
                coloring[vertex] = color
            
            self.population.append(coloring)
        
        # Geri kalan %70 rastgele çözümler
        max_colors = min(self.n_vertices, 15)  # Başlangıçta max 15 renk kullan
        for _ in range(self.population_size - greedy_count):
            individual = [random.randint(0, max_colors - 1) for _ in range(self.n_vertices)]
            self.population.append(individual)
        
        # Fitness değerlerini hesapla
        self.fitness_scores = [self.fitness_function(ind) for ind in self.population]
        
        if self.verbose:
            print(f"✅ Populasyon oluşturuldu: {self.population_size} birey")
            print(f"   🧬 {greedy_count} açgözlü, {self.population_size - greedy_count} rastgele")
    
    def calculate_diversity(self) -> float:
        """Populasyon çeşitliliğini hesapla"""
        if len(self.population) < 2:
            return 0.0
        
        distances = []
        for i in range(len(self.population)):
            for j in range(i + 1, len(self.population)):
                # Hamming mesafesi
                distance = sum(1 for a, b in zip(self.population[i], self.population[j]) if a != b)
                distances.append(distance / self.n_vertices)
        
        return np.mean(distances) if distances else 0.0
    
    def evolve_generation(self) -> None:
        """Bir nesil evrim geçir"""
        new_population = []
        new_fitness_scores = []
        
        # Elitizm: En iyi bireyleri koru
        elite_count = max(1, int(self.elitism_rate * self.population_size))
        elite_indices = np.argsort(self.fitness_scores)[-elite_count:]
        
        for idx in elite_indices:
            new_population.append(self.population[idx].copy())
            new_fitness_scores.append(self.fitness_scores[idx])
        
        # Geri kalan populasyonu oluştur
        while len(new_population) < self.population_size:
            # Seçim
            parent1 = self.selection_operator.select(self.population, self.fitness_scores)
            parent2 = self.selection_operator.select(self.population, self.fitness_scores)
            
            # Çaprazlama
            if random.random() < self.crossover_rate:
                child1, child2 = self.crossover_operator.crossover(parent1, parent2)
            else:
                child1, child2 = parent1.copy(), parent2.copy()
            
            # Mutasyon
            if random.random() < self.mutation_rate:
                child1 = self.mutation_operator.mutate(
                    child1, graph=self.graph, fitness_function=self.fitness_function
                )
            if random.random() < self.mutation_rate:
                child2 = self.mutation_operator.mutate(
                    child2, graph=self.graph, fitness_function=self.fitness_function
                )
            
            # Yeni populasyona ekle
            for child in [child1, child2]:
                if len(new_population) < self.population_size:
                    new_population.append(child)
                    new_fitness_scores.append(self.fitness_function(child))
        
        self.population = new_population
        self.fitness_scores = new_fitness_scores
    
    def update_statistics(self, generation: int) -> None:
        """İstatistikleri güncelle"""
        # En iyi ve ortalama fitness
        best_fitness = max(self.fitness_scores)
        avg_fitness = np.mean(self.fitness_scores)
        
        self.best_fitness_history.append(best_fitness)
        self.avg_fitness_history.append(avg_fitness)
        
        # Çeşitlilik
        diversity = self.calculate_diversity()
        self.diversity_history.append(diversity)
        
        # En iyi çözümü güncelle
        best_idx = np.argmax(self.fitness_scores)
        best_individual = self.population[best_idx]
        colors_used = len(set(best_individual))
        
        self.colors_used_history.append(colors_used)
        
        if best_fitness > self.best_fitness:
            self.best_fitness = best_fitness
            self.best_solution = best_individual.copy()
            self.best_colors_used = colors_used
        
        # Adaptif parametre güncellemesi
        if self.adaptive_controller:
            self.adaptive_controller.update_parameters(
                generation, self.max_generations, diversity
            )
            self.mutation_rate, self.crossover_rate = self.adaptive_controller.get_current_rates()
    
    def run(self) -> Dict:
        """Genetik algoritmayı çalıştır"""
        start_time = time.time()
        
        if self.verbose:
            print(f"🚀 Genetik Algoritma başlatılıyor...")
            print(f"   📊 Graf: {self.n_vertices} düğüm")
            print(f"   👥 Populasyon: {self.population_size}")
            print(f"   🔄 Maksimum nesil: {self.max_generations}")
        
        # Populasyonu başlat
        self.initialize_population()
        
        # İstatistikleri başlat
        self.update_statistics(0)
        
        # Ana evrim döngüsü
        for generation in range(self.max_generations):
            gen_start_time = time.time()
            
            # Bir nesil evrim
            self.evolve_generation()
            
            # İstatistikleri güncelle
            self.update_statistics(generation + 1)
            
            gen_time = time.time() - gen_start_time
            self.generation_times.append(gen_time)
            
            # İlerleme raporla
            if self.verbose and (generation + 1) % 50 == 0:
                conflicts = self.count_conflicts(self.best_solution)
                valid = "✅ Geçerli" if conflicts == 0 else f"❌ {conflicts} çakışma"
                print(f"   Nesil {generation + 1:4d}: "
                      f"En iyi fitness={self.best_fitness:.2f}, "
                      f"Renk sayısı={self.best_colors_used}, "
                      f"{valid}")
            
            # Erken durdurma: Geçerli çözüm bulundu
            if self.count_conflicts(self.best_solution) == 0:
                if self.verbose:
                    print(f"🎉 Geçerli çözüm bulundu! Nesil: {generation + 1}")
                break
        
        total_time = time.time() - start_time
        
        # Final sonuçları
        final_conflicts = self.count_conflicts(self.best_solution)
        is_valid = final_conflicts == 0
        
        results = {
            'best_solution': self.best_solution,
            'best_fitness': self.best_fitness,
            'colors_used': self.best_colors_used,
            'is_valid_coloring': is_valid,
            'conflicts': final_conflicts,
            'generations_run': generation + 1 if 'generation' in locals() else self.max_generations,
            'total_time': total_time,
            'avg_generation_time': np.mean(self.generation_times),
            'fitness_history': self.best_fitness_history,
            'avg_fitness_history': self.avg_fitness_history,
            'diversity_history': self.diversity_history,
            'colors_history': self.colors_used_history
        }
        
        if self.verbose:
            print(f"\n📈 Sonuçlar:")
            print(f"   🎯 En iyi fitness: {self.best_fitness:.2f}")
            print(f"   🎨 Kullanılan renk sayısı: {self.best_colors_used}")
            print(f"   ✅ Geçerli boyama: {'Evet' if is_valid else 'Hayır'}")
            if not is_valid:
                print(f"   ⚠️  Çakışma sayısı: {final_conflicts}")
            print(f"   ⏱️  Toplam süre: {total_time:.2f} saniye")
            print(f"   🔄 Çalıştırılan nesil: {results['generations_run']}")
        
        return results
    
    def plot_results(self, save_path: Optional[str] = None) -> None:
        """Sonuçları görselleştir"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        generations = range(len(self.best_fitness_history))
        
        # Fitness evrimi
        ax1.plot(generations, self.best_fitness_history, 'b-', label='En İyi Fitness', linewidth=2)
        ax1.plot(generations, self.avg_fitness_history, 'r--', label='Ortalama Fitness', alpha=0.7)
        ax1.set_xlabel('Nesil')
        ax1.set_ylabel('Fitness')
        ax1.set_title('Fitness Evrimi')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Renk sayısı evrimi
        ax2.plot(generations, self.colors_used_history, 'g-', linewidth=2)
        ax2.set_xlabel('Nesil')
        ax2.set_ylabel('Kullanılan Renk Sayısı')
        ax2.set_title('Renk Sayısı Evrimi')
        ax2.grid(True, alpha=0.3)
        
        # Populasyon çeşitliliği
        ax3.plot(generations, self.diversity_history, 'm-', linewidth=2)
        ax3.set_xlabel('Nesil')
        ax3.set_ylabel('Çeşitlilik')
        ax3.set_title('Populasyon Çeşitliliği')
        ax3.grid(True, alpha=0.3)
        
        # Nesil süreleri
        if self.generation_times:
            ax4.plot(self.generation_times, 'c-', alpha=0.7)
            ax4.set_xlabel('Nesil')
            ax4.set_ylabel('Süre (saniye)')
            ax4.set_title('Nesil Başına Süre')
            ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            # results/plots dizinini oluştur
            os.makedirs('results/plots', exist_ok=True)
            full_path = os.path.join('results/plots', save_path)
            plt.savefig(full_path, dpi=300, bbox_inches='tight')
            print(f"📊 Grafik kaydedildi: {full_path}")
        
        plt.show()
    
    def save_results(self, filename: str) -> None:
        """Sonuçları JSON dosyasına kaydet"""
        # results/ dizinini oluştur
        os.makedirs('results', exist_ok=True)
        
        results = {
            'algorithm_config': {
                'population_size': self.population_size,
                'max_generations': self.max_generations,
                'crossover_rate': self.crossover_rate,
                'mutation_rate': self.mutation_rate,
                'elitism_rate': self.elitism_rate
            },
            'graph_info': {
                'vertices': self.n_vertices,
                'edges': sum(len(adj) for adj in self.graph.values()) // 2
            },
            'results': {
                'best_solution': self.best_solution,
                'colors_used': self.best_colors_used,
                'is_valid': self.is_valid_coloring(self.best_solution),
                'conflicts': self.count_conflicts(self.best_solution),
                'best_fitness': self.best_fitness
            },
            'statistics': {
                'fitness_history': self.best_fitness_history,
                'colors_history': self.colors_used_history,
                'diversity_history': self.diversity_history
            },
            'timestamp': datetime.now().isoformat()
        }
        
        filepath = os.path.join('results', filename)
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"💾 Sonuçlar kaydedildi: {filepath}")

def main():
    """Ana test fonksiyonu"""
    print("🧪 Graph Coloring GA Test")
    print("=" * 40)
    
    try:
        # Basit test grafu oluştur (üçgen)
        test_graph = {0: [1, 2], 1: [0, 2], 2: [0, 1]}
        
        print("📊 Test grafu: Üçgen (3 düğüm, 3 kenar)")
        print("🎯 Beklenen minimum renk sayısı: 3")
        
        # GA'yı çalıştır
        ga = GraphColoringGA(
            test_graph, 
            population_size=20, 
            max_generations=50, 
            verbose=True
        )
        
        results = ga.run()
        
        # Sonuçları kontrol et
        if results['is_valid_coloring'] and results['colors_used'] == 3:
            print("✅ Test başarılı!")
        else:
            print("⚠️ Test beklendiği gibi değil")
        
        print(f"\n📈 Final sonuçlar:")
        print(f"   Renk sayısı: {results['colors_used']}")
        print(f"   Geçerli: {results['is_valid_coloring']}")
        print(f"   Çakışma: {results['conflicts']}")
        
    except Exception as e:
        print(f"❌ Test hatası: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
"""
Gelişmiş Genetik Algoritma operatörleri modülü
Enhanced Genetic Operators for Graph Coloring
"""

import random
import numpy as np
from typing import List, Tuple, Dict, Set
from abc import ABC, abstractmethod
import copy

# Existing operators import
from src.core.genetic_operators import (
    SelectionOperator, CrossoverOperator, MutationOperator,
    TournamentSelection, RouletteWheelSelection, UniformCrossover, RandomMutation
)

class EnhancedLocalSearch:
    """Graf boyama için yerel arama ile hibrit yaklaşım"""
    
    def __init__(self, max_iterations: int = 100):
        self.max_iterations = max_iterations
    
    def kempe_chain_improvement(self, individual: List[int], graph: Dict[int, List[int]]) -> List[int]:
        """Kempe chain tabanlı iyileştirme"""
        improved = individual.copy()
        
        # Çakışan düğümleri bul
        conflicted_vertices = self._find_conflicted_vertices(improved, graph)
        
        for vertex in conflicted_vertices[:5]:  # İlk 5 çakışmalı düğümle çalış
            current_color = improved[vertex]
            
            # Alternatif renkler dene
            for new_color in range(max(improved) + 2):
                if new_color != current_color:
                    # Kempe chain swap dene
                    temp_solution = self._kempe_chain_swap(improved, graph, vertex, current_color, new_color)
                    if self._count_conflicts(temp_solution, graph) < self._count_conflicts(improved, graph):
                        improved = temp_solution
                        break
        
        return improved
    
    def _kempe_chain_swap(self, individual: List[int], graph: Dict[int, List[int]], 
                         start_vertex: int, color1: int, color2: int) -> List[int]:
        """Kempe chain swap operasyonu"""
        result = individual.copy()
        
        # Color1 ve color2 arasında bağlı bileşenleri bul
        visited = set()
        queue = [start_vertex]
        swap_vertices = []
        
        while queue:
            vertex = queue.pop(0)
            if vertex in visited:
                continue
                
            visited.add(vertex)
            vertex_color = result[vertex]
            
            if vertex_color in [color1, color2]:
                swap_vertices.append(vertex)
                
                # Komşuları kontrol et
                for neighbor in graph.get(vertex, []):
                    neighbor_color = result[neighbor]
                    if neighbor not in visited and neighbor_color in [color1, color2]:
                        queue.append(neighbor)
        
        # Renkleri değiştir
        for vertex in swap_vertices:
            if result[vertex] == color1:
                result[vertex] = color2
            elif result[vertex] == color2:
                result[vertex] = color1
        
        return result
    
    def greedy_improvement(self, individual: List[int], graph: Dict[int, List[int]]) -> List[int]:
        """Açgözlü iyileştirme"""
        improved = individual.copy()
        
        # Düğümleri derece sırasına göre sırala
        degree_order = sorted(range(len(improved)), 
                            key=lambda v: len(graph.get(v, [])), reverse=True)
        
        for vertex in degree_order:
            current_color = improved[vertex]
            
            # Komşu renkleri bul
            neighbor_colors = {improved[neighbor] for neighbor in graph.get(vertex, [])}
            
            # En küçük mevcut rengi bulmaya çalış
            for color in range(max(improved) + 1):
                if color not in neighbor_colors:
                    improved[vertex] = color
                    break
        
        return improved
    
    def _find_conflicted_vertices(self, individual: List[int], graph: Dict[int, List[int]]) -> List[int]:
        """Çakışan düğümleri bul"""
        conflicted = []
        for vertex in range(len(individual)):
            for neighbor in graph.get(vertex, []):
                if individual[vertex] == individual[neighbor]:
                    conflicted.append(vertex)
                    break
        return conflicted
    
    def _count_conflicts(self, individual: List[int], graph: Dict[int, List[int]]) -> int:
        """Çakışma sayısını hesapla"""
        conflicts = 0
        for vertex in graph:
            for neighbor in graph[vertex]:
                if vertex < neighbor and individual[vertex] == individual[neighbor]:
                    conflicts += 1
        return conflicts

class ColorClassCrossover(CrossoverOperator):
    """Renk sınıfı tabanlı çaprazlama"""
    
    def crossover(self, parent1: List[int], parent2: List[int]) -> Tuple[List[int], List[int]]:
        """Renk sınıflarını koruyarak çaprazlama"""
        n = len(parent1)
        
        # Parent1'den renk sınıflarını al
        color_classes1 = self._get_color_classes(parent1)
        color_classes2 = self._get_color_classes(parent2)
        
        # Yeni çocukları oluştur
        child1 = [-1] * n
        child2 = [-1] * n
        
        # Parent1'den rastgele renk sınıflarını seç
        selected_colors1 = random.sample(list(color_classes1.keys()), 
                                       min(len(color_classes1), len(color_classes1)//2 + 1))
        
        color_mapping1 = {}
        color_mapping2 = {}
        next_color1 = 0
        next_color2 = 0
        
        # Child1 için seçilen renk sınıflarını koru
        for color in selected_colors1:
            color_mapping1[color] = next_color1
            for vertex in color_classes1[color]:
                child1[vertex] = next_color1
            next_color1 += 1
        
        # Child1'de kalan düğümleri parent2'den al
        for vertex in range(n):
            if child1[vertex] == -1:
                parent2_color = parent2[vertex]
                if parent2_color not in color_mapping1.values():
                    child1[vertex] = next_color1
                    next_color1 += 1
                else:
                    child1[vertex] = parent2_color
        
        # Child2 için benzer işlem (tersine)
        selected_colors2 = [c for c in color_classes2.keys() if c not in selected_colors1]
        
        for color in selected_colors2:
            color_mapping2[color] = next_color2
            for vertex in color_classes2[color]:
                child2[vertex] = next_color2
            next_color2 += 1
        
        for vertex in range(n):
            if child2[vertex] == -1:
                parent1_color = parent1[vertex]
                if parent1_color not in color_mapping2.values():
                    child2[vertex] = next_color2
                    next_color2 += 1
                else:
                    child2[vertex] = parent1_color
        
        return child1, child2
    
    def _get_color_classes(self, individual: List[int]) -> Dict[int, List[int]]:
        """Renk sınıflarını hesapla"""
        color_classes = {}
        for vertex, color in enumerate(individual):
            if color not in color_classes:
                color_classes[color] = []
            color_classes[color].append(vertex)
        return color_classes

class AdaptiveMutation(MutationOperator):
    """Adaptif mutasyon operatörü"""
    
    def __init__(self, initial_rate: float = 0.1, adaptation_factor: float = 0.1):
        self.base_rate = initial_rate
        self.current_rate = initial_rate
        self.adaptation_factor = adaptation_factor
        self.performance_history = []
    
    def mutate(self, individual: List[int], **kwargs) -> List[int]:
        """Adaptif mutasyon uygula"""
        graph = kwargs.get('graph', {})
        fitness_function = kwargs.get('fitness_function', None)
        generation = kwargs.get('generation', 0)
        
        # Performans geçmişine bağlı olarak mutasyon oranını ayarla
        self._adapt_mutation_rate(generation)
        
        mutated = individual.copy()
        
        # Çakışmalı düğümlere öncelik ver
        conflicted_vertices = self._find_conflicted_vertices(individual, graph)
        all_vertices = list(range(len(individual)))
        
        # Çakışmalı düğümler için yüksek mutasyon oranı
        for vertex in conflicted_vertices:
            if random.random() < min(self.current_rate * 2, 0.8):
                self._mutate_vertex(mutated, vertex, graph)
        
        # Diğer düğümler için normal mutasyon
        for vertex in all_vertices:
            if vertex not in conflicted_vertices and random.random() < self.current_rate:
                self._mutate_vertex(mutated, vertex, graph)
        
        return mutated
    
    def _adapt_mutation_rate(self, generation: int):
        """Mutasyon oranını nesile göre uyarla"""
        # İlk nesillerde yüksek, sonraki nesillerde düşük mutasyon
        if generation < 50:
            self.current_rate = self.base_rate * 1.5
        elif generation < 200:
            self.current_rate = self.base_rate
        else:
            self.current_rate = self.base_rate * 0.5
    
    def _mutate_vertex(self, individual: List[int], vertex: int, graph: Dict[int, List[int]]):
        """Tek bir düğümü mutasyona uğrat"""
        # Komşu renkleri bul
        neighbor_colors = {individual[neighbor] for neighbor in graph.get(vertex, [])}
        
        # Kullanılabilir renkler
        max_color = max(individual) if individual else 0
        available_colors = [c for c in range(max_color + 2) if c not in neighbor_colors]
        
        if available_colors:
            individual[vertex] = random.choice(available_colors)
        else:
            # Yeni renk ata
            individual[vertex] = max_color + 1
    
    def _find_conflicted_vertices(self, individual: List[int], graph: Dict[int, List[int]]) -> Set[int]:
        """Çakışan düğümleri bul"""
        conflicted = set()
        for vertex in graph:
            for neighbor in graph[vertex]:
                if individual[vertex] == individual[neighbor]:
                    conflicted.add(vertex)
                    conflicted.add(neighbor)
        return conflicted

class ElitistReplacement:
    """Elit tabanlı değiştirme stratejisi"""
    
    def __init__(self, elite_size: int = 5, diversity_factor: float = 0.3):
        self.elite_size = elite_size
        self.diversity_factor = diversity_factor
    
    def replace_population(self, current_pop: List[List[int]], 
                          new_pop: List[List[int]], 
                          fitness_scores: List[float]) -> Tuple[List[List[int]], List[float]]:
        """Elit koruma ile populasyon değiştirme"""
        
        # Mevcut populasyondan en iyileri seç
        elite_indices = np.argsort(fitness_scores)[-self.elite_size:]
        elites = [current_pop[i] for i in elite_indices]
        elite_fitness = [fitness_scores[i] for i in elite_indices]
        
        # Yeni populasyondan çeşitliliği koruyarak seç
        remaining_size = len(current_pop) - self.elite_size
        diverse_individuals, diverse_fitness = self._select_diverse_individuals(
            new_pop, remaining_size
        )
        
        # Birleştir
        final_population = elites + diverse_individuals
        final_fitness = elite_fitness + diverse_fitness
        
        return final_population, final_fitness
    
    def _select_diverse_individuals(self, population: List[List[int]], 
                                  count: int) -> Tuple[List[List[int]], List[float]]:
        """Çeşitliliği koruyarak birey seçimi"""
        selected = []
        selected_fitness = []
        
        # İlk bireyi rastgele seç
        if population:
            first_idx = random.randint(0, len(population) - 1)
            selected.append(population[first_idx])
            selected_fitness.append(0.0)  # Placeholder fitness
        
        # Geri kalanları çeşitlilik kriterine göre seç
        while len(selected) < count and len(selected) < len(population):
            best_candidate = None
            best_diversity = -1
            
            for candidate in population:
                if candidate not in selected:
                    diversity = self._calculate_diversity(candidate, selected)
                    if diversity > best_diversity:
                        best_diversity = diversity
                        best_candidate = candidate
            
            if best_candidate is not None:
                selected.append(best_candidate)
                selected_fitness.append(0.0)  # Placeholder fitness
            else:
                break
        
        return selected, selected_fitness
    
    def _calculate_diversity(self, candidate: List[int], population: List[List[int]]) -> float:
        """Bir adayın populasyona göre çeşitliliğini hesapla"""
        if not population:
            return 1.0
        
        total_distance = 0
        for individual in population:
            # Hamming mesafesi
            distance = sum(1 for a, b in zip(candidate, individual) if a != b)
            total_distance += distance / len(candidate)
        
        return total_distance / len(population)

class HybridGeneticAlgorithm:
    """Hibrit genetik algoritma - GA + Simulated Annealing"""
    
    def __init__(self, base_ga, sa_temperature: float = 100.0, sa_cooling: float = 0.95):
        self.base_ga = base_ga
        self.initial_temperature = sa_temperature
        self.cooling_rate = sa_cooling
        self.current_temperature = sa_temperature
    
    def hybrid_optimization(self, individual: List[int], graph: Dict[int, List[int]]) -> List[int]:
        """GA + Simulated Annealing hibrit optimizasyonu"""
        current_solution = individual.copy()
        current_fitness = self.base_ga.fitness_function(current_solution)
        
        best_solution = current_solution.copy()
        best_fitness = current_fitness
        
        # Simulated Annealing iterasyonları
        for iteration in range(50):  # SA iterasyon sayısı
            # Komşu çözüm üret
            neighbor = self._generate_neighbor(current_solution, graph)
            neighbor_fitness = self.base_ga.fitness_function(neighbor)
            
            # Kabul kriterleri
            if self._accept_solution(current_fitness, neighbor_fitness):
                current_solution = neighbor
                current_fitness = neighbor_fitness
                
                # En iyi çözümü güncelle
                if neighbor_fitness > best_fitness:
                    best_solution = neighbor.copy()
                    best_fitness = neighbor_fitness
            
            # Sıcaklığı düşür
            self.current_temperature *= self.cooling_rate
        
        return best_solution
    
    def _generate_neighbor(self, solution: List[int], graph: Dict[int, List[int]]) -> List[int]:
        """Komşu çözüm üret"""
        neighbor = solution.copy()
        
        # Rastgele bir düğüm seç ve rengini değiştir
        vertex = random.randint(0, len(solution) - 1)
        
        # Komşu renkleri
        neighbor_colors = {solution[n] for n in graph.get(vertex, [])}
        
        # Yeni renk seç
        available_colors = [c for c in range(max(solution) + 2) if c not in neighbor_colors]
        if available_colors:
            neighbor[vertex] = random.choice(available_colors)
        else:
            neighbor[vertex] = max(solution) + 1
        
        return neighbor
    
    def _accept_solution(self, current_fitness: float, new_fitness: float) -> bool:
        """Simulated Annealing kabul kriteri"""
        if new_fitness > current_fitness:
            return True
        
        if self.current_temperature <= 0:
            return False
        
        probability = np.exp((new_fitness - current_fitness) / self.current_temperature)
        return random.random() < probability

class MultiObjectiveSelection(SelectionOperator):
    """Çok amaçlı seçim operatörü"""
    
    def __init__(self, objectives_weights: Dict[str, float] = None):
        self.weights = objectives_weights or {
            'colors_used': 0.4,
            'conflicts': 0.4,
            'diversity': 0.2
        }
    
    def select(self, population: List[List[int]], fitness_scores: List[float], **kwargs) -> List[int]:
        """Çok amaçlı seçim"""
        graph = kwargs.get('graph', {})
        
        # Çok amaçlı skorları hesapla
        multi_scores = []
        for individual in population:
            score = self._calculate_multi_objective_score(individual, graph)
            multi_scores.append(score)
        
        # En iyi skora sahip bireyi seç
        best_idx = np.argmax(multi_scores)
        return population[best_idx].copy()
    
    def _calculate_multi_objective_score(self, individual: List[int], graph: Dict[int, List[int]]) -> float:
        """Çok amaçlı skor hesapla"""
        # Renk sayısı (minimize)
        colors_used = len(set(individual))
        colors_score = 1.0 / (1.0 + colors_used)
        
        # Çakışma sayısı (minimize)
        conflicts = self._count_conflicts(individual, graph)
        conflicts_score = 1.0 / (1.0 + conflicts)
        
        # Çeşitlilik (maximize)
        diversity_score = self._calculate_solution_diversity(individual)
        
        # Ağırlıklı toplam
        total_score = (self.weights['colors_used'] * colors_score +
                      self.weights['conflicts'] * conflicts_score +
                      self.weights['diversity'] * diversity_score)
        
        return total_score
    
    def _count_conflicts(self, individual: List[int], graph: Dict[int, List[int]]) -> int:
        """Çakışma sayısını hesapla"""
        conflicts = 0
        for vertex in graph:
            for neighbor in graph[vertex]:
                if vertex < neighbor and individual[vertex] == individual[neighbor]:
                    conflicts += 1
        return conflicts
    
    def _calculate_solution_diversity(self, individual: List[int]) -> float:
        """Çözüm içi çeşitliliği hesapla"""
        color_counts = {}
        for color in individual:
            color_counts[color] = color_counts.get(color, 0) + 1
        
        # Shannon entropi
        total = len(individual)
        entropy = 0
        for count in color_counts.values():
            if count > 0:
                p = count / total
                entropy -= p * np.log2(p)
        
        return entropy

class ConstraintRepair:
    """Kısıt ihlali onarım mekanizması"""
    
    def __init__(self, repair_strategy: str = 'greedy'):
        self.strategy = repair_strategy
    
    def repair_solution(self, individual: List[int], graph: Dict[int, List[int]]) -> List[int]:
        """Geçersiz çözümü onar"""
        if self.strategy == 'greedy':
            return self._greedy_repair(individual, graph)
        elif self.strategy == 'random':
            return self._random_repair(individual, graph)
        elif self.strategy == 'kempe':
            return self._kempe_repair(individual, graph)
        else:
            return self._greedy_repair(individual, graph)
    
    def _greedy_repair(self, individual: List[int], graph: Dict[int, List[int]]) -> List[int]:
        """Açgözlü onarım"""
        repaired = individual.copy()
        conflicted = self._find_all_conflicts(repaired, graph)
        
        # Çakışmalı düğümleri derece sırasına göre sırala
        conflict_vertices = list(set([v for edge in conflicted for v in edge]))
        conflict_vertices.sort(key=lambda v: len(graph.get(v, [])), reverse=True)
        
        for vertex in conflict_vertices:
            # Komşu renkleri
            neighbor_colors = {repaired[n] for n in graph.get(vertex, [])}
            
            # En küçük mevcut rengi bul
            for color in range(max(repaired) + 2):
                if color not in neighbor_colors:
                    repaired[vertex] = color
                    break
        
        return repaired
    
    def _random_repair(self, individual: List[int], graph: Dict[int, List[int]]) -> List[int]:
        """Rastgele onarım"""
        repaired = individual.copy()
        conflicted = self._find_all_conflicts(repaired, graph)
        
        for edge in conflicted:
            v1, v2 = edge
            # Rastgele bir düğümün rengini değiştir
            vertex_to_change = random.choice([v1, v2])
            
            neighbor_colors = {repaired[n] for n in graph.get(vertex_to_change, [])}
            available_colors = [c for c in range(max(repaired) + 2) if c not in neighbor_colors]
            
            if available_colors:
                repaired[vertex_to_change] = random.choice(available_colors)
            else:
                repaired[vertex_to_change] = max(repaired) + 1
        
        return repaired
    
    def _kempe_repair(self, individual: List[int], graph: Dict[int, List[int]]) -> List[int]:
        """Kempe chain tabanlı onarım"""
        repaired = individual.copy()
        local_search = EnhancedLocalSearch()
        return local_search.kempe_chain_improvement(repaired, graph)
    
    def _find_all_conflicts(self, individual: List[int], graph: Dict[int, List[int]]) -> List[Tuple[int, int]]:
        """Tüm çakışmaları bul"""
        conflicts = []
        for vertex in graph:
            for neighbor in graph[vertex]:
                if vertex < neighbor and individual[vertex] == individual[neighbor]:
                    conflicts.append((vertex, neighbor))
        return conflicts

class OperatorFactory:
    """Gelişmiş operatör fabrikası"""
    
    @staticmethod
    def create_enhanced_selection_operator(operator_type: str, **kwargs) -> SelectionOperator:
        """Gelişmiş seçim operatörü oluştur"""
        operators = {
            'tournament': TournamentSelection,
            'roulette': RouletteWheelSelection,
            'multi_objective': MultiObjectiveSelection
        }
        
        if operator_type not in operators:
            raise ValueError(f"Bilinmeyen seçim operatörü: {operator_type}")
        
        return operators[operator_type](**kwargs)
    
    @staticmethod
    def create_enhanced_crossover_operator(operator_type: str, **kwargs) -> CrossoverOperator:
        """Gelişmiş çaprazlama operatörü oluştur"""
        operators = {
            'uniform': UniformCrossover,
            'color_class': ColorClassCrossover
        }
        
        if operator_type not in operators:
            raise ValueError(f"Bilinmeyen çaprazlama operatörü: {operator_type}")
        
        return operators[operator_type](**kwargs)
    
    @staticmethod
    def create_enhanced_mutation_operator(operator_type: str, **kwargs) -> MutationOperator:
        """Gelişmiş mutasyon operatörü oluştur"""
        operators = {
            'random': RandomMutation,
            'adaptive': AdaptiveMutation
        }
        
        if operator_type not in operators:
            raise ValueError(f"Bilinmeyen mutasyon operatörü: {operator_type}")
        
        return operators[operator_type](**kwargs)

def test_enhanced_operators():
    """Gelişmiş operatörleri test et"""
    print("🧪 Gelişmiş Genetik Operatör Testleri")
    print("=" * 50)
    
    # Test grafu
    test_graph = {0: [1, 2], 1: [0, 2], 2: [0, 1], 3: [4], 4: [3]}
    test_population = [
        [0, 1, 2, 0, 1],
        [1, 0, 1, 2, 0],
        [2, 2, 0, 1, 1],
        [0, 2, 1, 0, 2]
    ]
    
    # Color Class Crossover testi
    print("\n🔀 Color Class Crossover Testi:")
    crossover = ColorClassCrossover()
    parent1, parent2 = test_population[0], test_population[1]
    child1, child2 = crossover.crossover(parent1, parent2)
    print(f"Ebeveyn 1: {parent1}")
    print(f"Ebeveyn 2: {parent2}")
    print(f"Çocuk 1: {child1}")
    print(f"Çocuk 2: {child2}")
    
    # Adaptive Mutation testi
    print("\n🧬 Adaptive Mutation Testi:")
    mutator = AdaptiveMutation()
    individual = [0, 0, 1, 2, 2]  # Çakışmalı
    mutated = mutator.mutate(individual, graph=test_graph, generation=10)
    print(f"Orijinal: {individual}")
    print(f"Mutasyonlu: {mutated}")
    
    # Local Search testi
    print("\n🔍 Enhanced Local Search Testi:")
    local_search = EnhancedLocalSearch()
    improved = local_search.kempe_chain_improvement(individual, test_graph)
    print(f"Orijinal: {individual}")
    print(f"İyileştirilmiş: {improved}")
    
    # Constraint Repair testi
    print("\n🔧 Constraint Repair Testi:")
    repair = ConstraintRepair()
    repaired = repair.repair_solution(individual, test_graph)
    print(f"Bozuk: {individual}")
    print(f"Onarılmış: {repaired}")
    
    # Multi-objective Selection testi
    print("\n🎯 Multi-objective Selection Testi:")
    selector = MultiObjectiveSelection()
    selected = selector.select(test_population, [0]*len(test_population), graph=test_graph)
    print(f"Seçilen: {selected}")
    
    print("\n✅ Tüm gelişmiş operatör testleri tamamlandı!")

if __name__ == "__main__":
    test_enhanced_operators()
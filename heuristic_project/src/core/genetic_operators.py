"""
Genetic Algorithm operatörleri modülü
src/core/genetic_operators.py
"""

import random
import numpy as np
from typing import List, Tuple, Dict
from abc import ABC, abstractmethod

class SelectionOperator(ABC):
    """Seçim operatörü abstract sınıfı"""
    
    @abstractmethod
    def select(self, population: List[List[int]], fitness_scores: List[float]) -> List[int]:
        pass

class TournamentSelection(SelectionOperator):
    """Tournament seçim operatörü"""
    
    def __init__(self, tournament_size: int = 5):
        self.tournament_size = tournament_size
    
    def select(self, population: List[List[int]], fitness_scores: List[float]) -> List[int]:
        tournament_indices = random.sample(range(len(population)), 
                                         min(self.tournament_size, len(population)))
        tournament_fitness = [fitness_scores[i] for i in tournament_indices]
        winner_idx = tournament_indices[np.argmax(tournament_fitness)]
        return population[winner_idx].copy()

class RouletteWheelSelection(SelectionOperator):
    """Roulette wheel seçim operatörü"""
    
    def select(self, population: List[List[int]], fitness_scores: List[float]) -> List[int]:
        # Negatif fitness değerlerini düzenle
        min_fitness = min(fitness_scores)
        adjusted_fitness = [f - min_fitness + 1 for f in fitness_scores]
        
        total_fitness = sum(adjusted_fitness)
        if total_fitness == 0:
            return random.choice(population).copy()
        
        selection_prob = random.uniform(0, total_fitness)
        current_sum = 0
        
        for i, fitness in enumerate(adjusted_fitness):
            current_sum += fitness
            if current_sum >= selection_prob:
                return population[i].copy()
        
        return population[-1].copy()

class CrossoverOperator(ABC):
    """Çaprazlama operatörü abstract sınıfı"""
    
    @abstractmethod
    def crossover(self, parent1: List[int], parent2: List[int]) -> Tuple[List[int], List[int]]:
        pass

class OrderCrossover(CrossoverOperator):
    """Order Crossover (OX) operatörü"""
    
    def crossover(self, parent1: List[int], parent2: List[int]) -> Tuple[List[int], List[int]]:
        n = len(parent1)
        
        # İki crossover noktası seç
        start, end = sorted(random.sample(range(n), 2))
        
        child1 = parent1.copy()
        child2 = parent2.copy()
        
        # Orta kısmı değiştir
        child1[start:end] = parent2[start:end]
        child2[start:end] = parent1[start:end]
        
        return child1, child2

class UniformCrossover(CrossoverOperator):
    """Uniform Crossover operatörü"""
    
    def __init__(self, exchange_probability: float = 0.5):
        self.exchange_probability = exchange_probability
    
    def crossover(self, parent1: List[int], parent2: List[int]) -> Tuple[List[int], List[int]]:
        child1, child2 = [], []
        
        for i in range(len(parent1)):
            if random.random() < self.exchange_probability:
                child1.append(parent1[i])
                child2.append(parent2[i])
            else:
                child1.append(parent2[i])
                child2.append(parent1[i])
        
        return child1, child2

class SinglePointCrossover(CrossoverOperator):
    """Single Point Crossover operatörü"""
    
    def crossover(self, parent1: List[int], parent2: List[int]) -> Tuple[List[int], List[int]]:
        n = len(parent1)
        crossover_point = random.randint(1, n-1)
        
        child1 = parent1[:crossover_point] + parent2[crossover_point:]
        child2 = parent2[:crossover_point] + parent1[crossover_point:]
        
        return child1, child2

class MutationOperator(ABC):
    """Mutasyon operatörü abstract sınıfı"""
    
    @abstractmethod
    def mutate(self, individual: List[int], **kwargs) -> List[int]:
        pass

class RandomMutation(MutationOperator):
    """Rastgele mutasyon operatörü"""
    
    def __init__(self, mutation_rate: float = 0.1):
        self.mutation_rate = mutation_rate
    
    def mutate(self, individual: List[int], **kwargs) -> List[int]:
        mutated = individual.copy()
        max_color = max(mutated) + 1
        
        for i in range(len(mutated)):
            if random.random() < self.mutation_rate:
                mutated[i] = random.randint(0, max_color)
        
        return mutated

class SmartMutation(MutationOperator):
    """Akıllı mutasyon operatörü - çakışan düğümleri hedefler"""
    
    def __init__(self, mutation_rate: float = 0.1, conflict_probability: float = 0.7):
        self.mutation_rate = mutation_rate
        self.conflict_probability = conflict_probability
    
    def mutate(self, individual: List[int], graph: Dict[int, List[int]] = None, **kwargs) -> List[int]:
        if not graph:
            # Graf bilgisi yoksa normal mutasyon
            return RandomMutation(self.mutation_rate).mutate(individual)
        
        mutated = individual.copy()
        
        # Çakışan düğümleri bul
        conflicted_vertices = self._find_conflicted_vertices(individual, graph)
        
        # Çakışan düğümler varsa öncelikle onları mutasyona uğrat
        if conflicted_vertices and random.random() < self.conflict_probability:
            vertex = random.choice(conflicted_vertices)
            neighbor_colors = {individual[neighbor] for neighbor in graph.get(vertex, [])}
            
            # Komşu olmayan renk bul
            available_colors = list(set(range(max(individual) + 2)) - neighbor_colors)
            if available_colors:
                mutated[vertex] = random.choice(available_colors)
        
        # Normal rastgele mutasyon
        for i in range(len(mutated)):
            if random.random() < self.mutation_rate:
                max_color = max(mutated) + 1
                mutated[i] = random.randint(0, max_color)
        
        return mutated
    
    def _find_conflicted_vertices(self, individual: List[int], graph: Dict[int, List[int]]) -> List[int]:
        """Çakışan düğümleri bul"""
        conflicted = []
        for vertex in range(len(individual)):
            if vertex in graph:
                for neighbor in graph[vertex]:
                    if individual[vertex] == individual[neighbor]:
                        conflicted.append(vertex)
                        break
        return conflicted

class GuidedMutation(MutationOperator):
    """Kılavuzlu mutasyon - fitness gradyanını takip eder"""
    
    def __init__(self, mutation_rate: float = 0.1):
        self.mutation_rate = mutation_rate
    
    def mutate(self, individual: List[int], fitness_function=None, **kwargs) -> List[int]:
        if not fitness_function:
            return RandomMutation(self.mutation_rate).mutate(individual)
        
        mutated = individual.copy()
        current_fitness = fitness_function(individual)
        
        for i in range(len(mutated)):
            if random.random() < self.mutation_rate:
                original_color = mutated[i]
                best_color = original_color
                best_fitness = current_fitness
                
                # Farklı renkleri dene
                for new_color in range(max(mutated) + 2):
                    if new_color != original_color:
                        mutated[i] = new_color
                        new_fitness = fitness_function(mutated)
                        
                        if new_fitness > best_fitness:
                            best_fitness = new_fitness
                            best_color = new_color
                
                mutated[i] = best_color
        
        return mutated

class OperatorFactory:
    """Operatör fabrika sınıfı"""
    
    @staticmethod
    def create_selection_operator(operator_type: str, **kwargs) -> SelectionOperator:
        operators = {
            'tournament': TournamentSelection,
            'roulette': RouletteWheelSelection
        }
        
        if operator_type not in operators:
            raise ValueError(f"Bilinmeyen seçim operatörü: {operator_type}")
        
        return operators[operator_type](**kwargs)
    
    @staticmethod
    def create_crossover_operator(operator_type: str, **kwargs) -> CrossoverOperator:
        operators = {
            'order': OrderCrossover,
            'uniform': UniformCrossover,
            'single_point': SinglePointCrossover
        }
        
        if operator_type not in operators:
            raise ValueError(f"Bilinmeyen çaprazlama operatörü: {operator_type}")
        
        return operators[operator_type](**kwargs)
    
    @staticmethod
    def create_mutation_operator(operator_type: str, **kwargs) -> MutationOperator:
        operators = {
            'random': RandomMutation,
            'smart': SmartMutation,
            'guided': GuidedMutation
        }
        
        if operator_type not in operators:
            raise ValueError(f"Bilinmeyen mutasyon operatörü: {operator_type}")
        
        return operators[operator_type](**kwargs)

class AdaptiveParameterController:
    """Adaptif parametre kontrol sınıfı"""
    
    def __init__(self, initial_mutation_rate: float = 0.1, 
                 initial_crossover_rate: float = 0.8):
        self.initial_mutation_rate = initial_mutation_rate
        self.initial_crossover_rate = initial_crossover_rate
        self.current_mutation_rate = initial_mutation_rate
        self.current_crossover_rate = initial_crossover_rate
    
    def update_parameters(self, generation: int, max_generations: int, 
                         population_diversity: float = None, **kwargs):
        """Parametreleri güncelle"""
        progress = generation / max_generations
        
        # Nesil ilerledikçe mutasyon oranını azalt
        self.current_mutation_rate = max(0.01, 
            self.initial_mutation_rate * (1 - 0.8 * progress))
        
        # Crossover oranını artır
        self.current_crossover_rate = min(0.95, 
            self.initial_crossover_rate + 0.15 * progress)
        
        # Çeşitlilik düşükse mutasyonu artır
        if population_diversity is not None and population_diversity < 0.3:
            self.current_mutation_rate *= 1.5
    
    def get_current_rates(self) -> Tuple[float, float]:
        """Mevcut oranları döndür"""
        return self.current_mutation_rate, self.current_crossover_rate

def test_operators():
    """Operatörleri test et"""
    print("🧪 Genetik Operatör Testleri")
    print("=" * 40)
    
    # Test populasyonu
    population = [
        [0, 1, 2, 0, 1],
        [1, 0, 1, 2, 0],
        [2, 2, 0, 1, 1],
        [0, 2, 1, 0, 2]
    ]
    fitness_scores = [10, 15, 8, 12]
    
    # Tournament Selection testi
    print("\n🎯 Tournament Selection Testi:")
    selector = TournamentSelection(tournament_size=3)
    selected = selector.select(population, fitness_scores)
    print(f"Seçilen birey: {selected}")
    
    # Uniform Crossover testi
    print("\n🔀 Uniform Crossover Testi:")
    crossover = UniformCrossover()
    parent1, parent2 = population[0], population[1]
    child1, child2 = crossover.crossover(parent1, parent2)
    print(f"Ebeveyn 1: {parent1}")
    print(f"Ebeveyn 2: {parent2}")
    print(f"Çocuk 1: {child1}")
    print(f"Çocuk 2: {child2}")
    
    # Smart Mutation testi
    print("\n🧠 Smart Mutation Testi:")
    
    # Basit test grafu (üçgen)
    test_graph = {0: [1, 2], 1: [0, 2], 2: [0, 1]}
    individual = [0, 0, 1]  # Çakışmalı boyama
    
    mutator = SmartMutation(mutation_rate=0.5)
    mutated = mutator.mutate(individual, graph=test_graph)
    print(f"Orijinal: {individual}")
    print(f"Mutasyonlu: {mutated}")
    
    # Operator Factory testi
    print("\n🏭 Operator Factory Testi:")
    try:
        sel_op = OperatorFactory.create_selection_operator('tournament', tournament_size=3)
        cross_op = OperatorFactory.create_crossover_operator('uniform')
        mut_op = OperatorFactory.create_mutation_operator('smart')
        print("✅ Tüm operatörler başarıyla oluşturuldu!")
    except Exception as e:
        print(f"❌ Hata: {e}")
    
    print("\n✅ Tüm testler tamamlandı!")

if __name__ == "__main__":
    test_operators()
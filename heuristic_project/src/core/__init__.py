"""
Core modül - Çekirdek algoritma bileşenleri
Graf boyama genetik algoritmasının temel sınıfları
"""

from .graph_coloring_ga import GraphColoringGA
from .graph_loader import GraphLoader, GraphGenerator
from .genetic_operators import (
    # Selection operatörleri
    SelectionOperator, TournamentSelection, RouletteWheelSelection,
    
    # Crossover operatörleri  
    CrossoverOperator, UniformCrossover, SinglePointCrossover, OrderCrossover,
    
    # Mutation operatörleri
    MutationOperator, RandomMutation, SmartMutation, GuidedMutation,
    
    # Factory ve yardımcılar
    OperatorFactory, AdaptiveParameterController
)

# Enhanced operatörler (opsiyonel)
try:
    from .enhanced_genetic_operators import (
        EnhancedLocalSearch, ColorClassCrossover, AdaptiveMutation,
        HybridGeneticAlgorithm, MultiObjectiveSelection, ConstraintRepair
    )
    ENHANCED_AVAILABLE = True
except ImportError:
    ENHANCED_AVAILABLE = False

__all__ = [
    # Ana sınıflar
    'GraphColoringGA',
    'GraphLoader',
    'GraphGenerator',
    
    # Selection
    'SelectionOperator',
    'TournamentSelection', 
    'RouletteWheelSelection',
    
    # Crossover
    'CrossoverOperator',
    'UniformCrossover',
    'SinglePointCrossover', 
    'OrderCrossover',
    
    # Mutation
    'MutationOperator',
    'RandomMutation',
    'SmartMutation',
    'GuidedMutation',
    
    # Utilities
    'OperatorFactory',
    'AdaptiveParameterController'
]

# Enhanced operatörleri ekle
if ENHANCED_AVAILABLE:
    __all__.extend([
        'EnhancedLocalSearch',
        'ColorClassCrossover', 
        'AdaptiveMutation',
        'HybridGeneticAlgorithm',
        'MultiObjectiveSelection',
        'ConstraintRepair'
    ])

def create_basic_ga(graph, **kwargs):
    """Temel GA oluşturma yardımcısı"""
    return GraphColoringGA(graph, **kwargs)

def create_advanced_ga(graph, **kwargs):
    """Gelişmiş GA oluşturma yardımcısı"""
    config = {
        'population_size': 100,
        'max_generations': 500,
        'crossover_rate': 0.9,
        'mutation_rate': 0.05,
        'selection_type': 'tournament',
        'mutation_type': 'smart',
        'adaptive_parameters': True
    }
    config.update(kwargs)
    return GraphColoringGA(graph, **config)
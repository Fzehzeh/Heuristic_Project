"""
Graf Boyama Genetik Algoritma Projesi
BLM22332E/BLM20364E Heuristic Optimization Algorithms

Bu paket graf boyama problemi için genetik algoritma implementasyonu içerir.
"""

__version__ = "1.0.0"
__author__ = "Your Name"
__email__ = "your.email@example.com"
__description__ = "Genetic Algorithm for Graph Coloring Problem"

# Ana sınıfları ve fonksiyonları dışa aktar
try:
    from .core.graph_coloring_ga import GraphColoringGA
    from .core.graph_loader import GraphLoader, GraphGenerator
    from .core.genetic_operators import (
        TournamentSelection, RouletteWheelSelection,
        UniformCrossover, RandomMutation, SmartMutation,
        OperatorFactory
    )
    from .utils import (
        ensure_directories, save_results, load_results,
        Timer, ProgressTracker, print_banner
    )
    from .config import ALGORITHM_CONFIGS, GRAPH_FILES
    
    __all__ = [
        'GraphColoringGA',
        'GraphLoader', 
        'GraphGenerator',
        'TournamentSelection',
        'RouletteWheelSelection', 
        'UniformCrossover',
        'RandomMutation',
        'SmartMutation',
        'OperatorFactory',
        'ensure_directories',
        'save_results',
        'load_results',
        'Timer',
        'ProgressTracker',
        'print_banner',
        'ALGORITHM_CONFIGS',
        'GRAPH_FILES'
    ]
    
except ImportError as e:
    print(f"⚠️ Import uyarısı: {e}")
    __all__ = []

# Paket bilgileri
def get_info():
    """Paket bilgilerini döndür"""
    return {
        'name': 'graph-coloring-ga',
        'version': __version__,
        'author': __author__,
        'description': __description__
    }

def quick_start():
    """Hızlı başlangıç kılavuzu"""
    print("🚀 Graf Boyama GA - Hızlı Başlangıç")
    print("=" * 50)
    print("1. Ana programı çalıştır:")
    print("   python -m src.main")
    print()
    print("2. Basit örnek:")
    print("   from src import GraphColoringGA, GraphLoader")
    print("   loader = GraphLoader()")
    print("   graph = loader.load_dimacs_format('data/graphs/gc_50_9')")
    print("   ga = GraphColoringGA(graph)")
    print("   results = ga.run()")
    print()
    print("3. Testleri çalıştır:")
    print("   python -m pytest src/tests/")
    print()
    print("Daha fazla bilgi için README.md dosyasına bakın!")
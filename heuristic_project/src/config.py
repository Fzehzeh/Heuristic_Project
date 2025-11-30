"""
Konfigürasyon dosyası
Graf Boyama Genetik Algoritma Projesi
src/config.py
"""

import os

# Algoritma konfigürasyonları
ALGORITHM_CONFIGS = {
    'basic': {
        'population_size': 50,
        'max_generations': 300,
        'crossover_rate': 0.8,
        'mutation_rate': 0.1,
        'elitism_rate': 0.1,
        'selection_type': 'tournament',
        'crossover_type': 'uniform',
        'mutation_type': 'random',
        'adaptive_parameters': False
    },
    
    'advanced': {
        'population_size': 100,
        'max_generations': 500,
        'crossover_rate': 0.9,
        'mutation_rate': 0.05,
        'elitism_rate': 0.15,
        'selection_type': 'tournament',
        'crossover_type': 'uniform',
        'mutation_type': 'smart',
        'adaptive_parameters': True
    },
    
    'intensive': {
        'population_size': 150,
        'max_generations': 800,
        'crossover_rate': 0.85,
        'mutation_rate': 0.08,
        'elitism_rate': 0.2,
        'selection_type': 'tournament',
        'crossover_type': 'uniform',
        'mutation_type': 'guided',
        'adaptive_parameters': True
    },
    
    'test': {
        'population_size': 30,
        'max_generations': 100,
        'crossover_rate': 0.8,
        'mutation_rate': 0.1,
        'elitism_rate': 0.1,
        'selection_type': 'tournament',
        'crossover_type': 'uniform',
        'mutation_type': 'smart',
        'adaptive_parameters': False
    }
}

# Graf dosyaları - mevcut graf dosyalarınıza göre güncellenmiş
GRAPH_FILES = {
    'gc_50': 'data/graphs/gc_50_9',
    'gc_70': 'data/graphs/gc_70_9',      
    'gc_100': 'data/graphs/gc_100_9', 
    'gc_250': 'data/graphs/gc_250_9',
    'gc_500': 'data/graphs/gc_500_9',
    'test': 'data/graphs/test_graphs.txt'
}

# Parametre tuning grid'leri
PARAMETER_GRIDS = {
    'basic_grid': {
        'population_size': [50, 100],
        'crossover_rate': [0.7, 0.8, 0.9],
        'mutation_rate': [0.05, 0.1, 0.15]
    },
    
    'extended_grid': {
        'population_size': [50, 100, 150],
        'crossover_rate': [0.7, 0.8, 0.9],
        'mutation_rate': [0.05, 0.1, 0.15],
        'selection_type': ['tournament', 'roulette'],
        'mutation_type': ['random', 'smart']
    },
    
    'full_grid': {
        'population_size': [50, 100, 150, 200],
        'crossover_rate': [0.6, 0.7, 0.8, 0.9],
        'mutation_rate': [0.01, 0.05, 0.1, 0.15, 0.2],
        'selection_type': ['tournament', 'roulette'],
        'crossover_type': ['uniform', 'single_point'],
        'mutation_type': ['random', 'smart', 'guided']
    }
}

# Çıktı dizinleri
OUTPUT_DIRS = {
    'results': 'results/',
    'plots': 'results/plots/',
    'reports': 'results/reports/',
    'experiments': 'results/experiments/',
    'csv': 'results/csv/'
}

# Görselleştirme ayarları
VISUALIZATION_CONFIG = {
    'default_layout': 'spring',
    'node_size': 300,
    'figure_size': (12, 10),
    'dpi': 300,
    'color_palette': [
        '#FF0000', '#00FF00', '#0000FF', '#FFFF00', '#FF00FF', '#00FFFF',
        '#800000', '#008000', '#000080', '#808000', '#800080', '#008080',
        '#FFA500', '#FFC0CB', '#A52A2A', '#808080', '#000000', '#FFFFFF'
    ]
}

# Performans benchmark'ları (bilinen iyi sonuçlar)
KNOWN_SOLUTIONS = {
    'gc_50_9': {
        'optimal_colors': None,  # Bilinmeyen
        'best_known': 9,
        'benchmark_time': 60.0
    },
    'gc_70_9': {                          
        'optimal_colors': None,
        'best_known': 9,
        'benchmark_time': 90.0
    },
    'gc_100_9': {
        'optimal_colors': None,
        'best_known': 9,
        'benchmark_time': 120.0
    },
    'gc_250_9': {
        'optimal_colors': None,
        'best_known': 9,
        'benchmark_time': 300.0
    },
    'gc_500_9': {
        'optimal_colors': None,
        'best_known': 9,
        'benchmark_time': 600.0
    }
}

# Proje meta bilgileri
PROJECT_INFO = {
    'title': 'Graf Boyama Genetik Algoritma Projesi',
    'course': 'BLM22332E/BLM20364E Heuristic Optimization Algorithms',
    'term': 'Final Exam Term Project',
    'problem_type': 'Graph Coloring Problem',
    'version': '1.0.0',
    'authors': ['Your Name Here'],  # Adınızı buraya ekleyin
    'date': '2024'
}

# Logging ayarları
LOGGING_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'log_file': 'results/ga_log.txt'
}

def get_graph_file_path(graph_name: str) -> str:
    """Graf dosyası yolunu döndür"""
    if graph_name in GRAPH_FILES:
        return GRAPH_FILES[graph_name]
    else:
        # Varsayılan olarak data/graphs/ klasöründe ara
        return f"data/graphs/{graph_name}"

def get_algorithm_config(config_name: str) -> dict:
    """Algoritma konfigürasyonunu döndür"""
    if config_name in ALGORITHM_CONFIGS:
        return ALGORITHM_CONFIGS[config_name].copy()
    else:
        print(f"⚠️ Bilinmeyen konfigürasyon: {config_name}. 'advanced' kullanılıyor.")
        return ALGORITHM_CONFIGS['advanced'].copy()

def create_output_directories():
    """Çıktı dizinlerini oluştur"""
    for dir_path in OUTPUT_DIRS.values():
        os.makedirs(dir_path, exist_ok=True)

def validate_config():
    """Konfigürasyon geçerliliğini kontrol et"""
    issues = []
    
    # Graf dosyalarının varlığını kontrol et
    for name, path in GRAPH_FILES.items():
        if not os.path.exists(path):
            issues.append(f"Graf dosyası bulunamadı: {path}")
    
    # Algoritma konfigürasyonlarını kontrol et
    required_keys = ['population_size', 'max_generations', 'crossover_rate', 'mutation_rate']
    for config_name, config in ALGORITHM_CONFIGS.items():
        for key in required_keys:
            if key not in config:
                issues.append(f"Eksik parametre {config_name} konfigürasyonunda: {key}")
    
    if issues:
        print("⚠️ Konfigürasyon sorunları:")
        for issue in issues:
            print(f"  - {issue}")
        return False
    else:
        print("✅ Konfigürasyon geçerli!")
        return True

if __name__ == "__main__":
    print("🔧 Konfigürasyon Dosyası Test Ediliyor...")
    print(f"📊 Mevcut algoritmalar: {list(ALGORITHM_CONFIGS.keys())}")
    print(f"📁 Mevcut graf dosyaları: {list(GRAPH_FILES.keys())}")
    
    # Konfigürasyonu doğrula
    validate_config()
    
    # Çıktı dizinlerini oluştur
    create_output_directories()
    print("📁 Çıktı dizinleri oluşturuldu!")
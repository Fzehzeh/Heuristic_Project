"""
Parametre optimizasyonu ve deney yöneticisi
src/optimization/parameter_tuning.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import product
import json
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import time
import os
import sys
import warnings
warnings.filterwarnings('ignore')

# Proje modüllerini import et
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from src.core.graph_coloring_ga import GraphColoringGA
from src.core.graph_loader import GraphLoader

class ParameterTuner:
    """Genetik algoritma parametrelerini optimize eden sınıf"""
    
    def __init__(self, graph: Dict[int, List[int]], graph_name: str = "unknown"):
        self.graph = graph
        self.graph_name = graph_name
        self.results_df = None
        self.best_params = None
        self.best_score = float('-inf')
    
    def grid_search(self, 
                   param_grid: Dict,
                   runs_per_config: int = 3,
                   max_generations: int = 500,
                   verbose: bool = True) -> pd.DataFrame:
        """Grid search ile parametre optimizasyonu"""
        
        if verbose:
            print(f"🔍 Grid Search başlatılıyor...")
            print(f"   📊 Graf: {self.graph_name}")
            print(f"   🔧 Parametre kombinasyonları: {len(list(product(*param_grid.values())))}")
            print(f"   🔄 Her konfigürasyon için çalıştırma: {runs_per_config}")
        
        results = []
        param_combinations = list(product(*param_grid.values()))
        param_names = list(param_grid.keys())
        
        for i, param_values in enumerate(param_combinations):
            config = dict(zip(param_names, param_values))
            
            if verbose:
                print(f"\n⚙️  Konfigürasyon {i+1}/{len(param_combinations)}: {config}")
            
            config_results = []
            
            for run in range(runs_per_config):
                try:
                    # GA'yı çalıştır
                    ga = GraphColoringGA(
                        graph=self.graph,
                        max_generations=max_generations,
                        verbose=False,
                        **config
                    )
                    
                    start_time = time.time()
                    result = ga.run()
                    run_time = time.time() - start_time
                    
                    # Sonuçları kaydet
                    run_result = {
                        'run': run + 1,
                        'colors_used': result['colors_used'],
                        'is_valid': result['is_valid_coloring'],
                        'conflicts': result['conflicts'],
                        'fitness': result['best_fitness'],
                        'generations': result['generations_run'],
                        'time': run_time,
                        'success_rate': 1.0 if result['is_valid_coloring'] else 0.0
                    }
                    
                    # Parametreleri ekle
                    run_result.update(config)
                    config_results.append(run_result)
                    
                    if verbose:
                        status = "✅" if result['is_valid_coloring'] else "❌"
                        print(f"      Run {run+1}: {status} {result['colors_used']} renk, "
                              f"{result['conflicts']} çakışma, {run_time:.1f}s")
                
                except Exception as e:
                    if verbose:
                        print(f"      Run {run+1}: ❌ Hata - {e}")
                    continue
            
            # Konfigürasyon ortalamasını hesapla
            if config_results:
                avg_result = {
                    'config_id': i + 1,
                    'avg_colors': np.mean([r['colors_used'] for r in config_results]),
                    'avg_fitness': np.mean([r['fitness'] for r in config_results]),
                    'avg_time': np.mean([r['time'] for r in config_results]),
                    'success_rate': np.mean([r['success_rate'] for r in config_results]),
                    'std_colors': np.std([r['colors_used'] for r in config_results]),
                    'min_colors': np.min([r['colors_used'] for r in config_results]),
                    'avg_generations': np.mean([r['generations'] for r in config_results])
                }
                avg_result.update(config)
                results.extend(config_results)
                
                # En iyi konfigürasyonu güncelle
                score = avg_result['success_rate'] * 100 - avg_result['avg_colors']
                if score > self.best_score:
                    self.best_score = score
                    self.best_params = config.copy()
                
                if verbose:
                    print(f"   📊 Ortalama: {avg_result['avg_colors']:.1f} renk, "
                          f"başarı: %{avg_result['success_rate']*100:.0f}, "
                          f"süre: {avg_result['avg_time']:.1f}s")
        
        self.results_df = pd.DataFrame(results)
        
        if verbose and self.best_params:
            print(f"\n🏆 En iyi parametreler: {self.best_params}")
            print(f"   📊 Skor: {self.best_score:.2f}")
        
        return self.results_df
    
    def bayesian_optimization(self, 
                            param_bounds: Dict,
                            n_iterations: int = 50,
                            verbose: bool = True) -> Dict:
        """Bayesian optimizasyon ile parametre arama"""
        try:
            from skopt import gp_minimize
            from skopt.space import Real, Integer, Categorical
            from skopt.utils import use_named_args
        except ImportError:
            print("❌ scikit-optimize gerekli! pip install scikit-optimize")
            return {}
        
        # Parametre uzayını tanımla
        dimensions = []
        param_names = []
        
        for param_name, bounds in param_bounds.items():
            param_names.append(param_name)
            if isinstance(bounds[0], int):
                dimensions.append(Integer(bounds[0], bounds[1], name=param_name))
            elif isinstance(bounds[0], float):
                dimensions.append(Real(bounds[0], bounds[1], name=param_name))
            elif isinstance(bounds[0], str):
                dimensions.append(Categorical(bounds, name=param_name))
        
        @use_named_args(dimensions)
        def objective(**params):
            """Optimizasyon hedef fonksiyonu"""
            try:
                ga = GraphColoringGA(
                    graph=self.graph,
                    max_generations=300,
                    verbose=False,
                    **params
                )
                
                result = ga.run()
                
                # Hedef: geçerli çözümde renk sayısını minimize et
                if result['is_valid_coloring']:
                    return result['colors_used']
                else:
                    return result['colors_used'] + result['conflicts'] * 10
                    
            except Exception as e:
                return 999  # Hata durumunda yüksek ceza
        
        if verbose:
            print(f"🎯 Bayesian optimizasyon başlatılıyor...")
            print(f"   📊 Graf: {self.graph_name}")
            print(f"   🔄 İterasyon sayısı: {n_iterations}")
        
        # Optimizasyonu çalıştır
        result = gp_minimize(
            func=objective,
            dimensions=dimensions,
            n_calls=n_iterations,
            random_state=42,
            acq_func='EI'
        )
        
        # En iyi parametreleri al
        best_params = dict(zip(param_names, result.x))
        
        if verbose:
            print(f"🏆 En iyi parametreler: {best_params}")
            print(f"   📊 En iyi skor: {result.fun}")
        
        return {
            'best_params': best_params,
            'best_score': result.fun,
            'convergence': result.func_vals
        }
    
    def analyze_results(self, save_plots: bool = True) -> None:
        """Sonuçları analiz et ve görselleştir"""
        if self.results_df is None:
            print("❌ Önce parametre araması yapın!")
            return
        
        # Temel istatistikler
        print("\n📊 PARAMETRE ANALİZİ")
        print("=" * 50)
        
        # Başarı oranları
        if 'population_size' in self.results_df.columns:
            success_by_params = self.results_df.groupby(['population_size', 'crossover_rate', 'mutation_rate']).agg({
                'success_rate': 'mean',
                'colors_used': 'mean',
                'time': 'mean'
            }).round(3)
            
            print("\n🎯 En İyi Konfigürasyonlar (Başarı Oranına Göre):")
            top_configs = success_by_params.sort_values('success_rate', ascending=False).head()
            print(top_configs)
        
        if save_plots:
            self._create_analysis_plots()
    
    def _create_analysis_plots(self) -> None:
        """Analiz grafiklerini oluştur"""
        # results/plots dizinini oluştur
        os.makedirs('results/plots', exist_ok=True)
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 1. Populasyon büyüklüğü vs renk sayısı
        if 'population_size' in self.results_df.columns:
            sns.boxplot(data=self.results_df, x='population_size', y='colors_used', ax=axes[0, 0])
            axes[0, 0].set_title('Populasyon Büyüklüğü vs Renk Sayısı')
            axes[0, 0].tick_params(axis='x', rotation=45)
        
        # 2. Çaprazlama oranı vs başarı
        if 'crossover_rate' in self.results_df.columns:
            success_by_crossover = self.results_df.groupby('crossover_rate')['success_rate'].mean()
            axes[0, 1].bar(success_by_crossover.index, success_by_crossover.values)
            axes[0, 1].set_title('Çaprazlama Oranı vs Başarı Oranı')
            axes[0, 1].set_xlabel('Çaprazlama Oranı')
            axes[0, 1].set_ylabel('Başarı Oranı')
        
        # 3. Mutasyon oranı vs renk sayısı
        if 'mutation_rate' in self.results_df.columns:
            sns.scatterplot(data=self.results_df, x='mutation_rate', y='colors_used', 
                           hue='success_rate', ax=axes[0, 2])
            axes[0, 2].set_title('Mutasyon Oranı vs Renk Sayısı')
        
        # 4. Çalışma süresi dağılımı
        self.results_df['time'].hist(bins=20, ax=axes[1, 0])
        axes[1, 0].set_title('Çalışma Süresi Dağılımı')
        axes[1, 0].set_xlabel('Süre (saniye)')
        axes[1, 0].set_ylabel('Frekans')
        
        # 5. Fitness vs renk sayısı
        sns.scatterplot(data=self.results_df, x='fitness', y='colors_used', 
                       hue='is_valid', ax=axes[1, 1])
        axes[1, 1].set_title('Fitness vs Renk Sayısı')
        
        # 6. Parametre korelasyon matrisi
        numeric_cols = ['population_size', 'crossover_rate', 'mutation_rate', 
                       'colors_used', 'fitness', 'time', 'success_rate']
        available_cols = [col for col in numeric_cols if col in self.results_df.columns]
        if len(available_cols) > 1:
            corr_matrix = self.results_df[available_cols].corr()
            sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=axes[1, 2])
            axes[1, 2].set_title('Parametre Korelasyon Matrisi')
        
        plt.tight_layout()
        
        # Kaydet
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"results/plots/parameter_analysis_{self.graph_name}_{timestamp}.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"📊 Analiz grafikleri kaydedildi: {filename}")
        
        plt.show()
    
    def save_results(self, filename: Optional[str] = None) -> None:
        """Sonuçları kaydet"""
        if self.results_df is None:
            print("❌ Kaydedilecek sonuç yok!")
            return
        
        # results dizinini oluştur
        os.makedirs('results', exist_ok=True)
        
        if filename is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"results/parameter_tuning_{self.graph_name}_{timestamp}.json"
        
        results = {
            'graph_name': self.graph_name,
            'best_params': self.best_params,
            'best_score': self.best_score,
            'experiment_data': self.results_df.to_dict('records'),
            'summary_stats': {
                'total_experiments': len(self.results_df),
                'successful_runs': len(self.results_df[self.results_df['is_valid'] == True]),
                'avg_colors': self.results_df['colors_used'].mean(),
                'min_colors': self.results_df['colors_used'].min(),
                'avg_time': self.results_df['time'].mean()
            },
            'timestamp': datetime.now().isoformat()
        }
        
        with open(filename, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"💾 Parametre tuning sonuçları kaydedildi: {filename}")

class ExperimentRunner:
    """Kapsamlı deney yöneticisi"""
    
    def __init__(self):
        self.experiments = []
        self.results = {}
    
    def run_comparison_study(self, 
                            graph_files: List[str],
                            algorithms_config: Dict,
                            runs_per_config: int = 5) -> Dict:
        """Farklı graf ve algoritma konfigürasyonları karşılaştırması"""
        
        print("🔬 KARŞILAŞTIRMALI ÇALIŞMA BAŞLATIYOR")
        print("=" * 60)
        
        all_results = []
        
        for graph_file in graph_files:
            print(f"\n📁 Graf yükleniyor: {graph_file}")
            
            try:
                loader = GraphLoader()
                graph = loader.load_dimacs_format(graph_file)
                stats = loader.get_graph_stats()
                
                print(f"   📊 {stats['vertices']} düğüm, {stats['edges']} kenar")
                
                for config_name, config in algorithms_config.items():
                    print(f"\n⚙️  Konfigürasyon: {config_name}")
                    
                    config_results = []
                    
                    for run in range(runs_per_config):
                        try:
                            ga = GraphColoringGA(
                                graph=graph,
                                verbose=False,
                                **config
                            )
                            
                            start_time = time.time()
                            result = ga.run()
                            run_time = time.time() - start_time
                            
                            run_result = {
                                'graph_file': graph_file,
                                'graph_vertices': stats['vertices'],
                                'graph_edges': stats['edges'],
                                'graph_density': stats['density'],
                                'config_name': config_name,
                                'run': run + 1,
                                'colors_used': result['colors_used'],
                                'is_valid': result['is_valid_coloring'],
                                'conflicts': result['conflicts'],
                                'fitness': result['best_fitness'],
                                'generations': result['generations_run'],
                                'time': run_time
                            }
                            
                            run_result.update(config)
                            config_results.append(run_result)
                            all_results.append(run_result)
                            
                            status = "✅" if result['is_valid_coloring'] else "❌"
                            print(f"      Run {run+1}: {status} {result['colors_used']} renk, {run_time:.1f}s")
                            
                        except Exception as e:
                            print(f"      Run {run+1}: ❌ Hata - {e}")
                            continue
                    
                    # Konfigürasyon özeti
                    if config_results:
                        valid_results = [r for r in config_results if r['is_valid']]
                        success_rate = len(valid_results) / len(config_results)
                        avg_colors = np.mean([r['colors_used'] for r in config_results])
                        avg_time = np.mean([r['time'] for r in config_results])
                        
                        print(f"   📊 Özet: %{success_rate*100:.0f} başarı, "
                              f"{avg_colors:.1f} ortalama renk, {avg_time:.1f}s")
                
            except Exception as e:
                print(f"❌ Graf yükleme hatası: {e}")
                continue
        
        # Sonuçları DataFrame'e çevir
        results_df = pd.DataFrame(all_results)
        
        # Analiz yap
        if not results_df.empty:
            self._analyze_comparison_results(results_df)
        
        return {
            'results_df': results_df,
            'summary': self._create_summary_report(results_df)
        }
    
    def _analyze_comparison_results(self, results_df: pd.DataFrame) -> None:
        """Karşılaştırma sonuçlarını analiz et"""
        print("\n📊 KARŞILAŞTIRMA ANALİZİ")
        print("=" * 50)
        
        # Graf bazında başarı oranları
        print("\n🎯 Graf Bazında Başarı Oranları:")
        success_by_graph = results_df.groupby('graph_file').agg({
            'is_valid': 'mean',
            'colors_used': 'mean',
            'time': 'mean'
        }).round(3)
        success_by_graph.columns = ['Başarı_Oranı', 'Ortalama_Renk', 'Ortalama_Süre']
        print(success_by_graph)
        
        # Konfigürasyon bazında performans
        print("\n⚙️  Konfigürasyon Bazında Performans:")
        perf_by_config = results_df.groupby('config_name').agg({
            'is_valid': 'mean',
            'colors_used': 'mean',
            'time': 'mean',
            'generations': 'mean'
        }).round(3)
        perf_by_config.columns = ['Başarı_Oranı', 'Ortalama_Renk', 'Ortalama_Süre', 'Ortalama_Nesil']
        print(perf_by_config)
        
        # Görselleştirme
        self._create_comparison_plots(results_df)
    
    def _create_comparison_plots(self, results_df: pd.DataFrame) -> None:
        """Karşılaştırma grafiklerini oluştur"""
        # results/plots dizinini oluştur
        os.makedirs('results/plots', exist_ok=True)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Graf büyüklüğü vs performans
        sns.scatterplot(data=results_df, x='graph_vertices', y='colors_used', 
                       hue='config_name', style='is_valid', ax=axes[0, 0])
        axes[0, 0].set_title('Graf Büyüklüğü vs Renk Sayısı')
        axes[0, 0].set_xlabel('Düğüm Sayısı')
        
        # 2. Konfigürasyon karşılaştırması
        sns.boxplot(data=results_df, x='config_name', y='colors_used', ax=axes[0, 1])
        axes[0, 1].set_title('Konfigürasyon Bazında Renk Sayısı')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # 3. Başarı oranları
        success_rates = results_df.groupby('config_name')['is_valid'].mean()
        axes[1, 0].bar(success_rates.index, success_rates.values)
        axes[1, 0].set_title('Konfigürasyon Bazında Başarı Oranları')
        axes[1, 0].tick_params(axis='x', rotation=45)
        axes[1, 0].set_ylabel('Başarı Oranı')
        
        # 4. Süre vs kalite
        sns.scatterplot(data=results_df, x='time', y='colors_used', 
                       hue='config_name', ax=axes[1, 1])
        axes[1, 1].set_title('Süre vs Kalite')
        axes[1, 1].set_xlabel('Süre (saniye)')
        
        plt.tight_layout()
        
        # Kaydet
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"results/plots/comparison_analysis_{timestamp}.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"📊 Karşılaştırma grafikleri kaydedildi: {filename}")
        
        plt.show()
    
    def _create_summary_report(self, results_df: pd.DataFrame) -> Dict:
        """Özet rapor oluştur"""
        if results_df.empty:
            return {}
        
        return {
            'total_experiments': len(results_df),
            'unique_graphs': results_df['graph_file'].nunique(),
            'unique_configs': results_df['config_name'].nunique(),
            'overall_success_rate': results_df['is_valid'].mean(),
            'avg_colors_used': results_df['colors_used'].mean(),
            'avg_runtime': results_df['time'].mean(),
            'best_config': results_df.groupby('config_name')['is_valid'].mean().idxmax(),
            'hardest_graph': results_df.groupby('graph_file')['colors_used'].mean().idxmax()
        }

def run_parameter_tuning_example():
    """Parametre tuning örneği"""
    print("🔍 PARAMETRE TUNING ÖRNEĞİ")
    print("=" * 50)
    
    try:
        # Graf yükle
        loader = GraphLoader()
        graph = loader.load_dimacs_format("data/graphs/gc_70_9")
        
        # Parametre grid'i tanımla
        param_grid = {
            'population_size': [50, 100],
            'crossover_rate': [0.8, 0.9],
            'mutation_rate': [0.05, 0.1],
            'selection_type': ['tournament'],
            'mutation_type': ['random', 'smart']
        }
        
        # Parametre tuning yap
        tuner = ParameterTuner(graph, "gc_70_9")
        results_df = tuner.grid_search(param_grid, runs_per_config=2, max_generations=200)
        
        # Analiz et
        tuner.analyze_results()
        tuner.save_results()
        
        print(f"✅ En iyi parametreler: {tuner.best_params}")
        
    except Exception as e:
        print(f"❌ Hata: {e}")
        import traceback
        traceback.print_exc()

def run_comparison_example():
    """Karşılaştırma çalışması örneği"""
    print("🔬 KARŞILAŞTIRMA ÇALIŞMASI ÖRNEĞİ")
    print("=" * 50)
    
    try:
        # Test edilecek konfigürasyonlar
        algorithms_config = {
            'Basic_GA': {
                'population_size': 50,
                'crossover_rate': 0.8,
                'mutation_rate': 0.1,
                'max_generations': 200,
                'selection_type': 'tournament',
                'crossover_type': 'uniform',
                'mutation_type': 'random',
                'adaptive_parameters': False
            },
            'Smart_GA': {
                'population_size': 100,
                'crossover_rate': 0.9,
                'mutation_rate': 0.05,
                'max_generations': 300,
                'selection_type': 'tournament',
                'crossover_type': 'uniform',
                'mutation_type': 'smart',
                'adaptive_parameters': True
            }
        }
        
        # Test grafları
        graph_files = ["data/graphs/gc_70_9"]
        
        # Karşılaştırma çalışması yap
        runner = ExperimentRunner()
        results = runner.run_comparison_study(
            graph_files=graph_files,
            algorithms_config=algorithms_config,
            runs_per_config=2
        )
        
        # Sonuçları kaydet
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # CSV sonuçları
        csv_file = f"results/comparison_results_{timestamp}.csv"
        results['results_df'].to_csv(csv_file, index=False)
        
        # JSON özeti
        json_file = f"results/comparison_summary_{timestamp}.json"
        with open(json_file, 'w') as f:
            json.dump(results['summary'], f, indent=2)
        
        print(f"💾 Karşılaştırma sonuçları kaydedildi:")
        print(f"   📊 CSV: {csv_file}")
        print(f"   📋 Özet: {json_file}")
        
    except Exception as e:
        print(f"❌ Hata: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    print("🧪 PARAMETRE OPTİMİZASYONU VE DENEY YÖNETİCİSİ")
    print("=" * 60)
    
    choice = input("\nSeçim yapın:\n1. Parametre Tuning\n2. Karşılaştırma Çalışması\n3. Her ikisi\nSeçim (1-3): ")
    
    if choice in ['1', '3']:
        print("\n🔍 Parametre tuning başlatılıyor...")
        run_parameter_tuning_example()
    
    if choice in ['2', '3']:
        print("\n🔬 Karşılaştırma çalışması başlatılıyor...")
        run_comparison_example()
    
    print("\n✅ Tüm deneyler tamamlandı!")
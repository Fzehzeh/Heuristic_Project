"""
Benchmark ve performans karşılaştırma sistemi
src/benchmark/benchmark_system.py
"""

import os
import json
import time
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns

# Proje modüllerini import et
import sys
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from src.core.graph_coloring_ga import GraphColoringGA
from src.core.graph_loader import GraphLoader
from src.utils import Timer, create_timestamp, ensure_directories

class BenchmarkSystem:
    """Benchmark sistemi - bilinen optimal sonuçlarla karşılaştırma"""
    
    def __init__(self):
        self.benchmark_data = {}
        self.load_known_solutions()
        ensure_directories()
    
    def load_known_solutions(self):
        """Bilinen optimal çözümleri yükle"""
        # Bilinen DIMACS benchmark sonuçları
        self.benchmark_data = {
            # Küçük test grafları
            'triangle': {'optimal_colors': 3, 'vertices': 3, 'edges': 3, 'density': 1.0},
            'square': {'optimal_colors': 2, 'vertices': 4, 'edges': 4, 'density': 0.67},
            'pentagon': {'optimal_colors': 3, 'vertices': 5, 'edges': 5, 'density': 0.5},
            'complete_5': {'optimal_colors': 5, 'vertices': 5, 'edges': 10, 'density': 1.0},
            'wheel_6': {'optimal_colors': 4, 'vertices': 6, 'edges': 10, 'density': 0.67},
            
            # DIMACS benchmark instances (gerçek veriler)
            'gc_50_1': {'optimal_colors': None, 'best_known': 6, 'vertices': 50, 'edges': 113},
            'gc_50_3': {'optimal_colors': None, 'best_known': 6, 'vertices': 50, 'edges': 136},
            'gc_50_5': {'optimal_colors': None, 'best_known': 6, 'vertices': 50, 'edges': 187},
            'gc_70_1': {'optimal_colors': None, 'best_known': 7, 'vertices': 70, 'edges': 210},
            'gc_70_3': {'optimal_colors': None, 'best_known': 7, 'vertices': 70, 'edges': 279},
            'gc_70_5': {'optimal_colors': None, 'best_known': 7, 'vertices': 70, 'edges': 349},
            'gc_70_7': {'optimal_colors': None, 'best_known': 7, 'vertices': 70, 'edges': 419},
            'gc_70_9': {'optimal_colors': None, 'best_known': 7, 'vertices': 70, 'edges': 489},
            'gc_100_1': {'optimal_colors': None, 'best_known': 8, 'vertices': 100, 'edges': 300},
            'gc_100_3': {'optimal_colors': None, 'best_known': 8, 'vertices': 100, 'edges': 399},
            'gc_100_5': {'optimal_colors': None, 'best_known': 8, 'vertices': 100, 'edges': 499},
            'gc_100_7': {'optimal_colors': None, 'best_known': 8, 'vertices': 100, 'edges': 599},
            'gc_100_9': {'optimal_colors': None, 'best_known': 8, 'vertices': 100, 'edges': 699},
            'gc_250_1': {'optimal_colors': None, 'best_known': 9, 'vertices': 250, 'edges': 750},
            'gc_250_3': {'optimal_colors': None, 'best_known': 9, 'vertices': 250, 'edges': 999},
            'gc_250_5': {'optimal_colors': None, 'best_known': 9, 'vertices': 250, 'edges': 1249},
            'gc_250_7': {'optimal_colors': None, 'best_known': 9, 'vertices': 250, 'edges': 1499},
            'gc_250_9': {'optimal_colors': None, 'best_known': 9, 'vertices': 250, 'edges': 1749},
            'gc_500_1': {'optimal_colors': None, 'best_known': 10, 'vertices': 500, 'edges': 1500},
            'gc_500_3': {'optimal_colors': None, 'best_known': 10, 'vertices': 500, 'edges': 1999},
            'gc_500_5': {'optimal_colors': None, 'best_known': 10, 'vertices': 500, 'edges': 2499},
            'gc_500_7': {'optimal_colors': None, 'best_known': 10, 'vertices': 500, 'edges': 2999},
            'gc_500_9': {'optimal_colors': None, 'best_known': 10, 'vertices': 500, 'edges': 3499},
            
            'gc_70_1': {'optimal_colors': None, 'best_known': 7, 'vertices': 70, 'edges': 210},
            'gc_70_3': {'optimal_colors': None, 'best_known': 7, 'vertices': 70, 'edges': 279},
            'gc_70_5': {'optimal_colors': None, 'best_known': 7, 'vertices': 70, 'edges': 349},
            'gc_70_7': {'optimal_colors': None, 'best_known': 7, 'vertices': 70, 'edges': 419},
            'gc_70_9': {'optimal_colors': None, 'best_known': 9, 'vertices': 70, 'edges': 489},
        
            'gc_100_1': {'optimal_colors': None, 'best_known': 8, 'vertices': 100, 'edges': 300},
            'gc_100_3': {'optimal_colors': None, 'best_known': 8, 'vertices': 100, 'edges': 399},
            'gc_100_5': {'optimal_colors': None, 'best_known': 8, 'vertices': 100, 'edges': 499},
            'gc_100_7': {'optimal_colors': None, 'best_known': 8, 'vertices': 100, 'edges': 599},
            'gc_100_9': {'optimal_colors': None, 'best_known': 9, 'vertices': 100, 'edges': 699},
        
            'gc_250_1': {'optimal_colors': None, 'best_known': 9, 'vertices': 250, 'edges': 750},
            'gc_250_3': {'optimal_colors': None, 'best_known': 9, 'vertices': 250, 'edges': 999},
            'gc_250_5': {'optimal_colors': None, 'best_known': 9, 'vertices': 250, 'edges': 1249},
            'gc_250_7': {'optimal_colors': None, 'best_known': 9, 'vertices': 250, 'edges': 1499},
            'gc_250_9': {'optimal_colors': None, 'best_known': 9, 'vertices': 250, 'edges': 1749},
        
            'gc_500_1': {'optimal_colors': None, 'best_known': 10, 'vertices': 500, 'edges': 1500},
            'gc_500_3': {'optimal_colors': None, 'best_known': 10, 'vertices': 500, 'edges': 1999},
            'gc_500_5': {'optimal_colors': None, 'best_known': 10, 'vertices': 500, 'edges': 2499},
            'gc_500_7': {'optimal_colors': None, 'best_known': 10, 'vertices': 500, 'edges': 2999},
            'gc_500_9': {'optimal_colors': None, 'best_known': 10, 'vertices': 500, 'edges': 3499},
            
            # Diğer bilinen graflar
            'queen5_5': {'optimal_colors': 5, 'vertices': 25, 'edges': 320},
            'queen6_6': {'optimal_colors': 7, 'vertices': 36, 'edges': 460},
            'queen7_7': {'optimal_colors': 7, 'vertices': 49, 'edges': 616},
            'queen8_8': {'optimal_colors': 9, 'vertices': 64, 'edges': 806},
            
            # Mycielski grafları
            'myciel3': {'optimal_colors': 4, 'vertices': 11, 'edges': 20},
            'myciel4': {'optimal_colors': 5, 'vertices': 23, 'edges': 71},
            'myciel5': {'optimal_colors': 6, 'vertices': 47, 'edges': 236},
            'myciel6': {'optimal_colors': 7, 'vertices': 95, 'edges': 755},
            'myciel7': {'optimal_colors': 8, 'vertices': 191, 'edges': 2360},
            
            # Düzlemsel graflar
            'planar50': {'optimal_colors': 4, 'vertices': 50, 'edges': 138},
            'planar100': {'optimal_colors': 4, 'vertices': 100, 'edges': 281},
        }
        
        # Benchmark dosyasını kaydet
        self.save_benchmark_data()
    
    def save_benchmark_data(self):
        """Benchmark verilerini dosyaya kaydet"""
        benchmark_file = 'data/benchmark/known_solutions.json'
        os.makedirs(os.path.dirname(benchmark_file), exist_ok=True)
        
        with open(benchmark_file, 'w') as f:
            json.dump(self.benchmark_data, f, indent=2)
    
    def get_benchmark_info(self, graph_name: str) -> Dict[str, Any]:
        """Graf için benchmark bilgilerini al"""
        # Dosya adından graf adını çıkar
        base_name = os.path.basename(graph_name).replace('.txt', '').replace('test_', '')
        
        if base_name in self.benchmark_data:
            return self.benchmark_data[base_name]
        
        # Benzer isimleri ara
        for key in self.benchmark_data:
            if key in base_name or base_name in key:
                return self.benchmark_data[key]
        
        return {'optimal_colors': None, 'best_known': None}
    
    def calculate_performance_metrics(self, result: Dict, graph_name: str) -> Dict[str, float]:
        """Performans metriklerini hesapla"""
        benchmark_info = self.get_benchmark_info(graph_name)
        metrics = {}
        
        # Temel metrikler
        colors_used = result.get('colors_used', float('inf'))
        is_valid = result.get('is_valid_coloring', False)
        runtime = result.get('total_time', float('inf'))
        generations = result.get('generations_run', 0)
        
        metrics['colors_used'] = colors_used
        metrics['is_valid'] = is_valid
        metrics['runtime'] = runtime
        metrics['generations'] = generations
        
        # Optimal ile karşılaştırma
        optimal_colors = benchmark_info.get('optimal_colors')
        best_known = benchmark_info.get('best_known')
        
        if optimal_colors is not None:
            metrics['optimality_ratio'] = colors_used / optimal_colors if is_valid else float('inf')
            metrics['optimal_gap'] = colors_used - optimal_colors if is_valid else float('inf')
            metrics['is_optimal'] = (colors_used == optimal_colors) and is_valid
        elif best_known is not None:
            metrics['best_known_ratio'] = colors_used / best_known if is_valid else float('inf')
            metrics['best_known_gap'] = colors_used - best_known if is_valid else float('inf')
            metrics['matches_best_known'] = (colors_used == best_known) and is_valid
        
        # Kalite skoru (0-100)
        if optimal_colors is not None and is_valid:
            metrics['quality_score'] = max(0, 100 * (optimal_colors / colors_used))
        elif best_known is not None and is_valid:
            metrics['quality_score'] = max(0, 100 * (best_known / colors_used))
        else:
            metrics['quality_score'] = 0 if not is_valid else 50
        
        # Verimlilik skoru (hız ve kalite kombinasyonu)
        if is_valid and runtime > 0:
            base_efficiency = 1000 / runtime  # Saniye başına puan
            if optimal_colors is not None:
                efficiency_bonus = optimal_colors / colors_used
            elif best_known is not None:
                efficiency_bonus = best_known / colors_used
            else:
                efficiency_bonus = 1.0
            
            metrics['efficiency_score'] = base_efficiency * efficiency_bonus
        else:
            metrics['efficiency_score'] = 0
        
        return metrics

class ComparisonEngine:
    """Farklı algoritma/parametre konfigürasyonlarını karşılaştırma"""
    
    def __init__(self):
        self.benchmark_system = BenchmarkSystem()
        self.comparison_results = []
    
    def run_comparison_suite(self, 
                           graph_files: List[str], 
                           algorithm_configs: Dict[str, Dict],
                           runs_per_config: int = 3) -> pd.DataFrame:
        """Kapsamlı karşılaştırma suite'i çalıştır"""
        
        print("🏁 Karşılaştırma Suite'i Başlatılıyor")
        print("=" * 60)
        
        all_results = []
        
        for graph_file in graph_files:
            if not os.path.exists(graph_file):
                print(f"⚠️ Graf dosyası bulunamadı: {graph_file}")
                continue
            
            graph_name = os.path.basename(graph_file)
            print(f"\n📊 Graf: {graph_name}")
            
            try:
                # Graf yükle
                loader = GraphLoader()
                graph = loader.load_dimacs_format(graph_file)
                graph_stats = loader.get_graph_stats()
                
                # Benchmark bilgileri
                benchmark_info = self.benchmark_system.get_benchmark_info(graph_name)
                print(f"   🎯 Hedef renk sayısı: {benchmark_info.get('optimal_colors') or benchmark_info.get('best_known', 'Bilinmeyen')}")
                
                # Her konfigürasyon için test
                for config_name, config in algorithm_configs.items():
                    print(f"\n   ⚙️ Konfigürasyon: {config_name}")
                    
                    config_results = []
                    
                    for run in range(runs_per_config):
                        print(f"      Run {run + 1}/{runs_per_config}...", end=" ")
                        
                        try:
                            # GA çalıştır
                            ga = GraphColoringGA(graph, verbose=False, **config)
                            
                            with Timer() as timer:
                                result = ga.run()
                            
                            # Performans metriklerini hesapla
                            metrics = self.benchmark_system.calculate_performance_metrics(result, graph_name)
                            
                            # Sonucu kaydet
                            run_result = {
                                'graph_name': graph_name,
                                'graph_vertices': graph_stats.get('vertices', 0),
                                'graph_edges': graph_stats.get('edges', 0),
                                'graph_density': graph_stats.get('density', 0),
                                'config_name': config_name,
                                'run_number': run + 1,
                                'timestamp': datetime.now().isoformat(),
                                **config,
                                **result,
                                **metrics,
                                **benchmark_info
                            }
                            
                            config_results.append(run_result)
                            all_results.append(run_result)
                            
                            # Sonuç özeti
                            status = "✅" if result['is_valid_coloring'] else "❌"
                            print(f"{status} {result['colors_used']} renk ({timer.elapsed():.1f}s)")
                            
                        except Exception as e:
                            print(f"❌ Hata: {e}")
                            continue
                    
                    # Konfigürasyon özeti
                    if config_results:
                        valid_results = [r for r in config_results if r['is_valid_coloring']]
                        success_rate = len(valid_results) / len(config_results) * 100
                        
                        if valid_results:
                            avg_colors = np.mean([r['colors_used'] for r in valid_results])
                            avg_quality = np.mean([r['quality_score'] for r in valid_results])
                            print(f"      📊 Özet: {success_rate:.0f}% başarı, {avg_colors:.1f} ortalama renk, {avg_quality:.0f} kalite skoru")
                        else:
                            print(f"      📊 Özet: {success_rate:.0f}% başarı")
            
            except Exception as e:
                print(f"❌ Graf yükleme hatası: {e}")
                continue
        
        # Sonuçları DataFrame'e çevir
        results_df = pd.DataFrame(all_results)
        
        if not results_df.empty:
            # Analiz yap
            self.analyze_comparison_results(results_df)
            
            # Sonuçları kaydet
            timestamp = create_timestamp()
            csv_file = f'results/comparison_suite_{timestamp}.csv'
            results_df.to_csv(csv_file, index=False)
            print(f"\n💾 Karşılaştırma sonuçları kaydedildi: {csv_file}")
        
        return results_df
    
    def analyze_comparison_results(self, results_df: pd.DataFrame):
        """Karşılaştırma sonuçlarını analiz et"""
        print("\n📊 KARŞILAŞTIRMA ANALİZİ")
        print("=" * 60)
        
        # Genel başarı istatistikleri
        total_runs = len(results_df)
        successful_runs = len(results_df[results_df['is_valid'] == True])
        success_rate = successful_runs / total_runs * 100 if total_runs > 0 else 0
        
        print(f"🎯 Genel Başarı Oranı: {success_rate:.1f}% ({successful_runs}/{total_runs})")
        
        # Konfigürasyon bazında analiz
        if 'config_name' in results_df.columns:
            print("\n⚙️ Konfigürasyon Bazında Performans:")
            config_analysis = results_df.groupby('config_name').agg({
                'is_valid': 'mean',
                'colors_used': 'mean',
                'quality_score': 'mean',
                'runtime': 'mean',
                'efficiency_score': 'mean'
            }).round(3)
            
            config_analysis.columns = ['Başarı_Oranı', 'Ortalama_Renk', 'Kalite_Skoru', 'Ortalama_Süre', 'Verimlilik']
            print(config_analysis)
            
            # En iyi konfigürasyon
            best_config = config_analysis['Kalite_Skoru'].idxmax()
            print(f"\n🏆 En İyi Konfigürasyon: {best_config}")
        
        # Graf bazında analiz
        if 'graph_name' in results_df.columns:
            print("\n📈 Graf Bazında Zorluk Analizi:")
            graph_analysis = results_df.groupby('graph_name').agg({
                'is_valid': 'mean',
                'colors_used': 'mean',
                'quality_score': 'mean',
                'runtime': 'mean'
            }).round(3)
            
            graph_analysis.columns = ['Başarı_Oranı', 'Ortalama_Renk', 'Kalite_Skoru', 'Ortalama_Süre']
            graph_analysis = graph_analysis.sort_values('Başarı_Oranı')
            print("En zor graflar (düşük başarı oranı):")
            print(graph_analysis.head(5))
        
        # Optimal/best-known karşılaştırması
        optimal_results = results_df[results_df['is_valid'] == True]
        if not optimal_results.empty:
            if 'is_optimal' in optimal_results.columns:
                optimal_count = optimal_results['is_optimal'].sum()
                print(f"\n🎯 Optimal Çözüm Sayısı: {optimal_count}")
            
            if 'matches_best_known' in optimal_results.columns:
                best_known_count = optimal_results['matches_best_known'].sum()
                print(f"🥇 Best-Known Eşleşme Sayısı: {best_known_count}")
    
    def create_comparison_plots(self, results_df: pd.DataFrame, save_dir: str = 'results/plots'):
        """Karşılaştırma grafiklerini oluştur"""
        ensure_directories()
        timestamp = create_timestamp()
        
        # 1. Konfigürasyon performans karşılaştırması
        plt.figure(figsize=(15, 10))
        
        # Subplot 1: Başarı oranları
        plt.subplot(2, 3, 1)
        if 'config_name' in results_df.columns:
            success_rates = results_df.groupby('config_name')['is_valid'].mean() * 100
            success_rates.plot(kind='bar', color='skyblue')
            plt.title('Konfigürasyon Başarı Oranları')
            plt.ylabel('Başarı Oranı (%)')
            plt.xticks(rotation=45)
        
        # Subplot 2: Kalite skorları
        plt.subplot(2, 3, 2)
        if 'config_name' in results_df.columns and 'quality_score' in results_df.columns:
            quality_scores = results_df[results_df['is_valid']].groupby('config_name')['quality_score'].mean()
            quality_scores.plot(kind='bar', color='lightgreen')
            plt.title('Ortalama Kalite Skorları')
            plt.ylabel('Kalite Skoru')
            plt.xticks(rotation=45)
        
        # Subplot 3: Çalışma süreleri
        plt.subplot(2, 3, 3)
        if 'config_name' in results_df.columns:
            runtimes = results_df.groupby('config_name')['runtime'].mean()
            runtimes.plot(kind='bar', color='salmon')
            plt.title('Ortalama Çalışma Süreleri')
            plt.ylabel('Süre (saniye)')
            plt.xticks(rotation=45)
        
        # Subplot 4: Graf zorluk analizi
        plt.subplot(2, 3, 4)
        if 'graph_vertices' in results_df.columns and 'quality_score' in results_df.columns:
            valid_results = results_df[results_df['is_valid']]
            if not valid_results.empty:
                plt.scatter(valid_results['graph_vertices'], valid_results['quality_score'], 
                           c=valid_results['graph_density'], cmap='viridis', alpha=0.6)
                plt.colorbar(label='Graf Yoğunluğu')
                plt.xlabel('Düğüm Sayısı')
                plt.ylabel('Kalite Skoru')
                plt.title('Graf Büyüklüğü vs Kalite')
        
        # Subplot 5: Renk sayısı dağılımı
        plt.subplot(2, 3, 5)
        if 'colors_used' in results_df.columns:
            valid_results = results_df[results_df['is_valid']]
            if not valid_results.empty:
                valid_results['colors_used'].hist(bins=20, color='lightblue', alpha=0.7)
                plt.xlabel('Kullanılan Renk Sayısı')
                plt.ylabel('Frekans')
                plt.title('Renk Sayısı Dağılımı')
        
        # Subplot 6: Verimlilik analizi
        plt.subplot(2, 3, 6)
        if 'efficiency_score' in results_df.columns and 'config_name' in results_df.columns:
            efficiency_scores = results_df[results_df['is_valid']].groupby('config_name')['efficiency_score'].mean()
            efficiency_scores.plot(kind='bar', color='gold')
            plt.title('Verimlilik Skorları')
            plt.ylabel('Verimlilik')
            plt.xticks(rotation=45)
        
        plt.tight_layout()
        
        # Kaydet
        plot_file = f'{save_dir}/comparison_analysis_{timestamp}.png'
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        print(f"📊 Karşılaştırma grafikleri kaydedildi: {plot_file}")
        plt.show()
    
    def generate_performance_report(self, results_df: pd.DataFrame, save_path: str = None) -> str:
        """Detaylı performans raporu oluştur"""
        
        if save_path is None:
            timestamp = create_timestamp()
            save_path = f'results/reports/performance_report_{timestamp}.html'
        
        ensure_directories()
        
        # HTML raporu oluştur
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Graf Boyama GA Performans Raporu</title>
            <meta charset="utf-8">
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                .header {{ background-color: #f0f0f0; padding: 20px; border-radius: 5px; margin-bottom: 20px; }}
                .section {{ margin-bottom: 30px; }}
                .metric-table {{ border-collapse: collapse; width: 100%; }}
                .metric-table th, .metric-table td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                .metric-table th {{ background-color: #f2f2f2; }}
                .success {{ color: green; font-weight: bold; }}
                .failure {{ color: red; font-weight: bold; }}
                .warning {{ color: orange; font-weight: bold; }}
                .highlight {{ background-color: #ffffcc; }}
            </style>
        </head>
        <body>
        """
        
        # Başlık
        html_content += f"""
        <div class="header">
            <h1>🧬 Graf Boyama Genetik Algoritma Performans Raporu</h1>
            <p><strong>Rapor Tarihi:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            <p><strong>Toplam Deney:</strong> {len(results_df)}</p>
            <p><strong>Başarılı Çözüm:</strong> {len(results_df[results_df['is_valid'] == True])}</p>
        </div>
        """
        
        # Özet istatistikler
        if not results_df.empty:
            successful_results = results_df[results_df['is_valid'] == True]
            
            html_content += """
            <div class="section">
                <h2>📊 Özet İstatistikler</h2>
                <table class="metric-table">
                    <tr><th>Metrik</th><th>Değer</th></tr>
            """
            
            # Temel metrikler
            success_rate = len(successful_results) / len(results_df) * 100 if len(results_df) > 0 else 0
            html_content += f'<tr><td>Başarı Oranı</td><td class="{"success" if success_rate > 80 else "warning" if success_rate > 50 else "failure"}">{success_rate:.1f}%</td></tr>'
            
            if not successful_results.empty:
                avg_colors = successful_results['colors_used'].mean()
                avg_runtime = successful_results['runtime'].mean()
                avg_quality = successful_results.get('quality_score', pd.Series([0])).mean()
                
                html_content += f"""
                <tr><td>Ortalama Renk Sayısı</td><td>{avg_colors:.2f}</td></tr>
                <tr><td>Ortalama Çalışma Süresi</td><td>{avg_runtime:.2f} saniye</td></tr>
                <tr><td>Ortalama Kalite Skoru</td><td>{avg_quality:.1f}</td></tr>
                """
                
                # Optimal sonuçlar
                if 'is_optimal' in successful_results.columns:
                    optimal_count = successful_results['is_optimal'].sum()
                    html_content += f'<tr><td>Optimal Çözüm Sayısı</td><td class="{"success" if optimal_count > 0 else "warning"}">{optimal_count}</td></tr>'
            
            html_content += "</table></div>"
            
            # En iyi sonuçlar
            if not successful_results.empty:
                best_quality = successful_results.loc[successful_results['quality_score'].idxmax()]
                fastest_solution = successful_results.loc[successful_results['runtime'].idxmin()]
                
                html_content += f"""
                <div class="section">
                    <h2>🏆 En İyi Sonuçlar</h2>
                    <h3>En Yüksek Kalite</h3>
                    <ul>
                        <li><strong>Graf:</strong> {best_quality['graph_name']}</li>
                        <li><strong>Konfigürasyon:</strong> {best_quality['config_name']}</li>
                        <li><strong>Renk Sayısı:</strong> {best_quality['colors_used']}</li>
                        <li><strong>Kalite Skoru:</strong> {best_quality['quality_score']:.1f}</li>
                    </ul>
                    
                    <h3>En Hızlı Çözüm</h3>
                    <ul>
                        <li><strong>Graf:</strong> {fastest_solution['graph_name']}</li>
                        <li><strong>Konfigürasyon:</strong> {fastest_solution['config_name']}</li>
                        <li><strong>Süre:</strong> {fastest_solution['runtime']:.2f} saniye</li>
                        <li><strong>Renk Sayısı:</strong> {fastest_solution['colors_used']}</li>
                    </ul>
                </div>
                """
        
        html_content += """
        </body>
        </html>
        """
        
        # Dosyaya kaydet
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        print(f"📄 Performans raporu kaydedildi: {save_path}")
        return save_path

def main():
    """Test için ana fonksiyon"""
    print("🧪 Benchmark Sistemi Test")
    print("=" * 40)
    
    # Benchmark sistemi test
    benchmark = BenchmarkSystem()
    
    # Test grafı bilgileri
    test_info = benchmark.get_benchmark_info('triangle')
    print(f"Triangle graf bilgileri: {test_info}")
    
    # Örnek sonuç
    example_result = {
        'colors_used': 3,
        'is_valid_coloring': True,
        'total_time': 0.5,
        'generations_run': 50
    }
    
    metrics = benchmark.calculate_performance_metrics(example_result, 'triangle')
    print(f"Triangle için performans metrikleri: {metrics}")
    
    print("✅ Benchmark sistemi test tamamlandı!")

if __name__ == "__main__":
    main()
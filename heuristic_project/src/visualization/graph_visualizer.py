"""
Graf boyama sonuçları için görselleştirme ve raporlama araçları
src/visualization/graph_visualizer.py
"""

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import ListedColormap
import os
import sys
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import json

# Plotly için optional import
try:
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    print("⚠️ Plotly yüklenmemiş. İnteraktif grafikler mevcut olmayacak.")

# Proje modüllerini import et
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

class GraphVisualizer:
    """Graf boyama sonuçlarını görselleştiren sınıf"""
    
    def __init__(self, graph: Dict[int, List[int]], solution: List[int] = None):
        self.graph = graph
        self.solution = solution
        self.n_vertices = len(graph) if graph else 0
        self.colors_used = len(set(solution)) if solution else 0
        
        # NetworkX grafını oluştur
        self.nx_graph = self._create_networkx_graph()
        
        # Renk paleti
        self.color_palette = self._generate_color_palette()
    
    def _create_networkx_graph(self) -> nx.Graph:
        """NetworkX graf objesi oluştur"""
        G = nx.Graph()
        G.add_nodes_from(range(self.n_vertices))
        
        edges = []
        for vertex in self.graph:
            for neighbor in self.graph[vertex]:
                if vertex < neighbor:  # Tekrarları önle
                    edges.append((vertex, neighbor))
        
        G.add_edges_from(edges)
        return G
    
    def _generate_color_palette(self) -> List[str]:
        """Renk paleti oluştur"""
        # Distinct renkler
        base_colors = [
            '#FF0000', '#00FF00', '#0000FF', '#FFFF00', '#FF00FF', '#00FFFF',
            '#800000', '#008000', '#000080', '#808000', '#800080', '#008080',
            '#FFA500', '#FFC0CB', '#A52A2A', '#808080', '#000000', '#FFFFFF',
            '#FFB6C1', '#98FB98', '#87CEEB', '#DDA0DD', '#F0E68C', '#FA8072'
        ]
        
        # Daha fazla renk gerekirse ek renkler üret
        if self.colors_used > len(base_colors):
            additional_colors = []
            for i in range(self.colors_used - len(base_colors)):
                # HSV renk uzayında rastgele renkler
                hue = (i * 137.508) % 360  # Golden angle
                color = plt.cm.hsv(hue / 360.0)
                hex_color = '#{:02x}{:02x}{:02x}'.format(
                    int(color[0] * 255), int(color[1] * 255), int(color[2] * 255)
                )
                additional_colors.append(hex_color)
            base_colors.extend(additional_colors)
        
        return base_colors[:max(self.colors_used, 1)]
    
    def plot_graph_coloring(self, 
                          layout: str = 'spring',
                          node_size: int = 300,
                          save_path: Optional[str] = None,
                          show_conflicts: bool = True,
                          title: Optional[str] = None) -> None:
        """Graf boyamasını görselleştir"""
        
        # results/plots dizinini oluştur
        os.makedirs('results/plots', exist_ok=True)
        
        fig, ax = plt.subplots(1, 1, figsize=(12, 10))
        
        # Layout hesapla
        if layout == 'spring':
            pos = nx.spring_layout(self.nx_graph, k=1, iterations=50)
        elif layout == 'circular':
            pos = nx.circular_layout(self.nx_graph)
        elif layout == 'kamada_kawai':
            pos = nx.kamada_kawai_layout(self.nx_graph)
        elif layout == 'spectral':
            pos = nx.spectral_layout(self.nx_graph)
        else:
            pos = nx.spring_layout(self.nx_graph)
        
        # Düğüm renklerini belirle
        if self.solution:
            node_colors = [self.color_palette[self.solution[node]] for node in self.nx_graph.nodes()]
        else:
            node_colors = ['lightblue'] * self.n_vertices
        
        # Çakışan kenarları bul
        conflict_edges = []
        if self.solution and show_conflicts:
            for edge in self.nx_graph.edges():
                if self.solution[edge[0]] == self.solution[edge[1]]:
                    conflict_edges.append(edge)
        
        # Grafiği çiz
        # Normal kenarlar
        normal_edges = [edge for edge in self.nx_graph.edges() if edge not in conflict_edges]
        nx.draw_networkx_edges(self.nx_graph, pos, edgelist=normal_edges, 
                              edge_color='gray', alpha=0.6, width=1, ax=ax)
        
        # Çakışan kenarlar
        if conflict_edges:
            nx.draw_networkx_edges(self.nx_graph, pos, edgelist=conflict_edges,
                                  edge_color='red', width=3, alpha=0.8, ax=ax)
        
        # Düğümler
        nx.draw_networkx_nodes(self.nx_graph, pos, node_color=node_colors,
                              node_size=node_size, ax=ax, edgecolors='black', linewidths=1)
        
        # Düğüm etiketleri
        nx.draw_networkx_labels(self.nx_graph, pos, font_size=8, font_weight='bold', ax=ax)
        
        # Başlık
        if title is None:
            if self.solution:
                conflicts = len(conflict_edges)
                title = f'Graf Boyama - {self.colors_used} Renk, {conflicts} Çakışma'
            else:
                title = 'Graf Yapısı'
        
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.axis('off')
        
        # Renk lejandı
        if self.solution:
            legend_elements = []
            used_colors = sorted(set(self.solution))
            for color_idx in used_colors:
                legend_elements.append(
                    plt.Line2D([0], [0], marker='o', color='w', 
                              markerfacecolor=self.color_palette[color_idx],
                              markersize=10, label=f'Renk {color_idx}')
                )
            ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1, 1))
        
        plt.tight_layout()
        
        if save_path:
            full_path = os.path.join('results/plots', save_path)
            plt.savefig(full_path, dpi=300, bbox_inches='tight')
            print(f"📊 Graf görselleştirmesi kaydedildi: {full_path}")
        
        plt.show()
    
    def plot_interactive_graph(self, save_path: Optional[str] = None):
        """İnteraktif graf görselleştirmesi"""
        
        if not PLOTLY_AVAILABLE:
            print("❌ Plotly yüklenmemiş! pip install plotly")
            return None
        
        # results/plots dizinini oluştur
        os.makedirs('results/plots', exist_ok=True)
        
        # Layout hesapla
        pos = nx.spring_layout(self.nx_graph, k=1, iterations=50)
        
        # Kenar koordinatları
        edge_x = []
        edge_y = []
        for edge in self.nx_graph.edges():
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])
        
        # Düğüm koordinatları
        node_x = [pos[node][0] for node in self.nx_graph.nodes()]
        node_y = [pos[node][1] for node in self.nx_graph.nodes()]
        
        # Düğüm renkleri ve bilgileri
        node_colors = []
        node_text = []
        for i, node in enumerate(self.nx_graph.nodes()):
            if self.solution:
                color_idx = self.solution[node]
                node_colors.append(self.color_palette[color_idx])
                node_text.append(f'Düğüm {node}<br>Renk: {color_idx}<br>Derece: {self.nx_graph.degree[node]}')
            else:
                node_colors.append('lightblue')
                node_text.append(f'Düğüm {node}<br>Derece: {self.nx_graph.degree[node]}')
        
        # Plotly figürü oluştur
        fig = go.Figure()
        
        # Kenarları ekle
        fig.add_trace(go.Scatter(
            x=edge_x, y=edge_y,
            mode='lines',
            line=dict(width=1, color='gray'),
            hoverinfo='none',
            showlegend=False
        ))
        
        # Düğümleri ekle
        fig.add_trace(go.Scatter(
            x=node_x, y=node_y,
            mode='markers+text',
            marker=dict(
                size=20,
                color=node_colors,
                line=dict(width=2, color='black')
            ),
            text=[str(node) for node in self.nx_graph.nodes()],
            textposition="middle center",
            hovertext=node_text,
            hoverinfo='text',
            showlegend=False
        ))
        
        # Layout ayarları
        title = "İnteraktif Graf Boyama Görselleştirmesi"
        if self.solution:
            conflicts = self.count_conflicts()
            title += f" - {self.colors_used} Renk, {conflicts} Çakışma"
        
        fig.update_layout(
            title=title,
            showlegend=False,
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            plot_bgcolor='white',
            width=800,
            height=600
        )
        
        if save_path:
            full_path = os.path.join('results/plots', save_path)
            fig.write_html(full_path)
            print(f"📊 İnteraktif graf kaydedildi: {full_path}")
        
        return fig
    
    def count_conflicts(self) -> int:
        """Çakışma sayısını hesapla"""
        if not self.solution:
            return 0
        
        conflicts = 0
        for edge in self.nx_graph.edges():
            if self.solution[edge[0]] == self.solution[edge[1]]:
                conflicts += 1
        return conflicts
    
    def create_adjacency_heatmap(self, save_path: Optional[str] = None) -> None:
        """Komşuluk matrisi ısı haritası"""
        
        # results/plots dizinini oluştur
        os.makedirs('results/plots', exist_ok=True)
        
        # Komşuluk matrisi oluştur
        adj_matrix = nx.adjacency_matrix(self.nx_graph).toarray()
        
        fig, ax = plt.subplots(1, 1, figsize=(10, 8))
        
        # Isı haritası
        sns.heatmap(adj_matrix, 
                   cmap='Blues',
                   square=True,
                   xticklabels=range(self.n_vertices),
                   yticklabels=range(self.n_vertices),
                   ax=ax)
        
        ax.set_title('Graf Komşuluk Matrisi', fontsize=14, fontweight='bold')
        ax.set_xlabel('Düğüm')
        ax.set_ylabel('Düğüm')
        
        plt.tight_layout()
        
        if save_path:
            full_path = os.path.join('results/plots', save_path)
            plt.savefig(full_path, dpi=300, bbox_inches='tight')
            print(f"📊 Komşuluk matrisi kaydedildi: {full_path}")
        
        plt.show()

class PerformanceReporter:
    """Performans analizi ve raporlama sınıfı"""
    
    def __init__(self):
        self.reports = []
        self.benchmark_data = {}
    
    def add_experiment_result(self, 
                            graph_name: str,
                            algorithm_config: Dict,
                            results: Dict,
                            graph_stats: Dict = None) -> None:
        """Deney sonucunu ekle"""
        
        report_entry = {
            'timestamp': datetime.now().isoformat(),
            'graph_name': graph_name,
            'graph_stats': graph_stats or {},
            'algorithm_config': algorithm_config,
            'results': results,
            'performance_metrics': self._calculate_performance_metrics(results, graph_stats)
        }
        
        self.reports.append(report_entry)
    
    def _calculate_performance_metrics(self, results: Dict, graph_stats: Dict = None) -> Dict:
        """Performans metriklerini hesapla"""
        metrics = {}
        
        # Temel metrikler
        metrics['solution_quality'] = results.get('colors_used', float('inf'))
        metrics['is_valid'] = results.get('is_valid_coloring', False)
        metrics['conflicts'] = results.get('conflicts', float('inf'))
        metrics['runtime'] = results.get('total_time', float('inf'))
        metrics['generations'] = results.get('generations_run', 0)
        
        # Normalleştirilmiş metrikler
        if graph_stats:
            n_vertices = graph_stats.get('vertices', 1)
            metrics['colors_per_vertex'] = metrics['solution_quality'] / n_vertices
            metrics['runtime_per_vertex'] = metrics['runtime'] / n_vertices
            
            # Graf yoğunluğu ile normalize edilmiş performans
            density = graph_stats.get('density', 0.5)
            metrics['complexity_adjusted_runtime'] = metrics['runtime'] / (n_vertices * density)
        
        # Fitness tabanlı metrikler
        if 'fitness_history' in results:
            fitness_history = results['fitness_history']
            if fitness_history:
                metrics['convergence_rate'] = self._calculate_convergence_rate(fitness_history)
                metrics['final_fitness'] = fitness_history[-1]
                metrics['improvement_ratio'] = (fitness_history[-1] - fitness_history[0]) / abs(fitness_history[0]) if fitness_history[0] != 0 else 0
        
        return metrics
    
    def _calculate_convergence_rate(self, fitness_history: List[float]) -> float:
        """Yakınsama hızını hesapla"""
        if len(fitness_history) < 10:
            return 0.0
        
        # İlk %20 ve son %20'deki ortalama fitness değişimi
        early_avg = np.mean(fitness_history[:len(fitness_history)//5])
        late_avg = np.mean(fitness_history[-len(fitness_history)//5:])
        
        generations = len(fitness_history)
        return (late_avg - early_avg) / generations if generations > 0 else 0.0
    
    def generate_comparison_report(self, save_path: Optional[str] = None) -> str:
        """Karşılaştırmalı performans raporu oluştur"""
        
        if not self.reports:
            return "Rapor oluşturmak için veri bulunamadı."
        
        # HTML raporu oluştur
        html_content = self._create_html_report()
        
        if save_path:
            # results/reports dizinini oluştur
            os.makedirs('results/reports', exist_ok=True)
            full_path = os.path.join('results/reports', save_path)
            
            with open(full_path, 'w', encoding='utf-8') as f:
                f.write(html_content)
            print(f"📊 Performans raporu kaydedildi: {full_path}")
        
        return html_content
    
    def _create_html_report(self) -> str:
        """HTML raporu oluştur"""
        
        # Rapor başlığı
        html = """
        <!DOCTYPE html>
        <html>
        <head>
            <title>Graf Boyama GA Performans Raporu</title>
            <style>
                body { font-family: Arial, sans-serif; margin: 20px; }
                .header { background-color: #f0f0f0; padding: 20px; border-radius: 5px; margin-bottom: 20px; }
                .section { margin-bottom: 30px; }
                .metric-table { border-collapse: collapse; width: 100%; }
                .metric-table th, .metric-table td { border: 1px solid #ddd; padding: 8px; text-align: left; }
                .metric-table th { background-color: #f2f2f2; }
                .success { color: green; font-weight: bold; }
                .failure { color: red; font-weight: bold; }
                .chart-container { margin: 20px 0; }
            </style>
        </head>
        <body>
        """
        
        # Başlık bölümü
        html += f"""
        <div class="header">
            <h1>🧬 Graf Boyama Genetik Algoritma Performans Raporu</h1>
            <p><strong>Rapor Tarihi:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            <p><strong>Toplam Deney Sayısı:</strong> {len(self.reports)}</p>
        </div>
        """
        
        # Özet istatistikler
        html += self._create_summary_section()
        
        # Detaylı sonuçlar tablosu
        html += self._create_detailed_results_table()
        
        # Performans analizi
        html += self._create_performance_analysis()
        
        # Kapanış
        html += """
        </body>
        </html>
        """
        
        return html
    
    def _create_summary_section(self) -> str:
        """Özet bölümü oluştur"""
        
        # Temel istatistikler
        total_experiments = len(self.reports)
        successful_experiments = sum(1 for r in self.reports if r['performance_metrics']['is_valid'])
        success_rate = successful_experiments / total_experiments * 100 if total_experiments > 0 else 0
        
        avg_colors = np.mean([r['performance_metrics']['solution_quality'] for r in self.reports])
        avg_runtime = np.mean([r['performance_metrics']['runtime'] for r in self.reports])
        
        html = f"""
        <div class="section">
            <h2>📊 Özet İstatistikler</h2>
            <table class="metric-table">
                <tr><th>Metrik</th><th>Değer</th></tr>
                <tr><td>Toplam Deney</td><td>{total_experiments}</td></tr>
                <tr><td>Başarılı Deney</td><td class="{'success' if successful_experiments > 0 else 'failure'}">{successful_experiments}</td></tr>
                <tr><td>Başarı Oranı</td><td class="{'success' if success_rate > 50 else 'failure'}">{success_rate:.1f}%</td></tr>
                <tr><td>Ortalama Renk Sayısı</td><td>{avg_colors:.2f}</td></tr>
                <tr><td>Ortalama Çalışma Süresi</td><td>{avg_runtime:.2f} saniye</td></tr>
            </table>
        </div>
        """
        
        return html
    
    def _create_detailed_results_table(self) -> str:
        """Detaylı sonuçlar tablosu oluştur"""
        
        html = """
        <div class="section">
            <h2>🔍 Detaylı Sonuçlar</h2>
            <table class="metric-table">
                <tr>
                    <th>Graf</th>
                    <th>Düğüm</th>
                    <th>Kenar</th>
                    <th>Yoğunluk</th>
                    <th>Renk Sayısı</th>
                    <th>Geçerli</th>
                    <th>Çakışma</th>
                    <th>Süre (s)</th>
                    <th>Nesil</th>
                    <th>Algoritma</th>
                </tr>
        """
        
        for report in self.reports:
            graph_stats = report['graph_stats']
            metrics = report['performance_metrics']
            config = report['algorithm_config']
            
            valid_class = "success" if metrics['is_valid'] else "failure"
            valid_text = "✅" if metrics['is_valid'] else "❌"
            
            # Algoritma konfigürasyonu özeti
            algo_summary = f"Pop:{config.get('population_size', 'N/A')}, " \
                          f"Mut:{config.get('mutation_rate', 'N/A')}, " \
                          f"Cross:{config.get('crossover_rate', 'N/A')}"
            
            html += f"""
            <tr>
                <td>{report['graph_name']}</td>
                <td>{graph_stats.get('vertices', 'N/A')}</td>
                <td>{graph_stats.get('edges', 'N/A')}</td>
                <td>{graph_stats.get('density', 0):.3f}</td>
                <td>{metrics['solution_quality']}</td>
                <td class="{valid_class}">{valid_text}</td>
                <td>{metrics['conflicts']}</td>
                <td>{metrics['runtime']:.2f}</td>
                <td>{metrics['generations']}</td>
                <td>{algo_summary}</td>
            </tr>
            """
        
        html += """
            </table>
        </div>
        """
        
        return html
    
    def _create_performance_analysis(self) -> str:
        """Performans analizi bölümü"""
        
        html = """
        <div class="section">
            <h2>📈 Performans Analizi</h2>
        """
        
        # En iyi ve en kötü performanslar
        if self.reports:
            # En iyi sonuç (en az renk kullanan geçerli çözüm)
            valid_reports = [r for r in self.reports if r['performance_metrics']['is_valid']]
            
            if valid_reports:
                best_report = min(valid_reports, key=lambda x: x['performance_metrics']['solution_quality'])
                html += f"""
                <h3>🏆 En İyi Sonuç</h3>
                <ul>
                    <li><strong>Graf:</strong> {best_report['graph_name']}</li>
                    <li><strong>Renk Sayısı:</strong> {best_report['performance_metrics']['solution_quality']}</li>
                    <li><strong>Süre:</strong> {best_report['performance_metrics']['runtime']:.2f} saniye</li>
                    <li><strong>Nesil:</strong> {best_report['performance_metrics']['generations']}</li>
                </ul>
                """
            
            # En hızlı çözüm
            fastest_report = min(self.reports, key=lambda x: x['performance_metrics']['runtime'])
            html += f"""
            <h3>⚡ En Hızlı Çözüm</h3>
            <ul>
                <li><strong>Graf:</strong> {fastest_report['graph_name']}</li>
                <li><strong>Süre:</strong> {fastest_report['performance_metrics']['runtime']:.2f} saniye</li>
                <li><strong>Renk Sayısı:</strong> {fastest_report['performance_metrics']['solution_quality']}</li>
                <li><strong>Geçerli:</strong> {'✅' if fastest_report['performance_metrics']['is_valid'] else '❌'}</li>
            </ul>
            """
        
        html += """
        </div>
        """
        
        return html
    
    def create_performance_dashboard(self, save_path: Optional[str] = None):
        """İnteraktif performans dashboard'u oluştur"""
        
        if not PLOTLY_AVAILABLE:
            print("❌ Plotly yüklenmemiş! Dashboard oluşturulamadı.")
            return None
        
        if not self.reports:
            print("Dashboard oluşturmak için veri bulunamadı.")
            return None
        
        # Subplot'lar oluştur
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Renk Sayısı Dağılımı', 'Çalışma Süresi vs Kalite', 
                           'Başarı Oranları', 'Yakınsama Analizi'),
            specs=[[{"type": "bar"}, {"type": "scatter"}],
                   [{"type": "pie"}, {"type": "scatter"}]]
        )
        
        # Veri hazırlığı
        graph_names = [r['graph_name'] for r in self.reports]
        colors_used = [r['performance_metrics']['solution_quality'] for r in self.reports]
        runtimes = [r['performance_metrics']['runtime'] for r in self.reports]
        is_valid = [r['performance_metrics']['is_valid'] for r in self.reports]
        
        # 1. Renk sayısı dağılımı
        fig.add_trace(
            go.Bar(x=graph_names, y=colors_used, name='Renk Sayısı'),
            row=1, col=1
        )
        
        # 2. Süre vs Kalite
        colors = ['green' if valid else 'red' for valid in is_valid]
        fig.add_trace(
            go.Scatter(
                x=runtimes, y=colors_used,
                mode='markers',
                marker=dict(color=colors, size=10),
                text=graph_names,
                name='Çözümler'
            ),
            row=1, col=2
        )
        
        # 3. Başarı oranları
        success_count = sum(is_valid)
        failure_count = len(is_valid) - success_count
        fig.add_trace(
            go.Pie(
                labels=['Başarılı', 'Başarısız'],
                values=[success_count, failure_count],
                name="Başarı Oranı"
            ),
            row=2, col=1
        )
        
        # 4. Yakınsama analizi (ilk raporun fitness geçmişi)
        if self.reports and 'fitness_history' in self.reports[0]['results']:
            fitness_history = self.reports[0]['results']['fitness_history']
            fig.add_trace(
                go.Scatter(
                    x=list(range(len(fitness_history))),
                    y=fitness_history,
                    mode='lines',
                    name='Fitness Evrimi'
                ),
                row=2, col=2
            )
        
        # Layout güncelle
        fig.update_layout(
            title_text="Graf Boyama GA Performans Dashboard'u",
            showlegend=True,
            height=800
        )
        
        if save_path:
            # results/reports dizinini oluştur
            os.makedirs('results/reports', exist_ok=True)
            full_path = os.path.join('results/reports', save_path)
            fig.write_html(full_path)
            print(f"📊 Dashboard kaydedildi: {full_path}")
        
        return fig
    
    def export_results_to_csv(self, save_path: str) -> None:
        """Sonuçları CSV formatında dışa aktar"""
        
        if not self.reports:
            print("Dışa aktarılacak veri bulunamadı.")
            return
        
        # results dizinini oluştur
        os.makedirs('results', exist_ok=True)
        
        # DataFrame oluştur
        data = []
        for report in self.reports:
            row = {
                'timestamp': report['timestamp'],
                'graph_name': report['graph_name'],
                'vertices': report['graph_stats'].get('vertices', 'N/A'),
                'edges': report['graph_stats'].get('edges', 'N/A'),
                'density': report['graph_stats'].get('density', 'N/A'),
                'colors_used': report['performance_metrics']['solution_quality'],
                'is_valid': report['performance_metrics']['is_valid'],
                'conflicts': report['performance_metrics']['conflicts'],
                'runtime': report['performance_metrics']['runtime'],
                'generations': report['performance_metrics']['generations'],
                'population_size': report['algorithm_config'].get('population_size', 'N/A'),
                'crossover_rate': report['algorithm_config'].get('crossover_rate', 'N/A'),
                'mutation_rate': report['algorithm_config'].get('mutation_rate', 'N/A'),
                'selection_type': report['algorithm_config'].get('selection_type', 'N/A'),
                'crossover_type': report['algorithm_config'].get('crossover_type', 'N/A'),
                'mutation_type': report['algorithm_config'].get('mutation_type', 'N/A')
            }
            data.append(row)
        
        df = pd.DataFrame(data)
        full_path = os.path.join('results', save_path)
        df.to_csv(full_path, index=False)
        print(f"📊 Sonuçlar CSV'ye aktarıldı: {full_path}")

def create_comprehensive_report(ga_results: Dict, 
                              graph: Dict[int, List[int]], 
                              graph_name: str,
                              algorithm_config: Dict,
                              save_directory: str = "results") -> None:
    """Kapsamlı rapor ve görselleştirme oluştur"""
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    print(f"📊 {graph_name} için kapsamlı rapor oluşturuluyor...")
    
    # Dizinleri oluştur
    os.makedirs(save_directory, exist_ok=True)
    os.makedirs(f"{save_directory}/plots", exist_ok=True)
    os.makedirs(f"{save_directory}/reports", exist_ok=True)
    
    # 1. Graf görselleştirmesi
    visualizer = GraphVisualizer(graph, ga_results['best_solution'])
    
    # Statik graf görselleştirmesi
    static_plot_path = f"graph_coloring_{graph_name}_{timestamp}.png"
    visualizer.plot_graph_coloring(save_path=static_plot_path, title=f"{graph_name} Graf Boyama Sonucu")
    
    # İnteraktif graf görselleştirmesi
    if PLOTLY_AVAILABLE:
        interactive_plot_path = f"interactive_graph_{graph_name}_{timestamp}.html"
        visualizer.plot_interactive_graph(save_path=interactive_plot_path)
    
    # Komşuluk matrisi
    adjacency_path = f"adjacency_matrix_{graph_name}_{timestamp}.png"
    visualizer.create_adjacency_heatmap(save_path=adjacency_path)
    
    # 2. Performans raporu
    reporter = PerformanceReporter()
    
    # Graf istatistikleri
    graph_stats = {
        'vertices': len(graph),
        'edges': sum(len(adj) for adj in graph.values()) // 2,
        'density': (2 * sum(len(adj) for adj in graph.values()) // 2) / (len(graph) * (len(graph) - 1)) if len(graph) > 1 else 0
    }
    
    reporter.add_experiment_result(graph_name, algorithm_config, ga_results, graph_stats)
    
    # HTML raporu
    html_report_path = f"performance_report_{graph_name}_{timestamp}.html"
    reporter.generate_comparison_report(save_path=html_report_path)
    
    # CSV sonuçları
    csv_results_path = f"results_{graph_name}_{timestamp}.csv"
    reporter.export_results_to_csv(csv_results_path)
    
    # İnteraktif dashboard
    if PLOTLY_AVAILABLE:
        dashboard_path = f"dashboard_{graph_name}_{timestamp}.html"
        reporter.create_performance_dashboard(save_path=dashboard_path)
    
    print(f"✅ Kapsamlı rapor tamamlandı!")
    print(f"   📊 Statik graf: {save_directory}/plots/{static_plot_path}")
    if PLOTLY_AVAILABLE:
        print(f"   🌐 İnteraktif graf: {save_directory}/plots/{interactive_plot_path}")
        print(f"   🎛️ Dashboard: {save_directory}/reports/{dashboard_path}")
    print(f"   📈 HTML rapor: {save_directory}/reports/{html_report_path}")
    print(f"   📋 CSV sonuçlar: {csv_results_path}")

def main():
    """Test için örnek kullanım"""
    try:
        from src.core.graph_loader import GraphLoader
        from src.core.graph_coloring_ga import GraphColoringGA
        
        # Graf yükle
        loader = GraphLoader()
        graph = loader.load_dimacs_format("data/graphs/gc_70_9")
        
        # GA çalıştır
        ga = GraphColoringGA(graph, max_generations=100, verbose=True)
        results = ga.run()
        
        # Kapsamlı rapor oluştur
        algorithm_config = {
            'population_size': ga.population_size,
            'max_generations': ga.max_generations,
            'crossover_rate': ga.crossover_rate,
            'mutation_rate': ga.mutation_rate
        }
        
        create_comprehensive_report(results, graph, "gc_70_9", algorithm_config)
        
    except Exception as e:
        print(f"❌ Hata: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
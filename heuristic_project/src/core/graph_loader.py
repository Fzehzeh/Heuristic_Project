"""
Graf yükleme ve işleme modülü - DÜZELTİLMİŞ VERSİYON
"""

import os
from collections import defaultdict
from typing import Dict, List, Tuple
import networkx as nx

class GraphLoader:  # Büyük harfle düzeltildi
    """Graf dosyalarını yükleme ve işleme sınıfı"""
    
    def __init__(self):
        self.graph = None
        self.n_vertices = 0
        self.n_edges = 0
        self.filename = ""
    
    def load_dimacs_format(self, filename: str) -> Dict[int, List[int]]:
        """
        DIMACS formatındaki graf dosyasını yükle
        
        Standart DIMACS format:
        c comment lines
        p edge n_vertices n_edges
        e u v (edges)
        
        Simplified format:
        n_vertices n_edges
        u v
        """
        if not os.path.exists(filename):
            raise FileNotFoundError(f"Graf dosyası bulunamadı: {filename}")
        
        self.filename = filename
        graph = defaultdict(list)
        
        try:
            with open(filename, 'r') as f:
                lines = [line.strip() for line in f.readlines() if line.strip()]
            
            # DIMACS formatını algıla
            is_standard_dimacs = any(line.startswith('p edge') for line in lines)
            
            if is_standard_dimacs:
                return self._load_standard_dimacs(lines, graph)
            else:
                return self._load_simplified_format(lines, graph)
                
        except Exception as e:
            raise RuntimeError(f"Graf yüklenirken hata: {e}")
    
    def _load_standard_dimacs(self, lines: List[str], graph: defaultdict) -> Dict[int, List[int]]:
        """Standart DIMACS formatını yükle"""
        vertices_found = False
        
        for line in lines:
            if line.startswith('c'):  # Comment
                continue
            elif line.startswith('p edge'):  # Problem line
                parts = line.split()
                self.n_vertices = int(parts[2])
                self.n_edges = int(parts[3])
                vertices_found = True
            elif line.startswith('e'):  # Edge
                if not vertices_found:
                    raise RuntimeError("Problem satırı bulunamadı")
                parts = line.split()
                u, v = int(parts[1]) - 1, int(parts[2]) - 1  # 0-indexed
                graph[u].append(v)
                graph[v].append(u)
        
        self.graph = dict(graph)
        edge_count = sum(len(adj) for adj in self.graph.values()) // 2
        
        print(f"✅ DIMACS graf yüklendi: {self.filename}")
        print(f"   📊 {self.n_vertices} düğüm, {edge_count} kenar")
        print(f"   🔗 Ortalama derece: {2*edge_count/self.n_vertices:.2f}")
        
        return self.graph
    
    def _load_simplified_format(self, lines: List[str], graph: defaultdict) -> Dict[int, List[int]]:
        """Basitleştirilmiş formatı yükle"""
        # İlk satır: düğüm ve kenar sayısı
        first_line = lines[0].split()
        self.n_vertices = int(first_line[0])
        self.n_edges = int(first_line[1])
        
        # Kenarları oku
        edge_count = 0
        for i in range(1, len(lines)):
            line = lines[i]
            if line and not line.startswith('#'):  # Yorum satırlarını atla
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        u, v = int(parts[0]), int(parts[1])
                        graph[u].append(v)
                        graph[v].append(u)
                        edge_count += 1
                    except ValueError:
                        continue  # Geçersiz satırları atla
        
        self.graph = dict(graph)
        
        print(f"✅ Graf yüklendi: {self.filename}")
        print(f"   📊 {self.n_vertices} düğüm, {edge_count} kenar")
        if self.n_vertices > 0:
            print(f"   🔗 Ortalama derece: {2*edge_count/self.n_vertices:.2f}")
        
        return self.graph
    
    def get_graph_stats(self) -> Dict:
        """Graf istatistikleri"""
        if not self.graph:
            return {}
        
        degrees = [len(self.graph.get(v, [])) for v in range(self.n_vertices)]
        actual_vertices = len(self.graph)
        actual_edges = sum(len(adj) for adj in self.graph.values()) // 2
        
        return {
            'vertices': actual_vertices,
            'edges': actual_edges,
            'declared_vertices': self.n_vertices,
            'declared_edges': self.n_edges,
            'min_degree': min(degrees) if degrees else 0,
            'max_degree': max(degrees) if degrees else 0,
            'avg_degree': sum(degrees) / len(degrees) if degrees else 0,
            'density': 2 * actual_edges / (actual_vertices * (actual_vertices - 1)) if actual_vertices > 1 else 0
        }
    
    def create_networkx_graph(self) -> nx.Graph:
        """NetworkX graf objesi oluştur"""
        if not self.graph:
            raise ValueError("Graf yüklenmemiş")
        
        G = nx.Graph()
        G.add_nodes_from(range(self.n_vertices))
        
        edges = []
        for vertex in self.graph:
            for neighbor in self.graph[vertex]:
                if vertex < neighbor:  # Tekrarları önle
                    edges.append((vertex, neighbor))
        
        G.add_edges_from(edges)
        return G
    
    def validate_graph(self) -> bool:
        """Graf geçerliliği kontrolü"""
        if not self.graph:
            return False
        
        # Kenar sayısı kontrolü
        edge_count = sum(len(adj_list) for adj_list in self.graph.values()) // 2
        
        # Simetri kontrolü
        for u in self.graph:
            for v in self.graph[u]:
                if u not in self.graph.get(v, []):
                    print(f"⚠️ Simetri hatası: ({u}, {v})")
                    return False
        
        print(f"✅ Graf geçerli: {edge_count} kenar")
        return True
    
    def save_graph(self, filename: str, format_type: str = 'simplified'):
        """Grafı dosyaya kaydet"""
        if not self.graph:
            raise ValueError("Kaydedilecek graf yok")
        
        with open(filename, 'w') as f:
            if format_type == 'dimacs':
                f.write(f"c Graph exported from GraphLoader\n")
                f.write(f"p edge {self.n_vertices} {self.n_edges}\n")
                for u in self.graph:
                    for v in self.graph[u]:
                        if u < v:  # Tekrarları önle
                            f.write(f"e {u+1} {v+1}\n")  # 1-indexed
            else:  # simplified
                edges = [(u, v) for u in self.graph for v in self.graph[u] if u < v]
                f.write(f"{self.n_vertices} {len(edges)}\n")
                for u, v in edges:
                    f.write(f"{u} {v}\n")
        
        print(f"📁 Graf kaydedildi: {filename}")

class GraphGenerator:
    """Test grafları oluşturma sınıfı"""
    
    @staticmethod
    def create_complete_graph(n: int) -> Dict[int, List[int]]:
        """Tam graf oluştur (K_n)"""
        graph = {}
        for i in range(n):
            graph[i] = [j for j in range(n) if j != i]
        return graph
    
    @staticmethod
    def create_cycle_graph(n: int) -> Dict[int, List[int]]:
        """Çember graf oluştur (C_n)"""
        graph = {}
        for i in range(n):
            graph[i] = [(i-1) % n, (i+1) % n]
        return graph
    
    @staticmethod
    def create_path_graph(n: int) -> Dict[int, List[int]]:
        """Yol graf oluştur (P_n)"""
        graph = {}
        for i in range(n):
            neighbors = []
            if i > 0:
                neighbors.append(i-1)
            if i < n-1:
                neighbors.append(i+1)
            graph[i] = neighbors
        return graph
    
    @staticmethod
    def create_wheel_graph(n: int) -> Dict[int, List[int]]:
        """Tekerlek graf oluştur (W_n)"""
        if n < 4:
            raise ValueError("Wheel graph n >= 4 olmalı")
        
        graph = {}
        # Merkez düğüm (0) tüm diğerlerine bağlı
        graph[0] = list(range(1, n))
        
        # Dış çember
        for i in range(1, n):
            neighbors = [0]  # Merkeze bağlı
            # Çember bağlantıları
            if i == 1:
                neighbors.extend([n-1, 2])
            elif i == n-1:
                neighbors.extend([n-2, 1])
            else:
                neighbors.extend([i-1, i+1])
            graph[i] = neighbors
        
        return graph
    
    @staticmethod
    def create_random_graph(n: int, edge_probability: float = 0.3, seed: int = None) -> Dict[int, List[int]]:
        """Rastgele graf oluştur"""
        import random
        if seed is not None:
            random.seed(seed)
        
        graph = defaultdict(list)
        
        for i in range(n):
            for j in range(i+1, n):
                if random.random() < edge_probability:
                    graph[i].append(j)
                    graph[j].append(i)
        
        return dict(graph)
    
    @staticmethod
    def create_bipartite_graph(n1: int, n2: int, edge_probability: float = 0.5) -> Dict[int, List[int]]:
        """İki parçalı graf oluştur"""
        import random
        graph = defaultdict(list)
        
        # İlk partition: 0 to n1-1
        # İkinci partition: n1 to n1+n2-1
        
        for i in range(n1):
            for j in range(n1, n1 + n2):
                if random.random() < edge_probability:
                    graph[i].append(j)
                    graph[j].append(i)
        
        return dict(graph)
    
    @staticmethod
    def save_graph_to_file(graph: Dict[int, List[int]], filename: str, format_type: str = 'simplified'):
        """Grafı dosyaya kaydet"""
        n_vertices = max(graph.keys()) + 1 if graph else 0
        edges = []
        
        for u in graph:
            for v in graph[u]:
                if u < v:
                    edges.append((u, v))
        
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        
        with open(filename, 'w') as f:
            if format_type == 'dimacs':
                f.write(f"c Generated graph\n")
                f.write(f"p edge {n_vertices} {len(edges)}\n")
                for u, v in edges:
                    f.write(f"e {u+1} {v+1}\n")  # 1-indexed
            else:  # simplified
                f.write(f"{n_vertices} {len(edges)}\n")
                for u, v in edges:
                    f.write(f"{u} {v}\n")
        
        print(f"📁 Graf kaydedildi: {filename}")

# Test ve örnek graf oluşturma fonksiyonları
def create_sample_graphs():
    """Örnek graf dosyaları oluştur"""
    print("📁 Örnek graf dosyaları oluşturuluyor...")
    
    # Dizinleri oluştur
    os.makedirs('data/graphs', exist_ok=True)
    
    # Küçük test grafları
    test_graphs = {
        'triangle': GraphGenerator.create_complete_graph(3),
        'square': GraphGenerator.create_cycle_graph(4),
        'pentagon': GraphGenerator.create_cycle_graph(5),
        'complete_5': GraphGenerator.create_complete_graph(5),
        'wheel_6': GraphGenerator.create_wheel_graph(6),
        'path_10': GraphGenerator.create_path_graph(10),
        'random_20': GraphGenerator.create_random_graph(20, 0.3, seed=42),
        'bipartite_6_4': GraphGenerator.create_bipartite_graph(6, 4, 0.6)
    }
    
    for name, graph in test_graphs.items():
        filename = f'data/graphs/test_{name}.txt'
        GraphGenerator.save_graph_to_file(graph, filename)
        print(f"  ✅ {name}: {filename}")
    
    print("✅ Örnek graflar oluşturuldu!")

def main():
    """Test fonksiyonu"""
    print("🧪 GraphLoader Test")
    print("=" * 40)
    
    # Örnek grafları oluştur
    create_sample_graphs()
    
    # Test dosyasını yükle
    try:
        loader = GraphLoader()
        graph = loader.load_dimacs_format('data/graphs/test_complete_5.txt')
        
        print(f"\n📊 Graf İstatistikleri:")
        stats = loader.get_graph_stats()
        for key, value in stats.items():
            print(f"   {key}: {value}")
        
        # Doğrulama
        if loader.validate_graph():
            print("✅ Graf doğrulama başarılı!")
        else:
            print("❌ Graf doğrulama başarısız!")
            
    except Exception as e:
        print(f"❌ Test hatası: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
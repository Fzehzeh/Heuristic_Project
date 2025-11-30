"""
Graf Loader Test Dosyası
src/tests/test_loader.py
"""

import unittest
import sys
import os
import tempfile

# Proje kök dizinini ekle
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from src.core.graph_loader import GraphLoader, GraphGenerator

class TestGraphLoader(unittest.TestCase):
    """Graf Loader test sınıfı"""
    
    def setUp(self):
        """Test setup"""
        self.loader = GraphLoader()
        self.temp_files = []
    
    def tearDown(self):
        """Test cleanup"""
        # Geçici dosyaları temizle
        for temp_file in self.temp_files:
            if os.path.exists(temp_file):
                os.unlink(temp_file)
    
    def create_temp_graph_file(self, content: str) -> str:
        """Geçici graf dosyası oluştur"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write(content)
            temp_file = f.name
        
        self.temp_files.append(temp_file)
        return temp_file
    
    def test_load_simple_graph(self):
        """Basit graf yükleme testi"""
        # Üçgen graf
        content = "3 3\n0 1\n1 2\n2 0\n"
        temp_file = self.create_temp_graph_file(content)
        
        graph = self.loader.load_dimacs_format(temp_file)
        
        # Graf yapısını kontrol et
        self.assertEqual(self.loader.n_vertices, 3)
        self.assertEqual(self.loader.n_edges, 3)
        
        # Komşuluk listelerini kontrol et
        self.assertIn(0, graph)
        self.assertIn(1, graph)
        self.assertIn(2, graph)
        
        self.assertIn(1, graph[0])
        self.assertIn(2, graph[0])
        self.assertIn(0, graph[1])
        self.assertIn(2, graph[1])
        self.assertIn(0, graph[2])
        self.assertIn(1, graph[2])
    
    def test_load_empty_graph(self):
        """Boş graf yükleme testi"""
        content = "2 0\n"
        temp_file = self.create_temp_graph_file(content)
        
        graph = self.loader.load_dimacs_format(temp_file)
        
        self.assertEqual(self.loader.n_vertices, 2)
        self.assertEqual(self.loader.n_edges, 0)
        self.assertEqual(len(graph), 0)  # Hiç kenar yok
    
    def test_load_single_vertex(self):
        """Tek düğümlü graf testi"""
        content = "1 0\n"
        temp_file = self.create_temp_graph_file(content)
        
        graph = self.loader.load_dimacs_format(temp_file)
        
        self.assertEqual(self.loader.n_vertices, 1)
        self.assertEqual(self.loader.n_edges, 0)
    
    def test_load_complete_graph(self):
        """Tam graf yükleme testi"""
        # K4 (4-clique)
        content = "4 6\n0 1\n0 2\n0 3\n1 2\n1 3\n2 3\n"
        temp_file = self.create_temp_graph_file(content)
        
        graph = self.loader.load_dimacs_format(temp_file)
        
        self.assertEqual(self.loader.n_vertices, 4)
        self.assertEqual(self.loader.n_edges, 6)
        
        # Her düğüm diğer 3 düğümle bağlı olmalı
        for vertex in range(4):
            self.assertEqual(len(graph[vertex]), 3)
            for other in range(4):
                if vertex != other:
                    self.assertIn(other, graph[vertex])
    
    def test_load_with_extra_whitespace(self):
        """Fazla boşluklar ile graf yükleme"""
        content = "  3   3  \n 0  1 \n  1   2\n2    0   \n"
        temp_file = self.create_temp_graph_file(content)
        
        graph = self.loader.load_dimacs_format(temp_file)
        
        self.assertEqual(self.loader.n_vertices, 3)
        self.assertEqual(self.loader.n_edges, 3)
    
    def test_load_with_comments(self):
        """Yorum satırları ile graf yükleme"""
        content = "3 3\n0 1\n1 2\n2 0\n# Bu bir yorum\n"
        temp_file = self.create_temp_graph_file(content)
        
        graph = self.loader.load_dimacs_format(temp_file)
        
        self.assertEqual(self.loader.n_vertices, 3)
        self.assertEqual(self.loader.n_edges, 3)
    
    def test_validate_graph(self):
        """Graf doğrulama testi"""
        # Geçerli graf
        content = "3 3\n0 1\n1 2\n2 0\n"
        temp_file = self.create_temp_graph_file(content)
        
        graph = self.loader.load_dimacs_format(temp_file)
        self.assertTrue(self.loader.validate_graph())
    
    def test_get_graph_stats(self):
        """Graf istatistikleri testi"""
        content = "4 4\n0 1\n1 2\n2 3\n3 0\n"  # Kare graf
        temp_file = self.create_temp_graph_file(content)
        
        graph = self.loader.load_dimacs_format(temp_file)
        stats = self.loader.get_graph_stats()
        
        self.assertEqual(stats['vertices'], 4)
        self.assertEqual(stats['edges'], 4)
        self.assertEqual(stats['min_degree'], 2)
        self.assertEqual(stats['max_degree'], 2)
        self.assertEqual(stats['avg_degree'], 2.0)
        
        # Yoğunluk = 2*edges / (vertices * (vertices-1))
        expected_density = 2 * 4 / (4 * 3)
        self.assertAlmostEqual(stats['density'], expected_density, places=3)
    
    def test_create_networkx_graph(self):
        """NetworkX graf oluşturma testi"""
        content = "3 3\n0 1\n1 2\n2 0\n"
        temp_file = self.create_temp_graph_file(content)
        
        graph = self.loader.load_dimacs_format(temp_file)
        nx_graph = self.loader.create_networkx_graph()
        
        # NetworkX modülü yüklü mü kontrol et
        try:
            import networkx as nx
            
            self.assertEqual(nx_graph.number_of_nodes(), 3)
            self.assertEqual(nx_graph.number_of_edges(), 3)
            
            # Kenarları kontrol et
            self.assertTrue(nx_graph.has_edge(0, 1))
            self.assertTrue(nx_graph.has_edge(1, 2))
            self.assertTrue(nx_graph.has_edge(2, 0))
            
        except ImportError:
            self.skipTest("NetworkX yüklenmemiş")
    
    def test_file_not_found(self):
        """Dosya bulunamadı hatası testi"""
        with self.assertRaises(FileNotFoundError):
            self.loader.load_dimacs_format("nonexistent_file.txt")
    
    def test_invalid_format(self):
        """Geçersiz format testi"""
        # Geçersiz içerik
        content = "invalid content\n"
        temp_file = self.create_temp_graph_file(content)
        
        with self.assertRaises(RuntimeError):
            self.loader.load_dimacs_format(temp_file)
    
    def test_invalid_edge_format(self):
        """Geçersiz kenar formatı testi"""
        content = "2 1\ninvalid edge\n"
        temp_file = self.create_temp_graph_file(content)
        
        with self.assertRaises(RuntimeError):
            self.loader.load_dimacs_format(temp_file)

class TestGraphGenerator(unittest.TestCase):
    """Graf Generator test sınıfı"""
    
    def test_create_complete_graph(self):
        """Tam graf oluşturma testi"""
        # K5 oluştur
        graph = GraphGenerator.create_complete_graph(5)
        
        # 5 düğüm olmalı
        self.assertEqual(len(graph), 5)
        
        # Her düğüm diğer 4 düğümle bağlı olmalı
        for vertex in range(5):
            self.assertIn(vertex, graph)
            self.assertEqual(len(graph[vertex]), 4)
            
            for other in range(5):
                if vertex != other:
                    self.assertIn(other, graph[vertex])
    
    def test_create_complete_graph_edge_cases(self):
        """Tam graf sınır durumları"""
        # K1 (tek düğüm)
        graph1 = GraphGenerator.create_complete_graph(1)
        self.assertEqual(len(graph1), 1)
        self.assertEqual(len(graph1[0]), 0)
        
        # K2 (iki düğüm)
        graph2 = GraphGenerator.create_complete_graph(2)
        self.assertEqual(len(graph2), 2)
        self.assertEqual(len(graph2[0]), 1)
        self.assertEqual(len(graph2[1]), 1)
        self.assertIn(1, graph2[0])
        self.assertIn(0, graph2[1])
    
    def test_create_cycle_graph(self):
        """Çember graf oluşturma testi"""
        # C6 oluştur
        graph = GraphGenerator.create_cycle_graph(6)
        
        # 6 düğüm olmalı
        self.assertEqual(len(graph), 6)
        
        # Her düğüm tam 2 komşuya sahip olmalı
        for vertex in range(6):
            self.assertEqual(len(graph[vertex]), 2)
        
        # Çember yapısını kontrol et
        for vertex in range(6):
            prev_vertex = (vertex - 1) % 6
            next_vertex = (vertex + 1) % 6
            
            self.assertIn(prev_vertex, graph[vertex])
            self.assertIn(next_vertex, graph[vertex])
    
    def test_create_cycle_graph_edge_cases(self):
        """Çember graf sınır durumları"""
        # C3 (üçgen)
        graph3 = GraphGenerator.create_cycle_graph(3)
        self.assertEqual(len(graph3), 3)
        for vertex in range(3):
            self.assertEqual(len(graph3[vertex]), 2)
        
        # C4 (kare)
        graph4 = GraphGenerator.create_cycle_graph(4)
        self.assertEqual(len(graph4), 4)
        for vertex in range(4):
            self.assertEqual(len(graph4[vertex]), 2)
    
    def test_create_random_graph(self):
        """Rastgele graf oluşturma testi"""
        # 10 düğümlü, %30 kenar olasılığı
        graph = GraphGenerator.create_random_graph(10, edge_probability=0.3)
        
        # 10 düğüm olması garanti değil (bazı düğümler izole olabilir)
        # En fazla 10 düğüm olmalı
        self.assertLessEqual(len(graph), 10)
        
        # Simetri kontrolü
        for vertex in graph:
            for neighbor in graph[vertex]:
                self.assertIn(vertex, graph[neighbor])
    
    def test_create_random_graph_extreme_probabilities(self):
        """Extreme olasılıklarla rastgele graf"""
        # %0 kenar olasılığı (boş graf)
        empty_graph = GraphGenerator.create_random_graph(5, edge_probability=0.0)
        self.assertEqual(len(empty_graph), 0)  # Hiç kenar yok
        
        # %100 kenar olasılığı (tam graf)
        complete_graph = GraphGenerator.create_random_graph(4, edge_probability=1.0)
        
        # Tam graf olmalı
        for vertex in range(4):
            if vertex in complete_graph:
                for other in range(4):
                    if vertex != other:
                        self.assertIn(other, complete_graph[vertex])
    
    def test_save_and_load_graph(self):
        """Graf kaydetme ve yükleme testi"""
        # Test grafu oluştur
        original_graph = GraphGenerator.create_complete_graph(4)
        
        # Geçici dosyaya kaydet
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            temp_file = f.name
        
        try:
            GraphGenerator.save_graph_to_file(original_graph, temp_file)
            
            # Dosyayı tekrar yükle
            loader = GraphLoader()
            loaded_graph = loader.load_dimacs_format(temp_file)
            
            # Graflar aynı olmalı
            self.assertEqual(len(original_graph), len(loaded_graph))
            
            for vertex in original_graph:
                self.assertIn(vertex, loaded_graph)
                self.assertEqual(set(original_graph[vertex]), set(loaded_graph[vertex]))
                
        finally:
            # Temizlik
            if os.path.exists(temp_file):
                os.unlink(temp_file)

def run_loader_performance_tests():
    """Loader performans testleri"""
    print("\n🚀 LOADER PERFORMANS TESTLERİ")
    print("=" * 40)
    
    import time
    
    # Büyük graf oluştur ve kaydet
    print("📊 Büyük graf oluşturma testi...")
    
    start_time = time.time()
    large_graph = GraphGenerator.create_random_graph(1000, edge_probability=0.01)
    creation_time = time.time() - start_time
    
    print(f"   1000 düğümlü graf oluşturma: {creation_time:.3f}s")
    
    # Geçici dosyaya kaydet
    with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
        temp_file = f.name
    
    try:
        start_time = time.time()
        GraphGenerator.save_graph_to_file(large_graph, temp_file)
        save_time = time.time() - start_time
        print(f"   Graf kaydetme: {save_time:.3f}s")
        
        # Dosyayı yükle
        start_time = time.time()
        loader = GraphLoader()
        loaded_graph = loader.load_dimacs_format(temp_file)
        load_time = time.time() - start_time
        print(f"   Graf yükleme: {load_time:.3f}s")
        
        # İstatistik hesaplama
        start_time = time.time()
        stats = loader.get_graph_stats()
        stats_time = time.time() - start_time
        print(f"   İstatistik hesaplama: {stats_time:.3f}s")
        
    finally:
        if os.path.exists(temp_file):
            os.unlink(temp_file)

def run_all_loader_tests():
    """Tüm loader testlerini çalıştır"""
    print("🧪 GRAF LOADER TESTLERİ")
    print("=" * 50)
    
    # Unit testleri çalıştır
    print("\n🔬 Unit Testleri...")
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Test sınıflarını ekle
    suite.addTests(loader.loadTestsFromTestCase(TestGraphLoader))
    suite.addTests(loader.loadTestsFromTestCase(TestGraphGenerator))
    
    # Test runner
    runner = unittest.TextTestRunner(verbosity=1)
    test_result = runner.run(suite)
    
    # Performans testleri
    try:
        run_loader_performance_tests()
        print("✅ Performans testleri tamamlandı")
    except Exception as e:
        print(f"❌ Performans testi hatası: {e}")
    
    # Sonuç özeti
    print(f"\n📊 LOADER TEST ÖZETİ")
    print(f"=" * 30)
    print(f"Toplam test: {test_result.testsRun}")
    print(f"Başarısız: {len(test_result.failures)}")
    print(f"Hata: {len(test_result.errors)}")
    
    success_rate = ((test_result.testsRun - len(test_result.failures) - len(test_result.errors)) 
                   / test_result.testsRun * 100) if test_result.testsRun > 0 else 0
    
    print(f"🎯 Başarı oranı: {success_rate:.1f}%")
    
    if success_rate >= 95:
        print("🎉 Mükemmel! Graf loader çalışıyor!")
    elif success_rate >= 80:
        print("👍 İyi! Graf loader genel olarak çalışıyor!")
    else:
        print("⚠️ Graf loader'da sorunlar var!")
    
    return test_result

if __name__ == "__main__":
    run_all_loader_tests()
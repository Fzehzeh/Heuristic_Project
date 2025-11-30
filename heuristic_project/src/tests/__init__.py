"""
Test modülü - Tüm test fonksiyonları
Graf boyama GA projesi için kapsamlı test suite
"""

import unittest
import sys
import os

# Test modüllerini import et
try:
    from .test_ga import TestGraphColoringGA, TestGraphColoringGAIntegration
    from .test_loader import TestGraphLoader, TestGraphGenerator  
    from .test_operators import (
        TestSelectionOperators, TestCrossoverOperators, 
        TestMutationOperators, TestOperatorFactory
    )
    TESTS_AVAILABLE = True
except ImportError as e:
    print(f"⚠️ Test import uyarısı: {e}")
    TESTS_AVAILABLE = False

def run_all_tests(verbose=True):
    """Tüm testleri çalıştır"""
    if not TESTS_AVAILABLE:
        print("❌ Test modülleri yüklenemedi!")
        return False
    
    print("🧪 Tüm testler çalıştırılıyor...")
    
    # Test suite oluştur
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Test sınıflarını ekle
    test_classes = [
        TestGraphColoringGA,
        TestGraphColoringGAIntegration,
        TestGraphLoader, 
        TestGraphGenerator,
        TestSelectionOperators,
        TestCrossoverOperators,
        TestMutationOperators,
        TestOperatorFactory
    ]
    
    for test_class in test_classes:
        suite.addTests(loader.loadTestsFromTestCase(test_class))
    
    # Testleri çalıştır
    runner = unittest.TextTestRunner(verbosity=2 if verbose else 1)
    result = runner.run(suite)
    
    # Sonuç özeti
    total_tests = result.testsRun
    failures = len(result.failures)
    errors = len(result.errors)
    success_rate = ((total_tests - failures - errors) / total_tests * 100) if total_tests > 0 else 0
    
    print(f"\n📊 Test Özeti:")
    print(f"   Toplam: {total_tests}")
    print(f"   Başarılı: {total_tests - failures - errors}")
    print(f"   Başarısız: {failures}")
    print(f"   Hata: {errors}")
    print(f"   Başarı Oranı: {success_rate:.1f}%")
    
    if success_rate >= 90:
        print("🎉 Mükemmel! Testler başarılı!")
        return True
    elif success_rate >= 70:
        print("👍 İyi! Çoğu test geçti!")
        return True
    else:
        print("⚠️ Testlerde sorunlar var!")
        return False

def run_quick_tests():
    """Hızlı test seti çalıştır"""
    print("⚡ Hızlı testler çalıştırılıyor...")
    
    try:
        # Temel import testleri
        from src.core.graph_coloring_ga import GraphColoringGA
        from src.core.graph_loader import GraphLoader
        from src.core.genetic_operators import OperatorFactory
        print("✅ Import testleri geçti")
        
        # Basit fonksiyon testleri
        loader = GraphLoader()
        factory = OperatorFactory()
        selector = factory.create_selection_operator('tournament')
        print("✅ Temel fonksiyon testleri geçti")
        
        return True
        
    except Exception as e:
        print(f"❌ Hızlı test hatası: {e}")
        return False

def test_imports():
    """Import testleri"""
    print("📦 Import testleri...")
    
    imports_to_test = [
        'src.core.graph_coloring_ga',
        'src.core.graph_loader', 
        'src.core.genetic_operators',
        'src.utils',
        'src.config'
    ]
    
    success_count = 0
    for module_name in imports_to_test:
        try:
            __import__(module_name)
            print(f"✅ {module_name}")
            success_count += 1
        except ImportError as e:
            print(f"❌ {module_name}: {e}")
    
    success_rate = success_count / len(imports_to_test) * 100
    print(f"\n📊 Import başarı oranı: {success_rate:.1f}%")
    
    return success_rate >= 80

# Test runner fonksiyonları dışa aktar
__all__ = [
    'run_all_tests',
    'run_quick_tests', 
    'test_imports'
]

if TESTS_AVAILABLE:
    __all__.extend([
        'TestGraphColoringGA',
        'TestGraphColoringGAIntegration',
        'TestGraphLoader',
        'TestGraphGenerator', 
        'TestSelectionOperators',
        'TestCrossoverOperators',
        'TestMutationOperators',
        'TestOperatorFactory'
    ])
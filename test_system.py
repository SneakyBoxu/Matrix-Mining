"""
System Testing Script
Validates all components of the matrix mining system
"""

import numpy as np
import pandas as pd
import os
import sys

def test_imports():
    """Test that all required libraries are available"""
    print("Testing imports...")
    try:
        import pandas
        import numpy
        import sklearn
        import matplotlib
        import seaborn
        import scipy
        print("✓ All required libraries imported successfully")
        return True
    except ImportError as e:
        print(f"✗ Import error: {e}")
        print("Please run: pip install -r requirements.txt")
        return False

def test_data_generation():
    """Test dataset generation"""
    print("\nTesting data generation...")
    try:
        from data_generator import AcademicDataGenerator
        
        generator = AcademicDataGenerator(n_students=15, n_courses=10000, sparsity=0.95)
        course_df, student_df, ratings_matrix = generator.generate_dataset()
        
        # Validate dimensions
        assert ratings_matrix.shape[0] >= 15, "Not enough students"
        assert ratings_matrix.shape[1] >= 10000, "Not enough courses"
        assert len(student_df) == ratings_matrix.shape[0], "Student count mismatch"
        assert len(course_df) == ratings_matrix.shape[1], "Course count mismatch"
        
        # Validate data quality
        assert np.all(ratings_matrix >= 0), "Negative ratings found"
        assert np.all(ratings_matrix <= 5), "Ratings exceed maximum"
        assert np.count_nonzero(ratings_matrix) > 0, "No ratings generated"
        
        print(f"✓ Dataset generated: {ratings_matrix.shape[0]} × {ratings_matrix.shape[1]}")
        print(f"  Total ratings: {np.count_nonzero(ratings_matrix)}")
        print(f"  Sparsity: {(1 - np.count_nonzero(ratings_matrix)/ratings_matrix.size)*100:.2f}%")
        
        return True, (course_df, student_df, ratings_matrix)
    except Exception as e:
        print(f"✗ Data generation failed: {e}")
        return False, None

def test_svd_analysis(data):
    """Test SVD analysis"""
    print("\nTesting SVD analysis...")
    try:
        from matrix_mining import MatrixMiner
        
        course_df, student_df, ratings_matrix = data
        miner = MatrixMiner(ratings_matrix, course_df, student_df)
        
        # Test with different component counts
        for n_components in [5, 10, 20]:
            results = miner.apply_svd(n_components=n_components)
            
            # Validate results
            assert 'explained_variance_ratio' in results, "Missing variance ratio"
            assert 'rmse' in results, "Missing RMSE"
            assert 'student_factors' in results, "Missing student factors"
            assert 'course_factors' in results, "Missing course factors"
            
            assert results['student_factors'].shape == (ratings_matrix.shape[0], n_components)
            assert results['course_factors'].shape == (ratings_matrix.shape[1], n_components)
            assert 0 <= results['total_variance_explained'] <= 1
            assert results['rmse'] >= 0
            
            print(f"✓ SVD ({n_components} components): Variance={results['total_variance_explained']*100:.2f}%, RMSE={results['rmse']:.4f}")
        
        return True, miner
    except Exception as e:
        print(f"✗ SVD analysis failed: {e}")
        import traceback
        traceback.print_exc()
        return False, None

def test_nmf_analysis(data):
    """Test NMF analysis"""
    print("\nTesting NMF analysis...")
    try:
        from matrix_mining import MatrixMiner
        
        course_df, student_df, ratings_matrix = data
        miner = MatrixMiner(ratings_matrix, course_df, student_df)
        
        # Test with different component counts
        for n_components in [5, 10]:
            results = miner.apply_nmf(n_components=n_components)
            
            # Validate results
            assert 'reconstruction_error' in results, "Missing reconstruction error"
            assert 'rmse' in results, "Missing RMSE"
            assert 'student_factors' in results, "Missing student factors"
            assert 'course_factors' in results, "Missing course factors"
            
            assert results['student_factors'].shape == (ratings_matrix.shape[0], n_components)
            assert results['course_factors'].shape == (ratings_matrix.shape[1], n_components)
            assert np.all(results['student_factors'] >= 0), "Negative student factors"
            assert np.all(results['course_factors'] >= 0), "Negative course factors"
            assert results['rmse'] >= 0
            
            print(f"✓ NMF ({n_components} components): RMSE={results['rmse']:.4f}, Iterations={results['n_iter']}")
        
        return True, miner
    except Exception as e:
        print(f"✗ NMF analysis failed: {e}")
        import traceback
        traceback.print_exc()
        return False, None

def test_pca_analysis(data):
    """Test PCA analysis"""
    print("\nTesting PCA analysis...")
    try:
        from matrix_mining import MatrixMiner
        
        course_df, student_df, ratings_matrix = data
        miner = MatrixMiner(ratings_matrix, course_df, student_df)
        
        # Test with different component counts
        for n_components in [5, 10]:
            results = miner.apply_pca(n_components=n_components)
            
            # Validate results
            assert 'explained_variance_ratio' in results, "Missing variance ratio"
            assert 'transformed_data' in results, "Missing transformed data"
            
            assert results['transformed_data'].shape == (ratings_matrix.shape[0], n_components)
            assert 0 <= results['total_variance_explained'] <= 1
            
            print(f"✓ PCA ({n_components} components): Variance={results['total_variance_explained']*100:.2f}%")
        
        return True
    except Exception as e:
        print(f"✗ PCA analysis failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_recommendations(miner, data):
    """Test recommendation generation"""
    print("\nTesting recommendations...")
    try:
        course_df, student_df, ratings_matrix = data
        
        # Run SVD first
        miner.apply_svd(n_components=10)
        miner.apply_nmf(n_components=10)
        
        # Test SVD recommendations
        for student_idx in range(min(3, len(student_df))):
            recommendations = miner.recommend_courses_svd(student_idx, n_recommendations=10)
            
            assert len(recommendations) == 10, "Wrong number of recommendations"
            assert 'course_id' in recommendations.columns, "Missing course_id"
            assert 'predicted_rating' in recommendations.columns, "Missing predicted_rating"
            
            print(f"✓ SVD recommendations for student {student_idx}: {len(recommendations)} courses")
        
        # Test NMF recommendations
        for student_idx in range(min(3, len(student_df))):
            recommendations = miner.recommend_courses_nmf(student_idx, n_recommendations=10)
            
            assert len(recommendations) == 10, "Wrong number of recommendations"
            assert 'course_id' in recommendations.columns, "Missing course_id"
            assert 'predicted_rating' in recommendations.columns, "Missing predicted_rating"
            
            print(f"✓ NMF recommendations for student {student_idx}: {len(recommendations)} courses")
        
        return True
    except Exception as e:
        print(f"✗ Recommendation generation failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_file_structure():
    """Test that all required files exist"""
    print("\nTesting file structure...")
    required_files = [
        'main.py',
        'cli_demo.py',
        'matrix_mining.py',
        'data_generator.py',
        'requirements.txt',
        'README.md',
        'USER_MANUAL.md',
        'PROJECT_REPORT.md'
    ]
    
    all_exist = True
    for file in required_files:
        if os.path.exists(file):
            print(f"✓ {file} exists")
        else:
            print(f"✗ {file} missing")
            all_exist = False
    
    return all_exist

def test_data_files():
    """Test that data files are generated correctly"""
    print("\nTesting data files...")
    
    if not os.path.exists('data'):
        print("✗ data/ directory not found")
        return False
    
    required_files = [
        'data/students.csv',
        'data/courses.csv',
        'data/ratings.csv',
        'data/ratings_matrix.npy',
        'data/DATA_DICTIONARY.md'
    ]
    
    all_exist = True
    for file in required_files:
        if os.path.exists(file):
            print(f"✓ {file} exists")
        else:
            print(f"✗ {file} missing")
            all_exist = False
    
    return all_exist

def run_all_tests():
    """Run all tests"""
    print("="*80)
    print("MATRIX MINING SYSTEM - COMPREHENSIVE TEST SUITE")
    print("="*80)
    
    results = {}
    
    # Test 1: Imports
    results['imports'] = test_imports()
    if not results['imports']:
        print("\n✗ Cannot proceed without required libraries")
        return False
    
    # Test 2: File structure
    results['file_structure'] = test_file_structure()
    
    # Test 3: Data generation
    success, data = test_data_generation()
    results['data_generation'] = success
    if not success:
        print("\n✗ Cannot proceed without data")
        return False
    
    # Test 4: Data files
    results['data_files'] = test_data_files()
    
    # Test 5: SVD analysis
    success, miner = test_svd_analysis(data)
    results['svd'] = success
    
    # Test 6: NMF analysis
    success, _ = test_nmf_analysis(data)
    results['nmf'] = success
    
    # Test 7: PCA analysis
    results['pca'] = test_pca_analysis(data)
    
    # Test 8: Recommendations
    if miner:
        results['recommendations'] = test_recommendations(miner, data)
    else:
        results['recommendations'] = False
    
    # Summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    
    total_tests = len(results)
    passed_tests = sum(results.values())
    
    for test_name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: {test_name}")
    
    print(f"\n{passed_tests}/{total_tests} tests passed")
    
    if passed_tests == total_tests:
        print("\n✓ ALL TESTS PASSED - System is ready for use!")
        return True
    else:
        print(f"\n✗ {total_tests - passed_tests} test(s) failed - Please review errors above")
        return False

if __name__ == '__main__':
    success = run_all_tests()
    sys.exit(0 if success else 1)

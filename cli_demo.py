"""
Command-Line Interface Demo
Alternative to GUI for automated analysis and batch processing
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import argparse
from data_generator import AcademicDataGenerator
from matrix_mining import MatrixMiner

class CLIDemo:
    def __init__(self):
        self.course_df = None
        self.student_df = None
        self.ratings_matrix = None
        self.miner = None
        
    def load_or_generate_data(self, force_regenerate=False):
        """Load existing data or generate new dataset - checks for Kaggle data first"""
        data_source = "Unknown"
        
        # Priority 1: Check for Kaggle data (unless force regenerate)
        if not force_regenerate and os.path.exists('kaggle_data/ratings.csv'):
            try:
                print("Kaggle dataset detected. Loading external data...")
                from data_loader import ExternalDataLoader
                
                loader = ExternalDataLoader()
                
                # Try MovieLens format first
                if os.path.exists('kaggle_data/movies.csv'):
                    self.course_df, self.student_df, self.ratings_matrix = loader.load_movielens(
                        ratings_file='kaggle_data/ratings.csv',
                        movies_file='kaggle_data/movies.csv'
                    )
                    data_source = "Kaggle MovieLens"
                else:
                    # Try generic ratings format
                    self.course_df, self.student_df, self.ratings_matrix = loader.load_from_ratings_file(
                        'kaggle_data/ratings.csv',
                        user_col='userId',
                        item_col='movieId',
                        rating_col='rating'
                    )
                    data_source = "Kaggle Dataset"
                
                # Save processed data
                loader.save_processed_data('data/')
                
            except Exception as e:
                print(f"Warning: Failed to load Kaggle data: {e}")
                print("Falling back to processed/synthetic data...")
                data_source = None
        
        # Priority 2: Check for processed data
        if data_source == "Unknown" and not force_regenerate and os.path.exists('data/ratings_matrix.npy'):
            print("Loading existing dataset...")
            self.course_df = pd.read_csv('data/courses.csv')
            self.student_df = pd.read_csv('data/students.csv')
            self.ratings_matrix = np.load('data/ratings_matrix.npy')
            data_source = "Processed Data"
        
        # Priority 3: Generate synthetic data
        if data_source == "Unknown" or force_regenerate:
            print("Generating new dataset...")
            generator = AcademicDataGenerator(n_students=15, n_courses=10000, sparsity=0.95)
            self.course_df, self.student_df, self.ratings_matrix = generator.generate_dataset()
            data_source = "Synthetic Data"
        
        self.miner = MatrixMiner(self.ratings_matrix, self.course_df, self.student_df)
        print(f"Dataset loaded: {self.ratings_matrix.shape[0]} students × {self.ratings_matrix.shape[1]} courses")
        print(f"Data source: {data_source}")
        
    def show_data_overview(self):
        """Display dataset overview"""
        print("\n" + "="*80)
        print("DATASET OVERVIEW")
        print("="*80)
        
        print(f"\nMatrix Dimensions: {self.ratings_matrix.shape[0]} × {self.ratings_matrix.shape[1]}")
        print(f"Total Ratings: {np.count_nonzero(self.ratings_matrix)}")
        print(f"Sparsity: {(1 - np.count_nonzero(self.ratings_matrix)/self.ratings_matrix.size)*100:.2f}%")
        
        print(f"\n{'-'*80}")
        print("STUDENTS")
        print(f"{'-'*80}")
        print(self.student_df.to_string())
        
        print(f"\n{'-'*80}")
        print("COURSE STATISTICS")
        print(f"{'-'*80}")
        print(f"Total Courses: {len(self.course_df)}")
        print(f"Departments: {self.course_df['department'].nunique()}")
        print("\nDepartment Distribution:")
        print(self.course_df['department'].value_counts().to_string())
        
        print(f"\n{'-'*80}")
        print("RATING STATISTICS")
        print(f"{'-'*80}")
        ratings_nonzero = self.ratings_matrix[self.ratings_matrix > 0]
        print(f"Average Rating: {ratings_nonzero.mean():.2f}")
        print(f"Std Dev: {ratings_nonzero.std():.2f}")
        print(f"Min: {ratings_nonzero.min():.2f}, Max: {ratings_nonzero.max():.2f}")
        
    def run_svd_analysis(self, n_components=10):
        """Run SVD analysis"""
        print("\n" + "="*80)
        print(f"RUNNING SVD ANALYSIS (n_components={n_components})")
        print("="*80)
        
        results = self.miner.apply_svd(n_components=n_components)
        
        print(f"\nVariance Explained: {results['total_variance_explained']*100:.2f}%")
        print(f"Reconstruction RMSE: {results['rmse']:.4f}")
        
        print(f"\n{'-'*80}")
        print("EXPLAINED VARIANCE BY COMPONENT")
        print(f"{'-'*80}")
        for i, (var, cum_var) in enumerate(zip(results['explained_variance_ratio'], 
                                                 results['cumulative_variance'])):
            print(f"Component {i+1:2d}: {var*100:6.2f}% (Cumulative: {cum_var*100:6.2f}%)")
        
        # Save results
        os.makedirs('results', exist_ok=True)
        np.save('results/svd_student_factors.npy', results['student_factors'])
        np.save('results/svd_course_factors.npy', results['course_factors'])
        
        # Create visualization
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        axes[0].plot(range(1, len(results['explained_variance_ratio'])+1),
                     results['cumulative_variance'], 'bo-')
        axes[0].set_xlabel('Number of Components')
        axes[0].set_ylabel('Cumulative Explained Variance')
        axes[0].set_title('SVD: Explained Variance')
        axes[0].grid(True, alpha=0.3)
        
        axes[1].plot(range(1, len(results['singular_values'])+1),
                     results['singular_values'], 'ro-')
        axes[1].set_xlabel('Component')
        axes[1].set_ylabel('Singular Value')
        axes[1].set_title('SVD: Singular Values')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('results/svd_analysis.png', dpi=150, bbox_inches='tight')
        print(f"\nVisualization saved to: results/svd_analysis.png")
        
        return results
        
    def run_nmf_analysis(self, n_components=10):
        """Run NMF analysis"""
        print("\n" + "="*80)
        print(f"RUNNING NMF ANALYSIS (n_components={n_components})")
        print("="*80)
        
        results = self.miner.apply_nmf(n_components=n_components)
        
        print(f"\nReconstruction Error: {results['reconstruction_error']:.4f}")
        print(f"Reconstruction RMSE: {results['rmse']:.4f}")
        print(f"Iterations: {results['n_iter']}")
        
        # Save results
        os.makedirs('results', exist_ok=True)
        np.save('results/nmf_student_factors.npy', results['student_factors'])
        np.save('results/nmf_course_factors.npy', results['course_factors'])
        
        # Create visualization
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        sns.heatmap(results['student_factors'], ax=axes[0], cmap='YlOrRd')
        axes[0].set_title('NMF: Student Latent Factors')
        axes[0].set_xlabel('Factor')
        axes[0].set_ylabel('Student')
        
        axes[1].boxplot([results['course_factors'][:, i] 
                         for i in range(min(10, n_components))],
                        labels=[f'F{i+1}' for i in range(min(10, n_components))])
        axes[1].set_title('NMF: Course Factor Distributions')
        axes[1].set_xlabel('Factor')
        axes[1].set_ylabel('Factor Value')
        
        plt.tight_layout()
        plt.savefig('results/nmf_analysis.png', dpi=150, bbox_inches='tight')
        print(f"\nVisualization saved to: results/nmf_analysis.png")
        
        return results
        
    def run_pca_analysis(self, n_components=10):
        """Run PCA analysis"""
        print("\n" + "="*80)
        print(f"RUNNING PCA ANALYSIS (n_components={n_components})")
        print("="*80)
        
        results = self.miner.apply_pca(n_components=n_components)
        
        print(f"\nVariance Explained: {results['total_variance_explained']*100:.2f}%")
        
        print(f"\n{'-'*80}")
        print("EXPLAINED VARIANCE BY COMPONENT")
        print(f"{'-'*80}")
        for i, (var, cum_var) in enumerate(zip(results['explained_variance_ratio'], 
                                                 results['cumulative_variance'])):
            print(f"PC{i+1:2d}: {var*100:6.2f}% (Cumulative: {cum_var*100:6.2f}%)")
        
        # Create visualization
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        axes[0].plot(range(1, len(results['explained_variance_ratio'])+1),
                     results['explained_variance_ratio'], 'bo-')
        axes[0].set_xlabel('Principal Component')
        axes[0].set_ylabel('Explained Variance Ratio')
        axes[0].set_title('PCA: Scree Plot')
        axes[0].grid(True, alpha=0.3)
        
        if n_components >= 2:
            scatter = axes[1].scatter(results['transformed_data'][:, 0],
                                     results['transformed_data'][:, 1],
                                     c=range(len(self.student_df)), cmap='viridis', s=100)
            axes[1].set_xlabel('PC1')
            axes[1].set_ylabel('PC2')
            axes[1].set_title('PCA: Student Projection')
            plt.colorbar(scatter, ax=axes[1], label='Student Index')
        
        plt.tight_layout()
        plt.savefig('results/pca_analysis.png', dpi=150, bbox_inches='tight')
        print(f"\nVisualization saved to: results/pca_analysis.png")
        
        return results
        
    def get_recommendations(self, student_idx=0, method='svd', n_recommendations=10):
        """Get course recommendations"""
        print("\n" + "="*80)
        print(f"COURSE RECOMMENDATIONS")
        print("="*80)
        
        student_info = self.student_df.iloc[student_idx]
        print(f"\nStudent: {student_info['student_id']}")
        print(f"Major: {student_info['major']}")
        print(f"GPA: {student_info['gpa']:.2f}")
        print(f"Year: {student_info['year']}")
        print(f"\nMethod: {method.upper()}")
        
        if method.lower() == 'svd':
            recommendations = self.miner.recommend_courses_svd(student_idx, n_recommendations)
        else:
            recommendations = self.miner.recommend_courses_nmf(student_idx, n_recommendations)
        
        print(f"\n{'-'*80}")
        print(f"TOP {n_recommendations} RECOMMENDED COURSES")
        print(f"{'-'*80}")
        
        for i, row in recommendations.iterrows():
            print(f"\n{i+1}. {row['course_id']}")
            print(f"   Department: {row['department']}, Level: {row['level']}")
            print(f"   Predicted Rating: {row['predicted_rating']:.2f}")
            print(f"   Difficulty: {row['difficulty']:.2f}, Workload: {row['workload']:.2f}")
        
        return recommendations
        
    def run_full_analysis(self, n_components=10):
        """Run complete analysis pipeline"""
        print("\n" + "="*80)
        print("RUNNING FULL ANALYSIS PIPELINE")
        print("="*80)
        
        self.show_data_overview()
        svd_results = self.run_svd_analysis(n_components)
        nmf_results = self.run_nmf_analysis(n_components)
        pca_results = self.run_pca_analysis(n_components)
        
        print("\n" + "="*80)
        print("GENERATING SAMPLE RECOMMENDATIONS")
        print("="*80)
        
        # Get recommendations for first 3 students
        for i in range(min(3, len(self.student_df))):
            self.get_recommendations(student_idx=i, method='svd', n_recommendations=5)
        
        print("\n" + "="*80)
        print("ANALYSIS COMPLETE")
        print("="*80)
        print("\nResults saved to:")
        print("  - results/svd_analysis.png")
        print("  - results/nmf_analysis.png")
        print("  - results/pca_analysis.png")
        print("  - results/svd_student_factors.npy")
        print("  - results/svd_course_factors.npy")
        print("  - results/nmf_student_factors.npy")
        print("  - results/nmf_course_factors.npy")

def main():
    parser = argparse.ArgumentParser(description='Matrix Mining CLI Demo')
    parser.add_argument('--regenerate', action='store_true', help='Regenerate dataset')
    parser.add_argument('--components', type=int, default=10, help='Number of components (default: 10)')
    parser.add_argument('--student', type=int, default=0, help='Student index for recommendations (default: 0)')
    parser.add_argument('--method', choices=['svd', 'nmf'], default='svd', help='Recommendation method')
    parser.add_argument('--n-rec', type=int, default=10, help='Number of recommendations (default: 10)')
    parser.add_argument('--mode', choices=['full', 'overview', 'svd', 'nmf', 'pca', 'recommend'], 
                       default='full', help='Analysis mode')
    
    args = parser.parse_args()
    
    demo = CLIDemo()
    demo.load_or_generate_data(force_regenerate=args.regenerate)
    
    if args.mode == 'full':
        demo.run_full_analysis(n_components=args.components)
    elif args.mode == 'overview':
        demo.show_data_overview()
    elif args.mode == 'svd':
        demo.run_svd_analysis(n_components=args.components)
    elif args.mode == 'nmf':
        demo.run_nmf_analysis(n_components=args.components)
    elif args.mode == 'pca':
        demo.run_pca_analysis(n_components=args.components)
    elif args.mode == 'recommend':
        # Need to run analysis first
        if args.method == 'svd':
            demo.run_svd_analysis(n_components=args.components)
        else:
            demo.run_nmf_analysis(n_components=args.components)
        demo.get_recommendations(student_idx=args.student, method=args.method, n_recommendations=args.n_rec)

if __name__ == '__main__':
    main()

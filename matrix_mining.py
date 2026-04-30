"""
Core Matrix Mining Algorithms
Implements SVD, NMF, and PCA for course recommendation system
"""

import numpy as np
from sklearn.decomposition import TruncatedSVD, NMF, PCA
from sklearn.preprocessing import StandardScaler
from scipy.sparse import csr_matrix
import pandas as pd

class MatrixMiner:
    def __init__(self, ratings_matrix, course_df, student_df):
        """
        Initialize matrix mining system
        
        Args:
            ratings_matrix: Student-course rating matrix (students × courses)
            course_df: Course metadata
            student_df: Student metadata
        """
        self.ratings_matrix = ratings_matrix
        self.course_df = course_df
        self.student_df = student_df
        self.n_students, self.n_courses = ratings_matrix.shape
        
        # Models
        self.svd_model = None
        self.nmf_model = None
        self.pca_model = None
        
        # Transformed data
        self.svd_student_factors = None
        self.svd_course_factors = None
        self.nmf_student_factors = None
        self.nmf_course_factors = None
        self.pca_transformed = None
        
    def apply_svd(self, n_components=10):
        """
        Apply Singular Value Decomposition for collaborative filtering
        
        Args:
            n_components: Number of latent factors
            
        Returns:
            dict with SVD results and metrics
        """
        print(f"Applying SVD with {n_components} components...")
        
        # Create sparse matrix for efficiency
        sparse_ratings = csr_matrix(self.ratings_matrix)
        
        # Apply SVD
        self.svd_model = TruncatedSVD(n_components=n_components, random_state=42)
        self.svd_student_factors = self.svd_model.fit_transform(sparse_ratings)
        self.svd_course_factors = self.svd_model.components_.T
        
        # Calculate explained variance
        explained_variance_ratio = self.svd_model.explained_variance_ratio_
        cumulative_variance = np.cumsum(explained_variance_ratio)
        
        # Reconstruct matrix for evaluation
        reconstructed = self.svd_student_factors @ self.svd_model.components_
        
        # Calculate RMSE on non-zero entries
        mask = self.ratings_matrix > 0
        rmse = np.sqrt(np.mean((self.ratings_matrix[mask] - reconstructed[mask])**2))
        
        results = {
            'n_components': n_components,
            'explained_variance_ratio': explained_variance_ratio,
            'cumulative_variance': cumulative_variance,
            'total_variance_explained': cumulative_variance[-1],
            'rmse': rmse,
            'singular_values': self.svd_model.singular_values_,
            'student_factors': self.svd_student_factors,
            'course_factors': self.svd_course_factors
        }
        
        print(f"SVD completed. Variance explained: {cumulative_variance[-1]*100:.2f}%")
        print(f"Reconstruction RMSE: {rmse:.4f}")
        
        return results
    
    def apply_nmf(self, n_components=10, max_iter=200):
        """
        Apply Non-negative Matrix Factorization
        
        Args:
            n_components: Number of latent factors
            max_iter: Maximum iterations
            
        Returns:
            dict with NMF results and metrics
        """
        print(f"Applying NMF with {n_components} components...")
        
        # NMF requires non-negative values
        # Replace zeros with small value to maintain sparsity structure
        ratings_nonneg = self.ratings_matrix.copy()
        
        # Apply NMF
        self.nmf_model = NMF(n_components=n_components, init='random', 
                             random_state=42, max_iter=max_iter)
        self.nmf_student_factors = self.nmf_model.fit_transform(ratings_nonneg)
        self.nmf_course_factors = self.nmf_model.components_.T
        
        # Reconstruct matrix
        reconstructed = self.nmf_student_factors @ self.nmf_model.components_
        
        # Calculate RMSE on non-zero entries
        mask = self.ratings_matrix > 0
        rmse = np.sqrt(np.mean((self.ratings_matrix[mask] - reconstructed[mask])**2))
        
        # Calculate reconstruction error
        reconstruction_error = self.nmf_model.reconstruction_err_
        
        results = {
            'n_components': n_components,
            'reconstruction_error': reconstruction_error,
            'rmse': rmse,
            'n_iter': self.nmf_model.n_iter_,
            'student_factors': self.nmf_student_factors,
            'course_factors': self.nmf_course_factors
        }
        
        print(f"NMF completed in {self.nmf_model.n_iter_} iterations")
        print(f"Reconstruction RMSE: {rmse:.4f}")
        
        return results
    
    def apply_pca(self, n_components=10):
        """
        Apply PCA for dimensionality reduction and visualization
        
        Args:
            n_components: Number of principal components
            
        Returns:
            dict with PCA results
        """
        print(f"Applying PCA with {n_components} components...")
        
        # Standardize the data
        scaler = StandardScaler()
        ratings_scaled = scaler.fit_transform(self.ratings_matrix)
        
        # Apply PCA
        self.pca_model = PCA(n_components=n_components, random_state=42)
        self.pca_transformed = self.pca_model.fit_transform(ratings_scaled)
        
        # Get explained variance
        explained_variance_ratio = self.pca_model.explained_variance_ratio_
        cumulative_variance = np.cumsum(explained_variance_ratio)
        
        results = {
            'n_components': n_components,
            'explained_variance_ratio': explained_variance_ratio,
            'cumulative_variance': cumulative_variance,
            'total_variance_explained': cumulative_variance[-1],
            'principal_components': self.pca_model.components_,
            'transformed_data': self.pca_transformed
        }
        
        print(f"PCA completed. Variance explained: {cumulative_variance[-1]*100:.2f}%")
        
        return results
    
    def recommend_courses_svd(self, student_idx, n_recommendations=10, exclude_rated=True):
        """
        Recommend courses using SVD-based collaborative filtering
        
        Args:
            student_idx: Student index
            n_recommendations: Number of courses to recommend
            exclude_rated: Whether to exclude already rated courses
            
        Returns:
            DataFrame with recommended courses
        """
        if self.svd_model is None:
            raise ValueError("SVD model not trained. Call apply_svd() first.")
        
        # Predict ratings for all courses
        predicted_ratings = self.svd_student_factors[student_idx] @ self.svd_model.components_
        
        # Exclude already rated courses if requested
        if exclude_rated:
            rated_mask = self.ratings_matrix[student_idx] > 0
            predicted_ratings[rated_mask] = -np.inf
        
        # Get top N recommendations
        top_indices = np.argsort(predicted_ratings)[::-1][:n_recommendations]
        
        # Create recommendations dataframe
        recommendations = []
        for idx in top_indices:
            course_info = self.course_df.iloc[idx].to_dict()
            course_info['predicted_rating'] = predicted_ratings[idx]
            course_info['actual_rating'] = self.ratings_matrix[student_idx, idx]
            recommendations.append(course_info)
        
        return pd.DataFrame(recommendations)
    
    def recommend_courses_nmf(self, student_idx, n_recommendations=10, exclude_rated=True):
        """
        Recommend courses using NMF-based collaborative filtering
        
        Args:
            student_idx: Student index
            n_recommendations: Number of courses to recommend
            exclude_rated: Whether to exclude already rated courses
            
        Returns:
            DataFrame with recommended courses
        """
        if self.nmf_model is None:
            raise ValueError("NMF model not trained. Call apply_nmf() first.")
        
        # Predict ratings for all courses
        predicted_ratings = self.nmf_student_factors[student_idx] @ self.nmf_model.components_
        
        # Exclude already rated courses if requested
        if exclude_rated:
            rated_mask = self.ratings_matrix[student_idx] > 0
            predicted_ratings[rated_mask] = -np.inf
        
        # Get top N recommendations
        top_indices = np.argsort(predicted_ratings)[::-1][:n_recommendations]
        
        # Create recommendations dataframe
        recommendations = []
        for idx in top_indices:
            course_info = self.course_df.iloc[idx].to_dict()
            course_info['predicted_rating'] = predicted_ratings[idx]
            course_info['actual_rating'] = self.ratings_matrix[student_idx, idx]
            recommendations.append(course_info)
        
        return pd.DataFrame(recommendations)
    
    def find_similar_courses(self, course_idx, n_similar=10, method='svd'):
        """
        Find similar courses based on latent factors
        
        Args:
            course_idx: Course index
            n_similar: Number of similar courses to return
            method: 'svd' or 'nmf'
            
        Returns:
            DataFrame with similar courses
        """
        if method == 'svd':
            if self.svd_course_factors is None:
                raise ValueError("SVD not applied yet")
            course_factors = self.svd_course_factors
        else:
            if self.nmf_course_factors is None:
                raise ValueError("NMF not applied yet")
            course_factors = self.nmf_course_factors
        
        # Calculate cosine similarity
        target_vector = course_factors[course_idx]
        similarities = course_factors @ target_vector
        similarities = similarities / (np.linalg.norm(course_factors, axis=1) * np.linalg.norm(target_vector))
        
        # Get top N similar courses (excluding itself)
        similarities[course_idx] = -np.inf
        top_indices = np.argsort(similarities)[::-1][:n_similar]
        
        # Create results dataframe
        similar_courses = []
        for idx in top_indices:
            course_info = self.course_df.iloc[idx].to_dict()
            course_info['similarity'] = similarities[idx]
            similar_courses.append(course_info)
        
        return pd.DataFrame(similar_courses)
    
    def get_student_profile(self, student_idx, method='svd'):
        """
        Get student's latent factor profile
        
        Args:
            student_idx: Student index
            method: 'svd' or 'nmf'
            
        Returns:
            Student's latent factors
        """
        if method == 'svd':
            return self.svd_student_factors[student_idx] if self.svd_student_factors is not None else None
        else:
            return self.nmf_student_factors[student_idx] if self.nmf_student_factors is not None else None

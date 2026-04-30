"""
Main Application - Matrix Mining in Academic Ecosystems
GUI application for course recommendation using SVD and NMF
"""

import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import seaborn as sns
import os

from data_generator import AcademicDataGenerator
from matrix_mining import MatrixMiner

class MatrixMiningApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Matrix Mining in Academic Ecosystems - ISU Course Recommender")
        self.root.geometry("1200x800")
        
        # Data
        self.course_df = None
        self.student_df = None
        self.ratings_matrix = None
        self.miner = None
        self.svd_results = None
        self.nmf_results = None
        self.pca_results = None
        
        # Setup UI
        self.setup_ui()
        
        # Load or generate data
        self.load_data()
        
    def setup_ui(self):
        """Setup the user interface"""
        # Create menu bar
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)
        
        # File menu
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="File", menu=file_menu)
        file_menu.add_command(label="Load Kaggle Dataset...", command=self.load_kaggle_dataset)
        file_menu.add_command(label="Load Custom CSV...", command=self.load_custom_csv)
        file_menu.add_separator()
        file_menu.add_command(label="Regenerate Synthetic Data", command=self.regenerate_data)
        file_menu.add_separator()
        file_menu.add_command(label="Exit", command=self.root.quit)
        
        # Help menu
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Help", menu=help_menu)
        help_menu.add_command(label="User Manual", command=self.show_user_manual)
        help_menu.add_command(label="Kaggle Datasets Guide", command=self.show_kaggle_guide)
        help_menu.add_command(label="About", command=self.show_about)
        
        # Create notebook for tabs
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill='both', expand=True, padx=5, pady=5)
        
        # Tab 1: Data Overview
        self.tab_data = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_data, text='Data Overview')
        self.setup_data_tab()
        
        # Tab 2: SVD Analysis
        self.tab_svd = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_svd, text='SVD Analysis')
        self.setup_svd_tab()
        
        # Tab 3: NMF Analysis
        self.tab_nmf = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_nmf, text='NMF Analysis')
        self.setup_nmf_tab()
        
        # Tab 4: PCA Visualization
        self.tab_pca = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_pca, text='PCA Visualization')
        self.setup_pca_tab()
        
        # Tab 5: Recommendations
        self.tab_recommend = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_recommend, text='Course Recommendations')
        self.setup_recommend_tab()
        
    def setup_data_tab(self):
        """Setup data overview tab"""
        frame = ttk.Frame(self.tab_data, padding="10")
        frame.pack(fill='both', expand=True)
        
        ttk.Label(frame, text="Dataset Overview", font=('Arial', 14, 'bold')).pack(pady=10)
        
        self.data_text = scrolledtext.ScrolledText(frame, height=30, width=100)
        self.data_text.pack(fill='both', expand=True, pady=5)
        
        btn_frame = ttk.Frame(frame)
        btn_frame.pack(pady=10)
        
        ttk.Button(btn_frame, text="Regenerate Dataset", command=self.regenerate_data).pack(side='left', padx=5)
        ttk.Button(btn_frame, text="Show Statistics", command=self.show_statistics).pack(side='left', padx=5)
        
    def setup_svd_tab(self):
        """Setup SVD analysis tab"""
        frame = ttk.Frame(self.tab_svd, padding="10")
        frame.pack(fill='both', expand=True)
        
        # Controls
        control_frame = ttk.Frame(frame)
        control_frame.pack(fill='x', pady=5)
        
        ttk.Label(control_frame, text="Number of Components:").pack(side='left', padx=5)
        self.svd_components = ttk.Spinbox(control_frame, from_=2, to=50, width=10)
        self.svd_components.set(10)
        self.svd_components.pack(side='left', padx=5)
        
        ttk.Button(control_frame, text="Run SVD", command=self.run_svd).pack(side='left', padx=5)
        ttk.Button(control_frame, text="Save Results", command=lambda: self.save_results('svd')).pack(side='left', padx=5)
        
        # Results display
        self.svd_text = scrolledtext.ScrolledText(frame, height=15, width=100)
        self.svd_text.pack(fill='both', expand=True, pady=5)
        
        # Visualization area
        self.svd_plot_frame = ttk.Frame(frame)
        self.svd_plot_frame.pack(fill='both', expand=True, pady=5)
        
    def setup_nmf_tab(self):
        """Setup NMF analysis tab"""
        frame = ttk.Frame(self.tab_nmf, padding="10")
        frame.pack(fill='both', expand=True)
        
        # Controls
        control_frame = ttk.Frame(frame)
        control_frame.pack(fill='x', pady=5)
        
        ttk.Label(control_frame, text="Number of Components:").pack(side='left', padx=5)
        self.nmf_components = ttk.Spinbox(control_frame, from_=2, to=50, width=10)
        self.nmf_components.set(10)
        self.nmf_components.pack(side='left', padx=5)
        
        ttk.Button(control_frame, text="Run NMF", command=self.run_nmf).pack(side='left', padx=5)
        ttk.Button(control_frame, text="Save Results", command=lambda: self.save_results('nmf')).pack(side='left', padx=5)
        
        # Results display
        self.nmf_text = scrolledtext.ScrolledText(frame, height=15, width=100)
        self.nmf_text.pack(fill='both', expand=True, pady=5)
        
        # Visualization area
        self.nmf_plot_frame = ttk.Frame(frame)
        self.nmf_plot_frame.pack(fill='both', expand=True, pady=5)
        
    def setup_pca_tab(self):
        """Setup PCA visualization tab"""
        frame = ttk.Frame(self.tab_pca, padding="10")
        frame.pack(fill='both', expand=True)
        
        # Controls
        control_frame = ttk.Frame(frame)
        control_frame.pack(fill='x', pady=5)
        
        ttk.Label(control_frame, text="Number of Components:").pack(side='left', padx=5)
        self.pca_components = ttk.Spinbox(control_frame, from_=2, to=50, width=10)
        self.pca_components.set(10)
        self.pca_components.pack(side='left', padx=5)
        
        ttk.Button(control_frame, text="Run PCA", command=self.run_pca).pack(side='left', padx=5)
        
        # Results display
        self.pca_text = scrolledtext.ScrolledText(frame, height=10, width=100)
        self.pca_text.pack(fill='both', pady=5)
        
        # Visualization area
        self.pca_plot_frame = ttk.Frame(frame)
        self.pca_plot_frame.pack(fill='both', expand=True, pady=5)
        
    def setup_recommend_tab(self):
        """Setup recommendations tab"""
        frame = ttk.Frame(self.tab_recommend, padding="10")
        frame.pack(fill='both', expand=True)
        
        # Controls
        control_frame = ttk.Frame(frame)
        control_frame.pack(fill='x', pady=5)
        
        ttk.Label(control_frame, text="Student ID:").pack(side='left', padx=5)
        self.student_selector = ttk.Combobox(control_frame, width=15, state='readonly')
        self.student_selector.pack(side='left', padx=5)
        
        ttk.Label(control_frame, text="Method:").pack(side='left', padx=5)
        self.method_selector = ttk.Combobox(control_frame, values=['SVD', 'NMF'], width=10, state='readonly')
        self.method_selector.set('SVD')
        self.method_selector.pack(side='left', padx=5)
        
        ttk.Label(control_frame, text="# Recommendations:").pack(side='left', padx=5)
        self.n_recommendations = ttk.Spinbox(control_frame, from_=5, to=50, width=10)
        self.n_recommendations.set(10)
        self.n_recommendations.pack(side='left', padx=5)
        
        ttk.Button(control_frame, text="Get Recommendations", command=self.get_recommendations).pack(side='left', padx=5)
        
        # Results display
        self.recommend_text = scrolledtext.ScrolledText(frame, height=30, width=100)
        self.recommend_text.pack(fill='both', expand=True, pady=5)
        
    def load_data(self):
        """Load or generate dataset - checks for Kaggle data first"""
        data_loaded = False
        data_source = "Unknown"
        
        # Priority 1: Check for Kaggle/external data
        if os.path.exists('kaggle_data/ratings.csv'):
            try:
                messagebox.showinfo("Loading Data", "Kaggle dataset detected. Loading external data...")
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
                
                # Check if meets requirements
                if len(self.student_df) < 15 or len(self.course_df) < 10000:
                    response = messagebox.askyesno(
                        "Dataset Warning",
                        f"Loaded dataset has {len(self.student_df)} users and {len(self.course_df)} items.\n"
                        f"Project requires 15+ users and 10,000+ items.\n\n"
                        f"Continue with this dataset anyway?"
                    )
                    if not response:
                        messagebox.showinfo("Info", "Falling back to synthetic data generation...")
                        raise ValueError("Dataset doesn't meet requirements")
                
                # Save processed data for future use
                loader.save_processed_data('data/')
                data_loaded = True
                
            except Exception as e:
                messagebox.showwarning(
                    "Load Error", 
                    f"Failed to load Kaggle data: {str(e)}\n\nGenerating synthetic data instead..."
                )
                data_loaded = False
        
        # Priority 2: Check for processed data
        if not data_loaded and os.path.exists('data/ratings_matrix.npy'):
            try:
                self.course_df = pd.read_csv('data/courses.csv')
                self.student_df = pd.read_csv('data/students.csv')
                self.ratings_matrix = np.load('data/ratings_matrix.npy')
                data_source = "Processed Data"
                data_loaded = True
            except Exception as e:
                messagebox.showwarning("Load Error", f"Failed to load processed data: {str(e)}")
                data_loaded = False
        
        # Priority 3: Generate synthetic data
        if not data_loaded:
            messagebox.showinfo("Generating Data", "Generating synthetic dataset...")
            generator = AcademicDataGenerator(n_students=15, n_courses=10000, sparsity=0.95)
            self.course_df, self.student_df, self.ratings_matrix = generator.generate_dataset()
            data_source = "Synthetic Data"
        
        # Initialize miner
        self.miner = MatrixMiner(self.ratings_matrix, self.course_df, self.student_df)
        
        # Update UI
        self.update_data_display()
        self.student_selector['values'] = self.student_df['student_id'].tolist()
        if len(self.student_df) > 0:
            self.student_selector.current(0)
        
        # Show data source in title
        self.root.title(f"Matrix Mining in Academic Ecosystems - ISU Course Recommender [{data_source}]")
        
    def regenerate_data(self):
        """Regenerate dataset"""
        if messagebox.askyesno("Confirm", "Regenerate dataset? This will overwrite existing data."):
            generator = AcademicDataGenerator(n_students=15, n_courses=10000, sparsity=0.95)
            self.course_df, self.student_df, self.ratings_matrix = generator.generate_dataset()
            self.miner = MatrixMiner(self.ratings_matrix, self.course_df, self.student_df)
            self.update_data_display()
            messagebox.showinfo("Success", "Dataset regenerated successfully!")
        
    def update_data_display(self):
        """Update data overview display"""
        self.data_text.delete(1.0, tk.END)
        
        info = f"""DATASET OVERVIEW
{'='*80}

Matrix Dimensions: {self.ratings_matrix.shape[0]} students × {self.ratings_matrix.shape[1]} courses

STUDENTS ({len(self.student_df)} total)
{'-'*80}
{self.student_df.to_string()}

COURSE STATISTICS
{'-'*80}
Total Courses: {len(self.course_df)}
Departments: {self.course_df['department'].nunique()}
Department Distribution:
{self.course_df['department'].value_counts().to_string()}

RATING STATISTICS
{'-'*80}
Total Ratings: {np.count_nonzero(self.ratings_matrix)}
Sparsity: {(1 - np.count_nonzero(self.ratings_matrix)/self.ratings_matrix.size)*100:.2f}%
Average Rating: {self.ratings_matrix[self.ratings_matrix > 0].mean():.2f}
Rating Std Dev: {self.ratings_matrix[self.ratings_matrix > 0].std():.2f}

Ratings per Student:
{pd.Series([np.count_nonzero(self.ratings_matrix[i]) for i in range(len(self.student_df))]).describe().to_string()}
"""
        self.data_text.insert(1.0, info)
        
    def show_statistics(self):
        """Show detailed statistics"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        fig.suptitle('Dataset Statistics', fontsize=16)
        
        # Rating distribution
        ratings_flat = self.ratings_matrix[self.ratings_matrix > 0]
        axes[0, 0].hist(ratings_flat, bins=20, edgecolor='black')
        axes[0, 0].set_title('Rating Distribution')
        axes[0, 0].set_xlabel('Rating')
        axes[0, 0].set_ylabel('Frequency')
        
        # Ratings per student
        ratings_per_student = [np.count_nonzero(self.ratings_matrix[i]) for i in range(len(self.student_df))]
        axes[0, 1].bar(range(len(ratings_per_student)), ratings_per_student)
        axes[0, 1].set_title('Ratings per Student')
        axes[0, 1].set_xlabel('Student Index')
        axes[0, 1].set_ylabel('Number of Ratings')
        
        # Department distribution
        dept_counts = self.course_df['department'].value_counts()
        axes[1, 0].bar(dept_counts.index, dept_counts.values)
        axes[1, 0].set_title('Courses by Department')
        axes[1, 0].set_xlabel('Department')
        axes[1, 0].set_ylabel('Number of Courses')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Course level distribution
        level_counts = self.course_df['level'].value_counts().sort_index()
        axes[1, 1].bar(level_counts.index.astype(str), level_counts.values)
        axes[1, 1].set_title('Courses by Level')
        axes[1, 1].set_xlabel('Course Level')
        axes[1, 1].set_ylabel('Number of Courses')
        
        plt.tight_layout()
        
        # Save figure
        os.makedirs('results', exist_ok=True)
        plt.savefig('results/dataset_statistics.png', dpi=150, bbox_inches='tight')
        plt.show()
        
    def run_svd(self):
        """Run SVD analysis"""
        try:
            n_components = int(self.svd_components.get())
            self.svd_results = self.miner.apply_svd(n_components=n_components)
            
            # Display results
            self.svd_text.delete(1.0, tk.END)
            results_text = f"""SVD ANALYSIS RESULTS
{'='*80}

Number of Components: {self.svd_results['n_components']}
Total Variance Explained: {self.svd_results['total_variance_explained']*100:.2f}%
Reconstruction RMSE: {self.svd_results['rmse']:.4f}

EXPLAINED VARIANCE BY COMPONENT:
{'-'*80}
"""
            for i, (var, cum_var) in enumerate(zip(self.svd_results['explained_variance_ratio'], 
                                                     self.svd_results['cumulative_variance'])):
                results_text += f"Component {i+1:2d}: {var*100:6.2f}% (Cumulative: {cum_var*100:6.2f}%)\n"
            
            results_text += f"\nSINGULAR VALUES:\n{'-'*80}\n"
            for i, sv in enumerate(self.svd_results['singular_values'][:10]):
                results_text += f"σ{i+1:2d} = {sv:.2f}\n"
            
            self.svd_text.insert(1.0, results_text)
            
            # Plot results
            self.plot_svd_results()
            
            messagebox.showinfo("Success", "SVD analysis completed!")
            
        except Exception as e:
            messagebox.showerror("Error", f"SVD analysis failed: {str(e)}")
    
    def plot_svd_results(self):
        """Plot SVD analysis results"""
        # Clear previous plots
        for widget in self.svd_plot_frame.winfo_children():
            widget.destroy()
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # Explained variance
        axes[0].plot(range(1, len(self.svd_results['explained_variance_ratio'])+1),
                     self.svd_results['cumulative_variance'], 'bo-')
        axes[0].set_xlabel('Number of Components')
        axes[0].set_ylabel('Cumulative Explained Variance')
        axes[0].set_title('SVD: Explained Variance')
        axes[0].grid(True, alpha=0.3)
        
        # Singular values
        axes[1].plot(range(1, len(self.svd_results['singular_values'])+1),
                     self.svd_results['singular_values'], 'ro-')
        axes[1].set_xlabel('Component')
        axes[1].set_ylabel('Singular Value')
        axes[1].set_title('SVD: Singular Values')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Embed in tkinter
        canvas = FigureCanvasTkAgg(fig, self.svd_plot_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='both', expand=True)
        
    def run_nmf(self):
        """Run NMF analysis"""
        try:
            n_components = int(self.nmf_components.get())
            self.nmf_results = self.miner.apply_nmf(n_components=n_components)
            
            # Display results
            self.nmf_text.delete(1.0, tk.END)
            results_text = f"""NMF ANALYSIS RESULTS
{'='*80}

Number of Components: {self.nmf_results['n_components']}
Reconstruction Error: {self.nmf_results['reconstruction_error']:.4f}
Reconstruction RMSE: {self.nmf_results['rmse']:.4f}
Iterations: {self.nmf_results['n_iter']}

LATENT FACTORS:
{'-'*80}
Student Factors Shape: {self.nmf_results['student_factors'].shape}
Course Factors Shape: {self.nmf_results['course_factors'].shape}

FACTOR STATISTICS:
{'-'*80}
Student Factors - Mean: {self.nmf_results['student_factors'].mean():.4f}, Std: {self.nmf_results['student_factors'].std():.4f}
Course Factors - Mean: {self.nmf_results['course_factors'].mean():.4f}, Std: {self.nmf_results['course_factors'].std():.4f}
"""
            
            self.nmf_text.insert(1.0, results_text)
            
            # Plot results
            self.plot_nmf_results()
            
            messagebox.showinfo("Success", "NMF analysis completed!")
            
        except Exception as e:
            messagebox.showerror("Error", f"NMF analysis failed: {str(e)}")
    
    def plot_nmf_results(self):
        """Plot NMF analysis results"""
        # Clear previous plots
        for widget in self.nmf_plot_frame.winfo_children():
            widget.destroy()
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # Student factors heatmap
        sns.heatmap(self.nmf_results['student_factors'][:10], ax=axes[0], cmap='YlOrRd')
        axes[0].set_title('NMF: Student Latent Factors (First 10 Students)')
        axes[0].set_xlabel('Factor')
        axes[0].set_ylabel('Student')
        
        # Course factors distribution
        axes[1].boxplot([self.nmf_results['course_factors'][:, i] 
                         for i in range(min(10, self.nmf_results['n_components']))],
                        labels=[f'F{i+1}' for i in range(min(10, self.nmf_results['n_components']))])
        axes[1].set_title('NMF: Course Factor Distributions')
        axes[1].set_xlabel('Factor')
        axes[1].set_ylabel('Factor Value')
        
        plt.tight_layout()
        
        # Embed in tkinter
        canvas = FigureCanvasTkAgg(fig, self.nmf_plot_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='both', expand=True)
        
    def run_pca(self):
        """Run PCA analysis"""
        try:
            n_components = int(self.pca_components.get())
            self.pca_results = self.miner.apply_pca(n_components=n_components)
            
            # Display results
            self.pca_text.delete(1.0, tk.END)
            results_text = f"""PCA ANALYSIS RESULTS
{'='*80}

Number of Components: {self.pca_results['n_components']}
Total Variance Explained: {self.pca_results['total_variance_explained']*100:.2f}%

EXPLAINED VARIANCE BY COMPONENT:
{'-'*80}
"""
            for i, (var, cum_var) in enumerate(zip(self.pca_results['explained_variance_ratio'], 
                                                     self.pca_results['cumulative_variance'])):
                results_text += f"PC{i+1:2d}: {var*100:6.2f}% (Cumulative: {cum_var*100:6.2f}%)\n"
            
            self.pca_text.insert(1.0, results_text)
            
            # Plot results
            self.plot_pca_results()
            
            messagebox.showinfo("Success", "PCA analysis completed!")
            
        except Exception as e:
            messagebox.showerror("Error", f"PCA analysis failed: {str(e)}")
    
    def plot_pca_results(self):
        """Plot PCA analysis results"""
        # Clear previous plots
        for widget in self.pca_plot_frame.winfo_children():
            widget.destroy()
        
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # Scree plot
        axes[0].plot(range(1, len(self.pca_results['explained_variance_ratio'])+1),
                     self.pca_results['explained_variance_ratio'], 'bo-')
        axes[0].set_xlabel('Principal Component')
        axes[0].set_ylabel('Explained Variance Ratio')
        axes[0].set_title('PCA: Scree Plot')
        axes[0].grid(True, alpha=0.3)
        
        # 2D projection
        if self.pca_results['n_components'] >= 2:
            scatter = axes[1].scatter(self.pca_results['transformed_data'][:, 0],
                                     self.pca_results['transformed_data'][:, 1],
                                     c=range(len(self.student_df)), cmap='viridis', s=100)
            axes[1].set_xlabel('PC1')
            axes[1].set_ylabel('PC2')
            axes[1].set_title('PCA: Student Projection (PC1 vs PC2)')
            plt.colorbar(scatter, ax=axes[1], label='Student Index')
        
        plt.tight_layout()
        
        # Embed in tkinter
        canvas = FigureCanvasTkAgg(fig, self.pca_plot_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='both', expand=True)
        
    def get_recommendations(self):
        """Get course recommendations for selected student"""
        try:
            student_id = self.student_selector.get()
            student_idx = self.student_df[self.student_df['student_id'] == student_id].index[0]
            method = self.method_selector.get().lower()
            n_rec = int(self.n_recommendations.get())
            
            # Get recommendations
            if method == 'svd':
                if self.svd_results is None:
                    messagebox.showwarning("Warning", "Please run SVD analysis first!")
                    return
                recommendations = self.miner.recommend_courses_svd(student_idx, n_rec)
            else:
                if self.nmf_results is None:
                    messagebox.showwarning("Warning", "Please run NMF analysis first!")
                    return
                recommendations = self.miner.recommend_courses_nmf(student_idx, n_rec)
            
            # Display recommendations
            self.recommend_text.delete(1.0, tk.END)
            
            student_info = self.student_df.iloc[student_idx]
            results_text = f"""COURSE RECOMMENDATIONS
{'='*80}

Student: {student_id}
Major: {student_info['major']}
GPA: {student_info['gpa']:.2f}
Year: {student_info['year']}

Method: {method.upper()}
Number of Recommendations: {n_rec}

RECOMMENDED COURSES:
{'-'*80}
"""
            
            for i, row in recommendations.iterrows():
                results_text += f"\n{i+1}. {row['course_id']}\n"
                results_text += f"   Department: {row['department']}, Level: {row['level']}\n"
                results_text += f"   Predicted Rating: {row['predicted_rating']:.2f}\n"
                results_text += f"   Difficulty: {row['difficulty']:.2f}, Workload: {row['workload']:.2f}\n"
            
            # Show student's current ratings
            rated_courses = np.where(self.ratings_matrix[student_idx] > 0)[0]
            results_text += f"\n\nSTUDENT'S CURRENT RATINGS ({len(rated_courses)} courses):\n{'-'*80}\n"
            for idx in rated_courses[:10]:  # Show first 10
                course = self.course_df.iloc[idx]
                rating = self.ratings_matrix[student_idx, idx]
                results_text += f"{course['course_id']}: {rating:.1f} stars\n"
            
            if len(rated_courses) > 10:
                results_text += f"... and {len(rated_courses)-10} more courses\n"
            
            self.recommend_text.insert(1.0, results_text)
            
        except Exception as e:
            messagebox.showerror("Error", f"Recommendation failed: {str(e)}")
    
    def save_results(self, method):
        """Save analysis results to file"""
        try:
            os.makedirs('results', exist_ok=True)
            
            if method == 'svd' and self.svd_results:
                # Save SVD results
                np.save('results/svd_student_factors.npy', self.svd_results['student_factors'])
                np.save('results/svd_course_factors.npy', self.svd_results['course_factors'])
                
                # Save metrics
                with open('results/svd_metrics.txt', 'w') as f:
                    f.write(f"SVD Analysis Results\n")
                    f.write(f"{'='*80}\n")
                    f.write(f"Components: {self.svd_results['n_components']}\n")
                    f.write(f"Variance Explained: {self.svd_results['total_variance_explained']*100:.2f}%\n")
                    f.write(f"RMSE: {self.svd_results['rmse']:.4f}\n")
                
                messagebox.showinfo("Success", "SVD results saved to results/ directory")
                
            elif method == 'nmf' and self.nmf_results:
                # Save NMF results
                np.save('results/nmf_student_factors.npy', self.nmf_results['student_factors'])
                np.save('results/nmf_course_factors.npy', self.nmf_results['course_factors'])
                
                # Save metrics
                with open('results/nmf_metrics.txt', 'w') as f:
                    f.write(f"NMF Analysis Results\n")
                    f.write(f"{'='*80}\n")
                    f.write(f"Components: {self.nmf_results['n_components']}\n")
                    f.write(f"Reconstruction Error: {self.nmf_results['reconstruction_error']:.4f}\n")
                    f.write(f"RMSE: {self.nmf_results['rmse']:.4f}\n")
                
                messagebox.showinfo("Success", "NMF results saved to results/ directory")
            else:
                messagebox.showwarning("Warning", f"No {method.upper()} results to save. Run analysis first!")
                
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save results: {str(e)}")
    
    def load_kaggle_dataset(self):
        """Load dataset from kaggle_data directory"""
        from tkinter import filedialog
        
        filepath = filedialog.askopenfilename(
            title="Select Kaggle Ratings File",
            initialdir="kaggle_data" if os.path.exists("kaggle_data") else ".",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        
        if not filepath:
            return
        
        try:
            from data_loader import ExternalDataLoader
            
            loader = ExternalDataLoader()
            
            # Ask for column names
            dialog = tk.Toplevel(self.root)
            dialog.title("Column Configuration")
            dialog.geometry("400x250")
            
            ttk.Label(dialog, text="Enter column names from your CSV:", font=('Arial', 10, 'bold')).pack(pady=10)
            
            frame = ttk.Frame(dialog, padding="10")
            frame.pack(fill='both', expand=True)
            
            ttk.Label(frame, text="User/Student Column:").grid(row=0, column=0, sticky='w', pady=5)
            user_col = ttk.Entry(frame, width=20)
            user_col.insert(0, "userId")
            user_col.grid(row=0, column=1, pady=5)
            
            ttk.Label(frame, text="Item/Course Column:").grid(row=1, column=0, sticky='w', pady=5)
            item_col = ttk.Entry(frame, width=20)
            item_col.insert(0, "movieId")
            item_col.grid(row=1, column=1, pady=5)
            
            ttk.Label(frame, text="Rating Column:").grid(row=2, column=0, sticky='w', pady=5)
            rating_col = ttk.Entry(frame, width=20)
            rating_col.insert(0, "rating")
            rating_col.grid(row=2, column=1, pady=5)
            
            result = {'confirmed': False}
            
            def confirm():
                result['confirmed'] = True
                result['user_col'] = user_col.get()
                result['item_col'] = item_col.get()
                result['rating_col'] = rating_col.get()
                dialog.destroy()
            
            def cancel():
                dialog.destroy()
            
            btn_frame = ttk.Frame(dialog)
            btn_frame.pack(pady=10)
            ttk.Button(btn_frame, text="Load", command=confirm).pack(side='left', padx=5)
            ttk.Button(btn_frame, text="Cancel", command=cancel).pack(side='left', padx=5)
            
            dialog.wait_window()
            
            if not result['confirmed']:
                return
            
            # Load the dataset
            self.course_df, self.student_df, self.ratings_matrix = loader.load_from_ratings_file(
                filepath,
                user_col=result['user_col'],
                item_col=result['item_col'],
                rating_col=result['rating_col']
            )
            
            # Check requirements
            if len(self.student_df) < 15 or len(self.course_df) < 10000:
                response = messagebox.askyesno(
                    "Dataset Warning",
                    f"Loaded dataset has {len(self.student_df)} users and {len(self.course_df)} items.\n"
                    f"Project requires 15+ users and 10,000+ items.\n\n"
                    f"Continue anyway?"
                )
                if not response:
                    return
            
            # Save and reload
            loader.save_processed_data('data/')
            self.miner = MatrixMiner(self.ratings_matrix, self.course_df, self.student_df)
            self.update_data_display()
            self.student_selector['values'] = self.student_df['student_id'].tolist()
            if len(self.student_df) > 0:
                self.student_selector.current(0)
            
            self.root.title(f"Matrix Mining in Academic Ecosystems - ISU Course Recommender [Custom Dataset]")
            messagebox.showinfo("Success", f"Dataset loaded successfully!\n\nUsers: {len(self.student_df)}\nItems: {len(self.course_df)}")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load dataset: {str(e)}")
    
    def load_custom_csv(self):
        """Load custom CSV dataset"""
        self.load_kaggle_dataset()  # Same functionality
    
    def show_user_manual(self):
        """Show user manual"""
        if os.path.exists('USER_MANUAL.md'):
            messagebox.showinfo("User Manual", "Opening USER_MANUAL.md...\n\nPlease open USER_MANUAL.md in your file browser.")
        else:
            messagebox.showwarning("Not Found", "USER_MANUAL.md not found in project directory.")
    
    def show_kaggle_guide(self):
        """Show Kaggle datasets guide"""
        if os.path.exists('KAGGLE_DATASETS.md'):
            messagebox.showinfo("Kaggle Guide", "Opening KAGGLE_DATASETS.md...\n\nPlease open KAGGLE_DATASETS.md in your file browser.")
        else:
            messagebox.showwarning("Not Found", "KAGGLE_DATASETS.md not found in project directory.")
    
    def show_about(self):
        """Show about dialog"""
        about_text = """Matrix Mining in Academic Ecosystems
Version 1.0

Applying SVD and NMF to Course Collaborative Filtering at ISU

Features:
• SVD, NMF, and PCA algorithms
• Dual interface (GUI + CLI)
• Support for synthetic and Kaggle datasets
• Real-time analysis and visualization
• Comprehensive documentation

Built for ISU Data Mining Course
Topic 2: Mining Matrix Data"""
        
        messagebox.showinfo("About", about_text)

def main():
    root = tk.Tk()
    app = MatrixMiningApp(root)
    root.mainloop()

if __name__ == '__main__':
    main()

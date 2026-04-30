# User Manual: Matrix Mining in Academic Ecosystems

## Table of Contents
1. [Introduction](#introduction)
2. [Installation](#installation)
3. [Getting Started](#getting-started)
4. [Features and Usage](#features-and-usage)
5. [Understanding the Results](#understanding-the-results)
6. [Troubleshooting](#troubleshooting)

## Introduction

This application implements matrix mining techniques for course recommendation in academic settings. It uses three core algorithms:

- **SVD (Singular Value Decomposition)**: Collaborative filtering for recommendations
- **NMF (Non-negative Matrix Factorization)**: Alternative matrix factorization approach
- **PCA (Principal Component Analysis)**: Dimensionality reduction and visualization

### System Requirements
- Python 3.8 or higher
- 4GB RAM minimum (8GB recommended)
- Windows/Mac/Linux operating system
- Display resolution: 1200x800 or higher

## Installation

### Step 1: Install Python
Download and install Python from [python.org](https://www.python.org/downloads/)

### Step 2: Install Dependencies
Open a terminal/command prompt and navigate to the project directory:

```bash
cd path/to/matrix-mining-project
pip install -r requirements.txt
```

### Step 3: Verify Installation
```bash
python --version  # Should show Python 3.8+
pip list  # Should show pandas, numpy, scikit-learn, matplotlib, seaborn
```

## Getting Started

### Running the Application

**GUI Mode (Recommended):**
```bash
python main.py
```

The application will automatically:
1. Check for existing dataset in `data/` directory
2. Generate a new dataset if none exists (15 students × 10,000 courses)
3. Open the main GUI window

### First-Time Setup

When you first run the application:
1. Wait for dataset generation (takes 10-30 seconds)
2. The GUI will display with 5 tabs
3. Start with the "Data Overview" tab to familiarize yourself with the dataset

## Features and Usage

### Tab 1: Data Overview

**Purpose**: Understand your dataset structure and statistics

**Features**:
- View student demographics (ID, major, GPA, year)
- See course distribution by department and level
- Check rating statistics (sparsity, average rating, etc.)

**Actions**:
- **Regenerate Dataset**: Create a new random dataset
- **Show Statistics**: Display visual charts of data distribution

**Interpreting the Display**:
- **Matrix Dimensions**: Shows students × courses (minimum 15 × 10,000)
- **Sparsity**: Percentage of unrated courses (realistic: 90-98%)
- **Ratings per Student**: How many courses each student has rated

### Tab 2: SVD Analysis

**Purpose**: Apply Singular Value Decomposition for collaborative filtering

**How to Use**:
1. Set "Number of Components" (default: 10, range: 2-50)
   - More components = more detail but slower computation
   - Recommended: 10-20 for good balance
2. Click "Run SVD"
3. Wait for analysis (5-15 seconds)
4. Review results and visualizations

**Understanding SVD Results**:

**Explained Variance Ratio**:
- Shows how much information each component captures
- Higher is better
- Example: Component 1: 15.23% means it captures 15.23% of rating patterns

**Cumulative Variance**:
- Total variance explained by all components so far
- Target: >80% for good recommendations
- Example: 10 components explaining 85% is excellent

**Reconstruction RMSE**:
- Measures prediction accuracy
- Lower is better
- Typical range: 0.3-0.8
- <0.5 is excellent, 0.5-0.7 is good, >0.7 needs more components

**Singular Values**:
- Importance of each latent factor
- Rapid decrease indicates good dimensionality reduction

**Visualizations**:
- **Left Plot**: Cumulative explained variance curve
  - Look for "elbow point" where curve flattens
- **Right Plot**: Singular value decay
  - Steep drop indicates strong patterns in data

**Actions**:
- **Save Results**: Exports factor matrices and metrics to `results/` directory

### Tab 3: NMF Analysis

**Purpose**: Apply Non-negative Matrix Factorization (alternative to SVD)

**How to Use**:
1. Set "Number of Components" (default: 10)
2. Click "Run NMF"
3. Wait for convergence (10-30 seconds)
4. Review results

**Understanding NMF Results**:

**Reconstruction Error**:
- Measures how well NMF reconstructs the original matrix
- Lower is better
- Compare with SVD RMSE to choose best method

**Iterations**:
- Number of iterations until convergence
- Typical: 50-200 iterations
- If hits max (200), may need more components

**Latent Factors**:
- Student Factors: Student preferences for latent topics
- Course Factors: Course characteristics in latent space
- All values are non-negative (unlike SVD)

**Visualizations**:
- **Left Heatmap**: Student latent factors
  - Brighter colors = stronger preference for that factor
  - Each row is a student, each column is a latent topic
- **Right Boxplot**: Distribution of course factors
  - Shows variability in each latent dimension

**When to Use NMF vs SVD**:
- Use NMF when you want interpretable, non-negative factors
- Use SVD for faster computation and better variance explanation
- Try both and compare RMSE!

### Tab 4: PCA Visualization

**Purpose**: Visualize student similarity in reduced dimensions

**How to Use**:
1. Set "Number of Components" (default: 10)
2. Click "Run PCA"
3. Examine variance explained and 2D projection

**Understanding PCA Results**:

**Explained Variance by Component**:
- Similar to SVD but for standardized data
- PC1 captures most variance, PC2 second most, etc.

**Visualizations**:
- **Scree Plot**: Shows variance per component
  - Use to determine optimal number of components
  - Look for "elbow" where variance drops sharply
- **2D Projection**: Students plotted in PC1-PC2 space
  - Close points = similar rating patterns
  - Colors distinguish different students
  - Clusters indicate student groups with similar preferences

**Use Cases**:
- Identify student segments for targeted recommendations
- Detect outlier students with unusual preferences
- Visualize overall data structure

### Tab 5: Course Recommendations

**Purpose**: Get personalized course recommendations for students

**How to Use**:
1. **Select Student**: Choose from dropdown (STU_001 to STU_015)
2. **Choose Method**: SVD or NMF
   - Must run corresponding analysis first!
3. **Set Number of Recommendations**: How many courses to suggest (5-50)
4. Click "Get Recommendations"

**Understanding Recommendations**:

**Student Profile**:
- Shows student's major, GPA, and year
- Helps contextualize recommendations

**Recommended Courses**:
For each course, you'll see:
- **Course ID**: Department + Level + Unique ID
- **Department & Level**: Subject area and difficulty
- **Predicted Rating**: How much the student would like it (1-5 scale)
  - >4.0: Highly recommended
  - 3.5-4.0: Good match
  - 3.0-3.5: Moderate match
  - <3.0: Weak match
- **Difficulty & Workload**: Course characteristics (1-5 scale)

**Student's Current Ratings**:
- Shows courses the student has already rated
- Helps verify recommendation quality
- Check if recommended courses align with student's preferences

**Recommendation Quality Tips**:
1. Run analysis with 10-20 components for best results
2. Compare SVD vs NMF recommendations
3. Consider student's major when evaluating suggestions
4. Higher predicted ratings are more confident recommendations

## Understanding the Results

### Interpreting Metrics

**Variance Explained (SVD/PCA)**:
- 80-90%: Excellent - captures most patterns
- 70-80%: Good - sufficient for recommendations
- 60-70%: Fair - consider more components
- <60%: Poor - increase components or check data quality

**RMSE (Root Mean Square Error)**:
- <0.5: Excellent prediction accuracy
- 0.5-0.7: Good accuracy
- 0.7-1.0: Moderate accuracy
- >1.0: Poor - model needs improvement

**Sparsity**:
- 90-98%: Realistic for course ratings
- <90%: Very dense (unusual but okay)
- >98%: Very sparse (may need more data)

### Comparing SVD vs NMF

| Aspect | SVD | NMF |
|--------|-----|-----|
| Speed | Faster | Slower |
| Interpretability | Moderate | High |
| Accuracy | Usually better | Comparable |
| Factors | Can be negative | Always positive |
| Best for | General recommendations | Topic-based recommendations |

**Recommendation**: Run both and compare RMSE. Use the method with lower error.

## Troubleshooting

### Common Issues

**Issue**: "Dataset not found" message on startup
- **Solution**: Normal for first run. Wait for automatic generation.

**Issue**: "Please run SVD/NMF analysis first" when getting recommendations
- **Solution**: Go to SVD or NMF tab and click "Run" before requesting recommendations.

**Issue**: Application is slow or freezes
- **Solution**: 
  - Reduce number of components (try 5-10)
  - Close other applications to free memory
  - Wait patiently - large matrix operations take time

**Issue**: Recommendations seem random or poor quality
- **Solution**:
  - Increase number of components (try 15-20)
  - Check RMSE - if >1.0, model quality is poor
  - Regenerate dataset for different patterns

**Issue**: Plots not displaying
- **Solution**:
  - Ensure matplotlib is installed: `pip install matplotlib`
  - Try closing and reopening the application
  - Check if tkinter is available: `python -m tkinter`

**Issue**: Import errors on startup
- **Solution**:
  - Reinstall dependencies: `pip install -r requirements.txt --upgrade`
  - Check Python version: `python --version` (need 3.8+)
  - Try using virtual environment

### Performance Tips

1. **For faster analysis**:
   - Use fewer components (5-10)
   - Use SVD instead of NMF
   - Close unnecessary applications

2. **For better recommendations**:
   - Use more components (15-25)
   - Ensure variance explained >80%
   - Compare both SVD and NMF results

3. **For large datasets**:
   - Consider using sparse matrix operations
   - Increase available RAM
   - Process in batches if needed

## Advanced Usage

### Customizing the Dataset

Edit `data_generator.py` to modify:
- Number of students: Change `n_students` parameter
- Number of courses: Change `n_courses` parameter
- Sparsity level: Change `sparsity` parameter (0.0-1.0)
- Course departments: Modify `departments` list
- Rating patterns: Adjust `n_factors` in `generate_ratings_matrix()`

Example:
```python
generator = AcademicDataGenerator(
    n_students=20,      # More students
    n_courses=15000,    # More courses
    sparsity=0.90       # Less sparse (more ratings)
)
```

### Exporting Results

Results are automatically saved to `results/` directory:
- `svd_student_factors.npy`: Student latent factors (SVD)
- `svd_course_factors.npy`: Course latent factors (SVD)
- `nmf_student_factors.npy`: Student latent factors (NMF)
- `nmf_course_factors.npy`: Course latent factors (NMF)
- `svd_metrics.txt`: SVD performance metrics
- `nmf_metrics.txt`: NMF performance metrics
- `dataset_statistics.png`: Data visualization charts

Load saved factors in Python:
```python
import numpy as np
student_factors = np.load('results/svd_student_factors.npy')
```

### Command-Line Usage

For automated analysis without GUI:

```python
from data_generator import AcademicDataGenerator
from matrix_mining import MatrixMiner
import numpy as np
import pandas as pd

# Load data
course_df = pd.read_csv('data/courses.csv')
student_df = pd.read_csv('data/students.csv')
ratings_matrix = np.load('data/ratings_matrix.npy')

# Initialize miner
miner = MatrixMiner(ratings_matrix, course_df, student_df)

# Run analyses
svd_results = miner.apply_svd(n_components=10)
nmf_results = miner.apply_nmf(n_components=10)
pca_results = miner.apply_pca(n_components=10)

# Get recommendations
recommendations = miner.recommend_courses_svd(student_idx=0, n_recommendations=10)
print(recommendations)
```

## Support and Contact

For issues or questions:
1. Check this manual's Troubleshooting section
2. Review the DATA_DICTIONARY.md for dataset details
3. Examine the code comments in source files
4. Verify all dependencies are correctly installed

## Appendix: Algorithm Details

### SVD (Singular Value Decomposition)
- Decomposes rating matrix R into U × Σ × V^T
- U: Student latent factors
- Σ: Singular values (importance weights)
- V^T: Course latent factors
- Predictions: U × Σ × V^T

### NMF (Non-negative Matrix Factorization)
- Factorizes R ≈ W × H
- W: Student factors (non-negative)
- H: Course factors (non-negative)
- Optimizes Frobenius norm ||R - WH||²

### PCA (Principal Component Analysis)
- Finds orthogonal directions of maximum variance
- Centers and scales data first
- Projects onto principal components
- Used for visualization and feature reduction

## Version History

**Version 1.0** (Current)
- Initial release
- SVD, NMF, and PCA implementation
- GUI with 5 tabs
- Dataset generation
- Course recommendations
- Visualization tools

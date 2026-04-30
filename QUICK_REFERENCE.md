# Quick Reference Guide

## Installation & Setup

```bash
# Automated setup (recommended)
python setup.py

# Manual setup
pip install -r requirements.txt
python data_generator.py
```

## Running the Application

### GUI (Recommended for Interactive Use)
```bash
python main.py
```

### CLI (Recommended for Automation)
```bash
# Full analysis
python cli_demo.py --mode full --components 10

# Individual analyses
python cli_demo.py --mode svd --components 15
python cli_demo.py --mode nmf --components 10
python cli_demo.py --mode pca --components 10

# Get recommendations
python cli_demo.py --mode recommend --method svd --student 0 --n-rec 10

# Data overview
python cli_demo.py --mode overview
```

## GUI Navigation

### Tab 1: Data Overview
- View dataset statistics
- See student and course information
- **Actions**: Regenerate Dataset, Show Statistics

### Tab 2: SVD Analysis
- Set number of components (2-50)
- Click "Run SVD"
- View explained variance and singular values
- **Actions**: Run SVD, Save Results

### Tab 3: NMF Analysis
- Set number of components (2-50)
- Click "Run NMF"
- View factor heatmaps
- **Actions**: Run NMF, Save Results

### Tab 4: PCA Visualization
- Set number of components (2-50)
- Click "Run PCA"
- View scree plot and 2D projection
- **Actions**: Run PCA

### Tab 5: Course Recommendations
- Select student from dropdown
- Choose method (SVD or NMF)
- Set number of recommendations (5-50)
- Click "Get Recommendations"

## Key Metrics

### SVD/PCA
- **Explained Variance**: Higher is better (target: >80%)
- **RMSE**: Lower is better (<0.5 excellent, 0.5-0.7 good)

### NMF
- **Reconstruction Error**: Lower is better
- **RMSE**: Lower is better (<0.5 excellent, 0.5-0.7 good)
- **Iterations**: Typical range 50-200

## Recommended Settings

### For Best Accuracy
- Components: 15-25
- Method: Compare both SVD and NMF
- Target: Variance explained >85%

### For Speed
- Components: 5-10
- Method: SVD (faster than NMF)

### For Interpretability
- Components: 10-15
- Method: NMF (non-negative factors)

## Common Tasks

### Generate New Dataset
```python
from data_generator import AcademicDataGenerator
generator = AcademicDataGenerator(n_students=15, n_courses=10000)
generator.generate_dataset()
```

### Run Analysis Programmatically
```python
from matrix_mining import MatrixMiner
import numpy as np
import pandas as pd

# Load data
course_df = pd.read_csv('data/courses.csv')
student_df = pd.read_csv('data/students.csv')
ratings_matrix = np.load('data/ratings_matrix.npy')

# Initialize
miner = MatrixMiner(ratings_matrix, course_df, student_df)

# Run analyses
svd_results = miner.apply_svd(n_components=10)
nmf_results = miner.apply_nmf(n_components=10)
pca_results = miner.apply_pca(n_components=10)

# Get recommendations
recommendations = miner.recommend_courses_svd(student_idx=0, n_recommendations=10)
print(recommendations)
```

### Export Results
Results are automatically saved to `results/` directory:
- `svd_student_factors.npy` - Student latent factors (SVD)
- `svd_course_factors.npy` - Course latent factors (SVD)
- `nmf_student_factors.npy` - Student latent factors (NMF)
- `nmf_course_factors.npy` - Course latent factors (NMF)
- `svd_analysis.png` - SVD visualizations
- `nmf_analysis.png` - NMF visualizations
- `pca_analysis.png` - PCA visualizations

## Troubleshooting

### "Dataset not found"
- Normal on first run
- Wait for automatic generation
- Or run: `python data_generator.py`

### "Please run SVD/NMF analysis first"
- Go to SVD or NMF tab
- Click "Run" button
- Then try recommendations again

### Application is slow
- Reduce number of components (try 5-10)
- Use SVD instead of NMF
- Close other applications

### Poor recommendation quality
- Increase components (try 15-20)
- Check RMSE (should be <0.7)
- Try both SVD and NMF methods

### Import errors
```bash
pip install -r requirements.txt --upgrade
```

## Testing

```bash
# Run all tests
python test_system.py

# Expected output: All tests pass
```

## File Locations

### Input Data
- `data/students.csv` - Student information
- `data/courses.csv` - Course catalog
- `data/ratings.csv` - Ratings (sparse format)
- `data/ratings_matrix.npy` - Ratings (matrix format)

### Output Results
- `results/` - All analysis outputs and visualizations

### Documentation
- `README.md` - Project overview
- `USER_MANUAL.md` - Complete guide (50+ pages)
- `PROJECT_REPORT.md` - Technical report
- `data/DATA_DICTIONARY.md` - Dataset documentation
- `QUICK_REFERENCE.md` - This file

## Performance Benchmarks

| Operation | Time | Notes |
|-----------|------|-------|
| Dataset generation | 10-30s | One-time operation |
| SVD (10 components) | 2-5s | Fast, recommended |
| NMF (10 components) | 5-15s | Slower but interpretable |
| PCA (10 components) | 1-3s | Very fast |
| Recommendations | <1s | Per student |

## Algorithm Comparison

| Feature | SVD | NMF | PCA |
|---------|-----|-----|-----|
| Speed | Fast | Moderate | Very Fast |
| Accuracy | High | High | N/A |
| Interpretability | Moderate | High | High |
| Factors | Can be negative | Non-negative | Orthogonal |
| Best for | Recommendations | Topic analysis | Visualization |

## CLI Arguments Reference

```
--regenerate          Regenerate dataset
--components N        Number of components (default: 10)
--student N          Student index (default: 0)
--method {svd,nmf}   Recommendation method
--n-rec N            Number of recommendations (default: 10)
--mode {full,overview,svd,nmf,pca,recommend}
```

## Python API Quick Reference

### MatrixMiner Class

```python
# Initialize
miner = MatrixMiner(ratings_matrix, course_df, student_df)

# Run analyses
svd_results = miner.apply_svd(n_components=10)
nmf_results = miner.apply_nmf(n_components=10)
pca_results = miner.apply_pca(n_components=10)

# Get recommendations
recs_svd = miner.recommend_courses_svd(student_idx, n_recommendations=10)
recs_nmf = miner.recommend_courses_nmf(student_idx, n_recommendations=10)

# Find similar courses
similar = miner.find_similar_courses(course_idx, n_similar=10, method='svd')

# Get student profile
profile = miner.get_student_profile(student_idx, method='svd')
```

## Support

For detailed information, see:
1. **USER_MANUAL.md** - Comprehensive guide with examples
2. **PROJECT_REPORT.md** - Technical details and analysis
3. **data/DATA_DICTIONARY.md** - Dataset documentation

## Version

**Current Version**: 1.0
**Last Updated**: 2024
**Python Required**: 3.8+

# Data Dictionary
## Matrix Mining in Academic Ecosystems Dataset

**Generated:** 2026-04-30 21:18:39
**Source:** Synthetic data based on ISU academic patterns

### Dataset Specifications
- **Rows (Students):** 15
- **Columns (Courses):** 10000
- **Total Ratings:** 7513
- **Sparsity:** 94.99%

### Files

#### 1. students.csv
Student demographic and academic information
- `student_id`: Unique student identifier (STU_001 to STU_015)
- `major`: Student's major program
- `gpa`: Grade Point Average (2.5-4.0)
- `year`: Academic year (1-5)

#### 2. courses.csv
Course catalog information
- `course_id`: Unique course identifier (DEPT###_#####)
- `department`: Academic department code
- `level`: Course level (100-500)
- `difficulty`: Perceived difficulty (1-5)
- `workload`: Expected workload hours (1-5)

#### 3. ratings.csv
Student course ratings (sparse format)
- `student_id`: Student identifier
- `course_id`: Course identifier
- `rating`: Rating score (1-5 scale)

#### 4. ratings_matrix.npy
Dense matrix format (students × courses)
- Rows: Students
- Columns: Courses
- Values: Ratings (0 = not rated)

### Data Collection Methodology
This synthetic dataset simulates realistic academic course rating patterns using:
1. Latent factor models to create student-course affinity patterns
2. Department and level-based course clustering
3. Realistic sparsity (students only rate courses they've taken)
4. Gaussian noise to simulate rating variability

### Usage Notes
- Zero values in the matrix indicate unrated courses (not low ratings)
- Ratings follow a 1-5 scale (1=Poor, 5=Excellent)
- Dataset designed for collaborative filtering and matrix factorization experiments

"""
Load Course-Based Dataset
For datasets that have course information but need to generate user ratings
"""

import pandas as pd
import numpy as np
import os
from data_generator import AcademicDataGenerator

def load_course_dataset_with_synthetic_users(course_file, n_students=15, ratings_per_student=50):
    """
    Load a course dataset and generate synthetic user ratings
    
    Args:
        course_file: Path to course CSV file
        n_students: Number of students to generate (default: 15)
        ratings_per_student: Average ratings per student (default: 50)
    
    Returns:
        tuple: (course_df, student_df, ratings_matrix)
    """
    print("="*80)
    print("LOADING COURSE DATASET WITH SYNTHETIC USERS")
    print("="*80)
    
    # Load course data
    print(f"\nStep 1: Loading course data from {course_file}...")
    courses_raw = pd.read_csv(course_file)
    print(f"✓ Loaded {len(courses_raw)} courses")
    print(f"  Columns: {courses_raw.columns.tolist()}")
    
    # Check if we have enough courses
    if len(courses_raw) < 10000:
        print(f"\n⚠ Warning: Only {len(courses_raw)} courses found.")
        print(f"  Project requires 10,000+ courses.")
        print(f"  Consider using a larger dataset or duplicating courses.")
        
        response = input("\nContinue anyway? (y/n): ")
        if response.lower() != 'y':
            return None, None, None
    
    # Create standardized course dataframe
    print("\nStep 2: Creating standardized course dataframe...")
    course_df = pd.DataFrame()
    
    # Map course_id
    if 'course_id' in courses_raw.columns:
        course_df['course_id'] = courses_raw['course_id']
    else:
        course_df['course_id'] = [f"COURSE_{i:05d}" for i in range(len(courses_raw))]
    
    # Map department/subject
    if 'subject' in courses_raw.columns:
        course_df['department'] = courses_raw['subject']
    else:
        course_df['department'] = 'General'
    
    # Map level
    if 'level' in courses_raw.columns:
        course_df['level'] = courses_raw['level']
    else:
        course_df['level'] = 300  # Default
    
    # Map difficulty (from various possible columns)
    if 'difficulty' in courses_raw.columns:
        course_df['difficulty'] = courses_raw['difficulty']
    elif 'level' in courses_raw.columns:
        # Estimate difficulty from level
        course_df['difficulty'] = courses_raw['level'].apply(
            lambda x: min(5.0, max(1.0, float(x) / 100))
        )
    else:
        course_df['difficulty'] = 3.0
    
    # Map workload (from various possible columns)
    if 'content_duration' in courses_raw.columns:
        # Normalize content_duration to 1-5 scale
        duration = pd.to_numeric(courses_raw['content_duration'], errors='coerce').fillna(3.0)
        course_df['workload'] = (duration - duration.min()) / (duration.max() - duration.min()) * 4 + 1
    elif 'num_lectures' in courses_raw.columns:
        # Estimate from number of lectures
        lectures = pd.to_numeric(courses_raw['num_lectures'], errors='coerce').fillna(50)
        course_df['workload'] = (lectures - lectures.min()) / (lectures.max() - lectures.min()) * 4 + 1
    else:
        course_df['workload'] = 3.0
    
    # Add optional metadata if available
    if 'course_title' in courses_raw.columns:
        course_df['title'] = courses_raw['course_title']
    if 'price' in courses_raw.columns:
        course_df['price'] = courses_raw['price']
    if 'num_subscribers' in courses_raw.columns:
        course_df['num_subscribers'] = courses_raw['num_subscribers']
    
    print(f"✓ Standardized course dataframe created")
    print(f"  Columns: {course_df.columns.tolist()}")
    
    # Generate student data
    print(f"\nStep 3: Generating {n_students} synthetic students...")
    generator = AcademicDataGenerator(n_students=n_students, n_courses=len(course_df))
    student_df = generator.generate_student_profiles()
    print(f"✓ Generated {len(student_df)} students")
    
    # Generate ratings matrix
    print(f"\nStep 4: Generating synthetic ratings...")
    print(f"  Target: ~{ratings_per_student} ratings per student")
    
    # Create ratings matrix
    ratings_matrix = np.zeros((n_students, len(course_df)))
    
    # Generate ratings based on latent factors
    n_factors = 5
    student_factors = np.random.randn(n_students, n_factors)
    course_factors = np.random.randn(n_factors, len(course_df))
    
    # If we have popularity data, use it to influence course factors
    if 'num_subscribers' in course_df.columns:
        popularity = pd.to_numeric(course_df['num_subscribers'], errors='coerce').fillna(0)
        popularity_normalized = (popularity - popularity.min()) / (popularity.max() - popularity.min() + 1)
        course_factors[0, :] = popularity_normalized * 2  # Boost popular courses
    
    # Generate base ratings
    base_ratings = student_factors @ course_factors
    base_ratings = (base_ratings - base_ratings.min()) / (base_ratings.max() - base_ratings.min())
    base_ratings = base_ratings * 4 + 1  # Scale to 1-5
    
    # Add noise
    noise = np.random.normal(0, 0.5, (n_students, len(course_df)))
    ratings = np.clip(base_ratings + noise, 1, 5)
    
    # Apply sparsity - each student rates approximately ratings_per_student courses
    for i in range(n_students):
        n_rated = np.random.randint(
            max(5, ratings_per_student - 20),
            ratings_per_student + 20
        )
        n_rated = min(n_rated, len(course_df))  # Can't rate more than available
        
        # Select courses to rate (prefer popular ones if data available)
        if 'num_subscribers' in course_df.columns:
            # Weight by popularity
            weights = popularity_normalized.values + 0.1  # Add small constant
            weights = weights / weights.sum()
            rated_indices = np.random.choice(
                len(course_df), 
                n_rated, 
                replace=False,
                p=weights
            )
        else:
            rated_indices = np.random.choice(len(course_df), n_rated, replace=False)
        
        # Keep only selected ratings
        mask = np.zeros(len(course_df), dtype=bool)
        mask[rated_indices] = True
        ratings_matrix[i] = np.where(mask, ratings[i], 0)
    
    total_ratings = np.count_nonzero(ratings_matrix)
    sparsity = (1 - total_ratings / ratings_matrix.size) * 100
    
    print(f"✓ Generated {total_ratings:,} ratings")
    print(f"  Sparsity: {sparsity:.2f}%")
    print(f"  Avg ratings per student: {total_ratings / n_students:.1f}")
    
    # Save data
    print("\nStep 5: Saving processed data...")
    os.makedirs('data', exist_ok=True)
    
    course_df.to_csv('data/courses.csv', index=False)
    student_df.to_csv('data/students.csv', index=False)
    np.save('data/ratings_matrix.npy', ratings_matrix)
    
    # Create ratings.csv (sparse format)
    ratings_list = []
    for i in range(n_students):
        for j in range(len(course_df)):
            if ratings_matrix[i, j] > 0:
                ratings_list.append({
                    'student_id': student_df.iloc[i]['student_id'],
                    'course_id': course_df.iloc[j]['course_id'],
                    'rating': ratings_matrix[i, j]
                })
    
    ratings_df = pd.DataFrame(ratings_list)
    ratings_df.to_csv('data/ratings.csv', index=False)
    
    print(f"✓ Data saved to data/ directory")
    
    # Create data dictionary
    create_data_dictionary(course_df, student_df, ratings_df, course_file)
    
    print("\n" + "="*80)
    print("✓ SUCCESS!")
    print("="*80)
    print(f"\nDataset Summary:")
    print(f"  Students: {len(student_df)}")
    print(f"  Courses: {len(course_df)}")
    print(f"  Ratings: {len(ratings_df):,}")
    print(f"  Sparsity: {sparsity:.2f}%")
    
    print(f"\nRequirements Check:")
    if len(student_df) >= 15:
        print(f"  ✓ Students: {len(student_df)} (requirement: 15+)")
    else:
        print(f"  ✗ Students: {len(student_df)} (requirement: 15+)")
    
    if len(course_df) >= 10000:
        print(f"  ✓ Courses: {len(course_df)} (requirement: 10,000+)")
    else:
        print(f"  ✗ Courses: {len(course_df)} (requirement: 10,000+)")
    
    print("\nYou can now run:")
    print("  python main.py")
    
    return course_df, student_df, ratings_matrix

def create_data_dictionary(course_df, student_df, ratings_df, source_file):
    """Create data dictionary"""
    from datetime import datetime
    
    dictionary = f"""# Data Dictionary
## Matrix Mining - Course Dataset with Synthetic Users

**Source:** Custom course dataset from {source_file}
**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
**Type:** Hybrid (Real courses + Synthetic users and ratings)

### Dataset Specifications
- **Rows (Students):** {len(student_df)} (synthetic)
- **Columns (Courses):** {len(course_df)} (from dataset)
- **Total Ratings:** {len(ratings_df):,} (synthetic)
- **Sparsity:** {(1 - len(ratings_df)/(len(student_df)*len(course_df)))*100:.2f}%

### Files

#### 1. students.csv
Synthetic student information
- `student_id`: Unique student identifier (STU_001 to STU_{len(student_df):03d})
- `major`: Student's major program (synthetic)
- `gpa`: Grade Point Average (synthetic, 2.5-4.0)
- `year`: Academic year (synthetic, 1-5)

#### 2. courses.csv
Real course information from dataset
- `course_id`: Unique course identifier (from original dataset)
- `department`: Course subject/department
- `level`: Course level
- `difficulty`: Course difficulty (1-5 scale)
- `workload`: Expected workload (1-5 scale)
{f"- `title`: Course title" if 'title' in course_df.columns else ""}
{f"- `price`: Course price" if 'price' in course_df.columns else ""}
{f"- `num_subscribers`: Number of subscribers" if 'num_subscribers' in course_df.columns else ""}

#### 3. ratings.csv
Synthetic student course ratings
- `student_id`: Student identifier
- `course_id`: Course identifier
- `rating`: Rating score (1-5 scale, synthetic)

#### 4. ratings_matrix.npy
Dense matrix format (students × courses)
- Rows: Students (synthetic)
- Columns: Courses (real)
- Values: Ratings (synthetic, 0 = not rated)

### Data Generation Methodology

**Course Data:**
- Loaded from original dataset: {source_file}
- Standardized to common format
- Preserved original course characteristics

**Student Data:**
- Generated synthetically using latent factor model
- Realistic demographic distributions
- {len(student_df)} students created

**Rating Data:**
- Generated using collaborative filtering patterns
- Latent factor model (5 factors)
- Influenced by course popularity (if available)
- Realistic sparsity (~95%)
- Average {len(ratings_df)/len(student_df):.1f} ratings per student

### Usage Notes
- Courses are real from the original dataset
- Students and ratings are synthetically generated
- Ratings follow realistic patterns based on course characteristics
- Zero values in matrix indicate unrated courses
- Suitable for matrix mining and collaborative filtering experiments

### Original Dataset Columns
{', '.join(course_df.columns.tolist())}
"""
    
    with open('data/DATA_DICTIONARY.md', 'w') as f:
        f.write(dictionary)
    
    print("✓ Data dictionary created")

if __name__ == '__main__':
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python load_course_dataset.py <course_file.csv> [n_students] [ratings_per_student]")
        print("\nExample:")
        print("  python load_course_dataset.py kaggle_data/courses.csv 15 50")
        print("\nThis will:")
        print("  - Load courses from your CSV")
        print("  - Generate 15 synthetic students")
        print("  - Create ~50 ratings per student")
        sys.exit(1)
    
    course_file = sys.argv[1]
    n_students = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    ratings_per_student = int(sys.argv[3]) if len(sys.argv) > 3 else 50
    
    if not os.path.exists(course_file):
        print(f"Error: File not found: {course_file}")
        sys.exit(1)
    
    try:
        course_df, student_df, ratings_matrix = load_course_dataset_with_synthetic_users(
            course_file, 
            n_students=n_students,
            ratings_per_student=ratings_per_student
        )
        
        if course_df is not None:
            sys.exit(0)
        else:
            sys.exit(1)
            
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

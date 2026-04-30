"""
Setup Script for Matrix Mining System
Automates installation and initial setup
"""

import subprocess
import sys
import os

def print_header(text):
    """Print formatted header"""
    print("\n" + "="*80)
    print(text)
    print("="*80 + "\n")

def check_python_version():
    """Check if Python version is adequate"""
    print_header("Checking Python Version")
    
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("✗ Python 3.8 or higher is required")
        print("Please upgrade Python from https://www.python.org/downloads/")
        return False
    
    print("✓ Python version is adequate")
    return True

def install_dependencies():
    """Install required packages"""
    print_header("Installing Dependencies")
    
    try:
        print("Installing packages from requirements.txt...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("\n✓ All dependencies installed successfully")
        return True
    except subprocess.CalledProcessError:
        print("\n✗ Failed to install dependencies")
        print("Please try manually: pip install -r requirements.txt")
        return False

def create_directories():
    """Create necessary directories"""
    print_header("Creating Directories")
    
    directories = ['data', 'results']
    
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"✓ Created {directory}/ directory")
        else:
            print(f"✓ {directory}/ directory already exists")
    
    return True

def generate_initial_dataset():
    """Generate initial dataset"""
    print_header("Generating Initial Dataset")
    
    try:
        from data_generator import AcademicDataGenerator
        
        print("Generating dataset (15 students × 10,000 courses)...")
        generator = AcademicDataGenerator(n_students=15, n_courses=10000, sparsity=0.95)
        course_df, student_df, ratings_matrix = generator.generate_dataset()
        
        print("\n✓ Dataset generated successfully")
        print(f"  Students: {len(student_df)}")
        print(f"  Courses: {len(course_df)}")
        print(f"  Ratings: {(ratings_matrix > 0).sum()}")
        
        return True
    except Exception as e:
        print(f"\n✗ Failed to generate dataset: {e}")
        return False

def run_tests():
    """Run system tests"""
    print_header("Running System Tests")
    
    try:
        import test_system
        success = test_system.run_all_tests()
        return success
    except Exception as e:
        print(f"\n✗ Tests failed: {e}")
        return False

def print_usage_instructions():
    """Print usage instructions"""
    print_header("Setup Complete!")
    
    print("Your Matrix Mining system is ready to use!\n")
    
    print("To start the GUI application:")
    print("  python main.py\n")
    
    print("To use the CLI:")
    print("  python cli_demo.py --mode full\n")
    
    print("To run tests:")
    print("  python test_system.py\n")
    
    print("Documentation:")
    print("  - README.md - Project overview")
    print("  - USER_MANUAL.md - Comprehensive user guide")
    print("  - PROJECT_REPORT.md - Technical report")
    print("  - data/DATA_DICTIONARY.md - Dataset documentation\n")
    
    print("For help:")
    print("  python cli_demo.py --help")

def main():
    """Main setup routine"""
    print_header("Matrix Mining System - Setup")
    
    print("This script will:")
    print("1. Check Python version")
    print("2. Install dependencies")
    print("3. Create necessary directories")
    print("4. Generate initial dataset")
    print("5. Run system tests")
    
    input("\nPress Enter to continue...")
    
    # Step 1: Check Python version
    if not check_python_version():
        return False
    
    # Step 2: Install dependencies
    if not install_dependencies():
        return False
    
    # Step 3: Create directories
    if not create_directories():
        return False
    
    # Step 4: Generate dataset
    if not generate_initial_dataset():
        print("\nWarning: Dataset generation failed, but you can generate it later")
    
    # Step 5: Run tests
    print("\nWould you like to run system tests? (recommended)")
    response = input("Run tests? (y/n): ").strip().lower()
    
    if response == 'y':
        if not run_tests():
            print("\nWarning: Some tests failed, but the system may still work")
    
    # Print usage instructions
    print_usage_instructions()
    
    return True

if __name__ == '__main__':
    try:
        success = main()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\nSetup interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\nSetup failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

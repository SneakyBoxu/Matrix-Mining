# Upload to GitHub: porknbins/isangcasengrhc

## Prerequisites

1. **Git installed** - Check with: `git --version`
2. **GitHub account** - Logged in
3. **Repository created** - https://github.com/porknbins/isangcasengrhc

## Option 1: Using Git Command Line (Recommended)

### Step 1: Initialize Git (if not already done)

```bash
# Navigate to your project directory
cd path/to/matrix-mining-project

# Initialize git repository
git init

# Add remote repository
git remote add origin https://github.com/porknbins/isangcasengrhc.git
```

### Step 2: Create .gitignore

```bash
# Create .gitignore file
cat > .gitignore << 'EOF'
# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
env/
venv/
ENV/
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg

# Data files (optional - uncomment if you want to exclude large data)
# data/*.npy
# data/*.csv
# kaggle_data/

# Results
results/*.png
results/*.npy

# IDE
.vscode/
.idea/
*.swp
*.swo
*~

# OS
.DS_Store
Thumbs.db
EOF
```

### Step 3: Add and Commit Files

```bash
# Add all files
git add .

# Commit with message
git commit -m "Initial commit: Matrix Mining in Academic Ecosystems"
```

### Step 4: Push to GitHub

```bash
# Push to main branch
git branch -M main
git push -u origin main
```

If you get authentication error, you'll need to use a Personal Access Token (see below).

## Option 2: Using GitHub Desktop

### Step 1: Download GitHub Desktop
- Download from: https://desktop.github.com/
- Install and sign in

### Step 2: Add Repository
1. Click "File" → "Add Local Repository"
2. Browse to your project folder
3. Click "Add Repository"

### Step 3: Publish to GitHub
1. Click "Publish repository"
2. Name: `isangcasengrhc`
3. Description: "Matrix Mining in Academic Ecosystems - SVD, NMF, PCA"
4. Uncheck "Keep this code private" (or keep checked if you want it private)
5. Click "Publish Repository"

## Option 3: Using GitHub Web Interface

### Step 1: Create ZIP file

```bash
# Windows (PowerShell)
Compress-Archive -Path * -DestinationPath matrix-mining-project.zip

# Or manually:
# Right-click project folder → Send to → Compressed (zipped) folder
```

### Step 2: Upload to GitHub
1. Go to: https://github.com/porknbins/isangcasengrhc
2. Click "Add file" → "Upload files"
3. Drag and drop the ZIP file (or individual files)
4. Add commit message: "Initial commit: Matrix Mining project"
5. Click "Commit changes"

## Authentication Setup (If Needed)

### Using Personal Access Token

If git asks for password:

1. **Generate Token:**
   - Go to: https://github.com/settings/tokens
   - Click "Generate new token (classic)"
   - Select scopes: `repo` (all)
   - Click "Generate token"
   - **Copy the token** (you won't see it again!)

2. **Use Token as Password:**
   ```bash
   git push -u origin main
   # Username: porknbins
   # Password: [paste your token]
   ```

3. **Save Credentials (Optional):**
   ```bash
   git config --global credential.helper store
   ```

## Verify Upload

After uploading, verify at:
https://github.com/porknbins/isangcasengrhc

You should see:
- All Python files
- Documentation files
- README.md displayed on main page

## What to Include/Exclude

### ✅ Include (Essential Files)
- All `.py` files
- All `.md` files
- `requirements.txt`
- `data/DATA_DICTIONARY.md` (if exists)
- Sample data (small files)

### ❌ Exclude (Optional)
- `__pycache__/` folders
- Large data files (`.npy` files > 100MB)
- `results/` folder (can be regenerated)
- IDE-specific files (`.vscode/`, `.idea/`)

## Recommended Repository Structure

```
isangcasengrhc/
├── README.md
├── requirements.txt
├── setup.py
├── main.py
├── cli_demo.py
├── matrix_mining.py
├── data_generator.py
├── data_loader.py
├── load_course_dataset.py
├── test_system.py
├── USER_MANUAL.md
├── PROJECT_REPORT.md
├── QUICK_REFERENCE.md
├── LOAD_YOUR_DATASET.md
├── data/
│   ├── DATA_DICTIONARY.md
│   └── (sample data - optional)
└── .gitignore
```

## Add a Good README Badge

Add this to the top of your README.md:

```markdown
# Matrix Mining in Academic Ecosystems

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> Applying SVD and NMF to Course Collaborative Filtering at ISU
```

## Complete Command Sequence

Here's the complete sequence to copy-paste:

```bash
# 1. Navigate to project
cd path/to/matrix-mining-project

# 2. Initialize git
git init

# 3. Create .gitignore
echo "__pycache__/" > .gitignore
echo "*.pyc" >> .gitignore
echo ".DS_Store" >> .gitignore
echo "results/*.png" >> .gitignore

# 4. Add remote
git remote add origin https://github.com/porknbins/isangcasengrhc.git

# 5. Add all files
git add .

# 6. Commit
git commit -m "Initial commit: Matrix Mining in Academic Ecosystems - SVD, NMF, PCA for course recommendation"

# 7. Push
git branch -M main
git push -u origin main
```

## Troubleshooting

### Error: "remote origin already exists"
```bash
git remote remove origin
git remote add origin https://github.com/porknbins/isangcasengrhc.git
```

### Error: "failed to push some refs"
```bash
# Pull first, then push
git pull origin main --allow-unrelated-histories
git push -u origin main
```

### Error: "Repository not found"
- Check repository name spelling
- Verify you have access to the repository
- Make sure repository exists on GitHub

### Large File Error
```bash
# If files are too large (>100MB)
# Add them to .gitignore
echo "data/*.npy" >> .gitignore
echo "kaggle_data/" >> .gitignore
git rm --cached data/*.npy
git commit -m "Remove large files"
git push
```

## After Upload

### Add Repository Description
1. Go to repository page
2. Click "⚙️" (settings icon) next to "About"
3. Description: "Matrix Mining in Academic Ecosystems - SVD, NMF, PCA algorithms for course recommendation"
4. Topics: `machine-learning`, `data-mining`, `svd`, `nmf`, `pca`, `recommendation-system`, `python`
5. Save

### Enable GitHub Pages (Optional)
1. Go to Settings → Pages
2. Source: Deploy from branch
3. Branch: main, folder: / (root)
4. Save
5. Your docs will be at: https://porknbins.github.io/isangcasengrhc/

## Quick Upload Script

Save this as `upload_to_github.sh`:

```bash
#!/bin/bash

echo "Uploading to GitHub: porknbins/isangcasengrhc"

# Initialize if needed
if [ ! -d .git ]; then
    git init
    git remote add origin https://github.com/porknbins/isangcasengrhc.git
fi

# Create .gitignore
cat > .gitignore << 'EOF'
__pycache__/
*.pyc
.DS_Store
results/*.png
EOF

# Add, commit, push
git add .
git commit -m "Update: $(date '+%Y-%m-%d %H:%M:%S')"
git branch -M main
git push -u origin main

echo "✓ Upload complete!"
echo "View at: https://github.com/porknbins/isangcasengrhc"
```

Run it:
```bash
chmod +x upload_to_github.sh
./upload_to_github.sh
```

## Summary

**Easiest Method:**
1. Install GitHub Desktop
2. Add local repository
3. Publish to GitHub
4. Done!

**Command Line Method:**
```bash
git init
git remote add origin https://github.com/porknbins/isangcasengrhc.git
git add .
git commit -m "Initial commit"
git branch -M main
git push -u origin main
```

**Web Upload Method:**
1. Create ZIP file
2. Upload to GitHub web interface
3. Done!

Choose the method that works best for you!

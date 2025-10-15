#!/bin/bash

echo "🔧 Setting up development environment..."

# Get project root directory
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_PATH="${PROJECT_ROOT}/src"

# Add to current session PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:${SRC_PATH}"

echo "✅ Added to PYTHONPATH: ${SRC_PATH}"

# Test imports
echo "🧪 Testing imports..."
python -c "import mri_quality; print('✅ mri_quality imported successfully')" || echo "❌ mri_quality import failed"
python -c "from mri_quality.domain.entities import Patient; print('✅ Patient imported successfully')" || echo "❌ Patient import failed"

# Create .env file for future use
cat > "${PROJECT_ROOT}/.env" << EOF
# MRI Quality Assessment Development Environment
export PYTHONPATH="\${PYTHONPATH}:${SRC_PATH}"
EOF

echo "📝 Created .env file with PYTHONPATH settings"

# Instructions for permanent setup
echo ""
echo "📋 For permanent setup, run one of these commands:"
echo ""
echo "# For bash users:"
echo "echo 'source $(pwd)/.env' >> ~/.bashrc"
echo ""
echo "# For zsh users:"
echo "echo 'source $(pwd)/.env' >> ~/.zshrc"
echo ""
echo "# For current session only:"
echo "source .env"
echo ""
echo "🎉 Development environment ready!"
echo "💡 Now you can run scripts from project root:"
echo "   python scripts/test_on_sample.py"
echo "   python scripts/generate_mock_data.py"
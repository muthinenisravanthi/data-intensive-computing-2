#!/usr/bin/env bash

set -e

USE_LOCAL=false
USE_FULL=false

VENV_DIR="venv"
PYTHON_BIN="python3.12"
SCRIPT="src/part1.py"
REQUIREMENTS="requirements.txt"

for arg in "$@"; do
    case $arg in
        --local)
            USE_LOCAL=true
            shift
            ;;
        --full)
            USE_FULL=true
            ;;
    esac
done

if ! command -v $PYTHON_BIN &> /dev/null; then
    echo "Python 3.12 is not installed."
    exit 1
fi

echo "Python 3.12 found: $($PYTHON_BIN --version)"

if [ "$USE_LOCAL" = true ]; then
    if [ ! -d "$VENV_DIR" ]; then
        echo "Creating virtual environment..."
        $PYTHON_BIN -m venv $VENV_DIR
    fi

    echo "Activating virtual environment..."
    source $VENV_DIR/bin/activate

    pip install --upgrade pip > /dev/null

    if [ -f "$REQUIREMENTS" ]; then
        echo "Installing dependencies..."
        pip install -r $REQUIREMENTS
    else
        echo "requirements.txt not found, skipping install."
    fi
fi

if [ "$USE_LOCAL" = true ]; then
    echo "Using local dataset"
    PY_ARGS="$PY_ARGS --local"
    python $SCRIPT $PY_ARGS
fi

if [ "$USE_FULL" = true ]; then
    echo "Using full dataset"
    PY_ARGS="$PY_ARGS --full"
    #spark-submit --master yarn --deploy-mode cluster $SCRIPT $PY_ARGS
    spark-submit $SCRIPT $PY_ARGS
fi

if [[ "$USE_FULL" = false && "$USE_LOCAL" = false ]]; then
    echo "Using devset dataset"
    spark-submit $SCRIPT
fi

echo "Done."
``
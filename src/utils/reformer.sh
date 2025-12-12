#!/bin/bash

# Directory to search (Current directory by default, or pass as arg)
SEARCH_DIR="${1:-.}"

LOG_FILE="processed_files.txt"

# Clear previous log
> "$LOG_FILE"

echo "Searching for .h5 files in: $SEARCH_DIR"

find "$SEARCH_DIR" -type f -name "*.h5" | while read -r h5_file; do

    filename=$(basename "$h5_file")

    # Skip *frames.h5
    [[ "$filename" == *_frames.h5 ]] && continue

    # Skip files already backed up
    [[ "$filename" == old_* ]] && continue

    dir_path=$(dirname "$h5_file")
    old_name="old_${filename}"
    old_path="${dir_path}/${old_name}"

    # Skip if backup already exists
    [[ -f "$old_path" ]] && continue

    echo "------------------------------------------------"
    echo "Processing: $h5_file"

    # Rename original to old_name
    mv "$h5_file" "$old_path"

    # Run python script
    python3 reform_all.py --input "$old_path" --output "$h5_file"
    status=$?

    if [ $status -eq 0 ]; then
        echo "Success: $h5_file"
        echo "$h5_file" >> "$LOG_FILE"
    else
        echo "ERROR: Python script failed. Restoring original..."
        mv "$old_path" "$h5_file"
    fi

done

echo
echo "Processing complete."
echo "List of changed files saved to: $LOG_FILE"

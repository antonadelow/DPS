import os
import shutil
import pandas as pd
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import *

def preprocess_tiny_imagenet_val(val_dir):
    annotations_file = os.path.join(val_dir, 'val_annotations.txt')
    images_dir = os.path.join(val_dir, 'images')

    if not os.path.exists(images_dir):
        print(f"The 'images' directory is not in '{val_dir}'. It may have already been processed.")
        return

    print("Reading validation annotations...")
    try:
        df = pd.read_csv(annotations_file, sep='\t', header=None, names=['filename', 'class_id', 'x', 'y', 'w', 'h'])
    except FileNotFoundError:
        print(f"Error: Could not find '{annotations_file}'.")
        return

    print("Creating class subdirectories...")
    for class_id in df['class_id'].unique():
        class_path = os.path.join(val_dir, class_id)
        os.makedirs(class_path, exist_ok=True)

    print("Moving images to their respective class folders...")
    for index, row in df.iterrows():
        filename = row['filename']
        class_id = row['class_id']

        source_path = os.path.join(images_dir, filename)
        destination_path = os.path.join(val_dir, class_id, filename)

        if os.path.exists(source_path):
            shutil.move(source_path, destination_path)
        else:
            print(f"Warning: Source file not found: {source_path}")

    print("Cleaning up...")
    try:
        os.rmdir(images_dir)
        print(f"Removed empty directory: {images_dir}")
    except OSError as e:
        print(f"Could not remove {images_dir}. It might not be empty. Error: {e}")

    try:
        os.remove(annotations_file)
        print(f"Removed annotations file: {annotations_file}")
    except OSError as e:
        print(f"Error removing {annotations_file}: {e}")

    print("\nPre-processing of the validation set is complete!")
    print(f"The '{val_dir}' is now structured for use with torchvision.datasets.ImageFolder.")


if __name__ == '__main__':
    validation_directory = DATA_CONFIG['tinyimagenet']['path'] + '/val'
    preprocess_tiny_imagenet_val(validation_directory)
    shutil.rmtree(f"{validation_directory}/images", ignore_errors=True)
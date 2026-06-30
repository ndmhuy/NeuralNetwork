#!/usr/bin/env python3
import os
import urllib.request
import gzip
import shutil

# MNIST dataset URLs
BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = [
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz"
]

def download_and_extract():
    data_dir = "data/mnist"
    os.makedirs(data_dir, exist_ok=True)
    
    for filename in FILES:
        url = BASE_URL + filename
        gz_path = os.path.join(data_dir, filename)
        out_path = os.path.join(data_dir, filename.replace(".gz", ""))
        
        if os.path.exists(out_path):
            print(f"Already exists: {out_path}")
            continue
            
        print(f"Downloading {url} ...")
        # Add User-Agent to avoid 403 Forbidden
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req) as response:
            with open(gz_path, "wb") as f:
                f.write(response.read())
        
        print(f"Extracting to {out_path} ...")
        with gzip.open(gz_path, "rb") as f_in:
            with open(out_path, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out)
        
        os.remove(gz_path)
    
    print("MNIST dataset download and extraction complete.")

if __name__ == "__main__":
    download_and_extract()

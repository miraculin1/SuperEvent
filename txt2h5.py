import os
import h5py
import numpy as np
import argparse
from tqdm import tqdm

def convert_txt_to_h5(txt_path, output_path=None, chunk_size=1_000_000):
    """
    Convert a large event txt file (t x y p) into an HDF5 file.
    Args:
        txt_path (str): Path to events.txt
        output_path (str): Path to output .h5 file (default: same name with .h5 extension)
        chunk_size (int): Number of lines to read per iteration
    """
    if output_path is None:
        output_path = os.path.splitext(txt_path)[0] + ".h5"

    print(f"[INFO] Converting:\n  {txt_path}\n→ {output_path}")

    # Get number of lines for progress bar
    print("[INFO] Counting total lines...")
    with open(txt_path, 'r') as f:
        total_lines = sum(1 for _ in f)

    # Create HDF5 datasets
    with h5py.File(output_path, 'w') as h5f:
        dset_t = h5f.create_dataset('t', shape=(total_lines,), dtype=np.float64, chunks=None)
        dset_x = h5f.create_dataset('x', shape=(total_lines,), dtype=np.int16, chunks=None)
        dset_y = h5f.create_dataset('y', shape=(total_lines,), dtype=np.int16, chunks=None)
        dset_p = h5f.create_dataset('p', shape=(total_lines,), dtype=np.int8, chunks=None)

        print("[INFO] Writing data in chunks...")
        idx = 0
        buffer_t, buffer_x, buffer_y, buffer_p = [], [], [], []

        with open(txt_path, 'r') as f:
            for line in tqdm(f, total=total_lines, desc="Converting"):
                parts = line.strip().split()
                if len(parts) != 4:
                    continue
                t, x, y, p = parts
                buffer_t.append(float(t))
                buffer_x.append(int(x))
                buffer_y.append(int(y))
                buffer_p.append(int(p))

                # Flush buffer when full
                if len(buffer_t) >= chunk_size:
                    end = idx + len(buffer_t)
                    dset_t[idx:end] = buffer_t
                    dset_x[idx:end] = buffer_x
                    dset_y[idx:end] = buffer_y
                    dset_p[idx:end] = buffer_p
                    idx = end
                    buffer_t, buffer_x, buffer_y, buffer_p = [], [], [], []

            # Flush remaining
            if len(buffer_t) > 0:
                end = idx + len(buffer_t)
                dset_t[idx:end] = buffer_t
                dset_x[idx:end] = buffer_x
                dset_y[idx:end] = buffer_y
                dset_p[idx:end] = buffer_p

        print(f"[INFO] Done! Converted {total_lines} events to {output_path}")


def batch_convert_events_txt(root_dir, chunk_size=1_000_000):
    """
    Recursively search for all 'events.txt' files under root_dir and convert to .h5
    Args:
        root_dir (str): root directory to search
        chunk_size (int): number of lines per chunk to write
    """
    print(f"[INFO] Searching for events.txt under {root_dir}")
    txt_files = []
    for dirpath, _, filenames in os.walk(root_dir):
        for name in filenames:
            if name == "events.txt":
                txt_files.append(os.path.join(dirpath, name))

    if not txt_files:
        print("[WARN] No events.txt files found.")
        return

    print(f"[INFO] Found {len(txt_files)} event files to convert.\n")

    for txt_path in txt_files:
        h5_path = os.path.splitext(txt_path)[0] + ".h5"
        if os.path.exists(h5_path):
            if args.overwrite:
                os.remove(h5_path)
                print(f"[Overwrite] overwrite {h5_path}.")
            else:
                print(f"[SKIP] {h5_path} already exists.")
                continue
        try:
            convert_txt_to_h5(txt_path, h5_path, chunk_size)
            os.remove(txt_path)
        except Exception as e:
            print(f"[ERROR] Failed to convert {txt_path}: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert event txt file to h5 format.")
    parser.add_argument("root_dir", type=str, help="Path to events.txt")
    parser.add_argument("--chunk_size", type=int, default=1_000_000, help="Number of lines per write (default: 1e6)")
    parser.add_argument("--overwrite", type=bool, default=False, help="Overwrite the existing h5")
    args = parser.parse_args()

    batch_convert_events_txt(args.root_dir, args.chunk_size)

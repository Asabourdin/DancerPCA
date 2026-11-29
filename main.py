"""Run the whole project with one command: python main.py

It starts from the two videos at the top of config.py, computes everything the notebook shows and writes it to
notebook_data/. Each Robust PCA run is saved in results/decompositions/ and loaded the next time.
On a fresh machine (downloads and every run to do) it takes about 30 minutes; with the saved runs, under a minute
"""

import time

import config
from rpca_dance.pipeline import write_notebook_data

start_time = time.perf_counter()
write_notebook_data(config)
print(f"Done in {time.perf_counter() - start_time:.0f} s. The notebook reads {config.NOTEBOOK_DATA_DIR}")

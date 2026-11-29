"""Run the whole project with one command: python main.py

It starts from the video links at the top of config.py, computes everything the notebook shows and writes it to
notebook_data/. Each Robust PCA run is saved in results/decompositions/ and loaded the next time.
On a fresh machine (downloads and every run to do) it takes about 30 minutes; with the saved runs, under a minute
"""

import time

import config
from rpca_dance.pipeline import music_offset, write_notebook_data

start_time = time.perf_counter()

write_notebook_data(config)

# The limits of the notebook say that the gym cover cannot be synced reliably by the music: this checks it
print("\n=== Music sync of the second cover (limits of the notebook) ===")
music_offset(config.SYNC_CHECK_VIDEO, config)

print(f"\nDone in {time.perf_counter() - start_time:.0f} s. The notebook reads {config.NOTEBOOK_DATA_DIR}")

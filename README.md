# Robust PCA on GO by CORTIS

What if someone learning a new choreo could compare their movement accuracy automatically with the original dancers ? 

Our goal is to say yes. To do so, wet try to decompose a dance practice video in two components: the background and the dancers. We do it with Robust PCA, a convex relaxation of the theoretically perfect solution, solved by proximal gradient descent. Then we use the dancers' silhouettes to build a rhythm score, which compares a learner's video with the choreography reference video.

The video we use is the CORTIS "GO" dance practice: https://www.youtube.com/watch?v=gSm-eTRl9JE

An important disclaimer about this project is that our goal is only to compute the similarity between a reference and a learner, not to teach anyone how to dance. Dance is  about creativity, accents, expressions and about how each performer plays with the music, the rythms and the moves. Two dancers can have different interpretations of the same choreography without one being “more correct” than the other. This project is used as a help to review how close one is to the reference, not how well they are performing the choreography.

## Install

You need Python 3.11 or later. From the project folder, create a virtual environment and install the packages:

```bash
python3 -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The last line also makes the project's code (`src/rpca_dance/`) importable.

ffmpeg is only needed to recompute the results from the videos. 

On a Mac, install it with `brew install ffmpeg`. Elsewhere, use your system's package manager (for example `sudo apt install ffmpeg` on Ubuntu).

## Read or run the notebook

Open `notebooks/walkthrough.ipynb`, for example in VS Code or Jupyter, and choose the `.venv` environment as the kernel. The notebook is saved with its outputs, so you can also just read it.

The first code cell sets `RECOMPUTE`:

- `RECOMPUTE = False` (the default): the notebook reads the saved results in `notebook_data/`. It runs in a few seconds and needs no internet and no ffmpeg.

- `RECOMPUTE = True`: the notebook recomputes everything from the videos. This takes about 30 minutes.

## Recompute everything

```bash
python main.py
```

This takes about 30 minutes. 

It downloads the videos into `data/`, saves each Robust PCA run in `results/`, and writes the results the notebook reads into `notebook_data/`. Once the runs are saved, running `main.py` again takes under a minute.

## Use other videos

Edit the two blocks at the top of `config.py`: the reference video (link, time window, unison passages) and the learner video (link, time window, region of interest). Then run `python main.py`. Both videos need a fixed camera during their window.

The hand-made masks, used for the F1 scores and the lighting test, only exist for the default reference video.

## Project layout

```
config.py              all the settings; the two videos are at the top
main.py                recomputes everything and writes notebook_data/
requirements.txt       the packages to install
notebooks/
  walkthrough.ipynb    the whole project, step by step
src/rpca_dance/
  video.py             download the videos and sounds, cut the window, frames <-> matrix, camera drift
  rpca.py              soft thresholding, singular value thresholding, proximal gradient descent, FISTA, choice of lambda
  simulation.py        toy example, random low-rank + sparse matrices, phase transition diagram, check against CVXPY
  evaluation.py        dancer masks, classic PCA and temporal median, F1 score, artificial light changes
  rhythm.py            silhouettes, pixel score, motion rhythm score, chance levels, loudness of the music
  plots.py             the figures and GIFs of the notebook
  pipeline.py          computes or reads everything the notebook shows
notebook_data/         the small saved results the notebook reads (tracked by git)
ground_truth/          10 masks of the dancers drawn by hand (white dancers on a black background)
data/                  downloaded videos and frames (not tracked)
results/               saved Robust PCA runs and figures (not tracked)
```

## Data

- Reference video: CORTIS, "GO" dance practice, https://www.youtube.com/watch?v=gSm-eTRl9JE
- Learner video: a group cover of the same choreography on an outdoor stage, https://www.youtube.com/watch?v=b8tOGBS7Zrw

The videos themselves are not in the repository. `main.py` downloads them when it needs them.

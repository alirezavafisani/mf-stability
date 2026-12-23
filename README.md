# Bootstrap stability of matrix factorization

If you resample your data and refit, do you get the same factors back? This repo answers that for PCA, NMF, LDA and Dictionary Learning with the bootstrap test I worked on in summer 2022, rerun in 2026 on simulated data and on the public PBMC 3k single cell dataset.

![histograms](histograms.png)

## The 2022 project

In summer 2022 (2 May to 22 August) I was a PURE summer research student in the Biostatistics and Health Data Science Lab at the University of Calgary. My supervisor was Dr. Qingrun Zhang, and her MSc student Alexander Liu met me every week and gave me each method as a short written note. The project title was "Stability of matrix factorizations". The lab works on single cell gene expression, where the data is a very sparse matrix, and the question was how much the hidden factors you get from these methods can be trusted.

I coded five methods in R and Python (LDA, NMF, PCA, Kernel PCA and Dictionary Learning) and ran the bootstrap stability experiments on simulated data. In the last month I ran NMF, PCA and clustering on the lab's real single cell dataset, a 383 cell by 19,903 gene matrix. I presented the work to the lab group in September 2022. This work fed Alexander Liu's MSc thesis, [Characterization of Stability of Non-Negative Matrix Factorization Models: An Application to Single-Cell Data](https://ucalgary.scholaris.ca/server/api/core/bitstreams/40a52d24-f4a3-451a-858d-065325014dba/content) (August 2023). I am not an author and I am not named in it. The thesis itself studies NMF stability with repeated subsampling in R, which is a different design from the bootstrap below.

## The test

This is the recipe from the 2022 notes.

1. Write the data as a matrix A with m rows (variables or genes) and n columns (samples or cells).
2. Factor it as A ≈ B × C, where B is m × t, C is t × n and t is the number of hidden factors.
3. Draw n columns from A with replacement. Do this 1000 times.
4. Refit each resample to get B′ and C′, and score it with M = ‖B − B′‖² + ‖C − C′‖².
5. Report the mean, the standard deviation and the histogram of the 1000 values of M. A mean near zero with a small spread means the factorization is stable.

The simulated data follows the 2022 NMF note. Three hidden variables, V1 ~ U(0,2), V2 ~ U(1,3) and V3 ~ U(1,4), produce six observed rows: V1, V2, 2V2, V3, 0.5V3 and 1.5V3. I used n = 100 samples (as in the 2022 PCA and LDA notes) and t = 3.

## What survives from 2022

The 2022 code is gone. One result survives, in an email I sent Alex on 29 August 2022 with two histograms from Python. On a randomly generated matrix, NMF gave a mean M of 8.92 with SD 0.72, and PCA gave a mean of 8.20 with SD 14.60. I wrote that the NMF numbers were "kind of stable" from run to run, while PCA gave "totally different values for mean and SD each time". I did not record which simulated design or which norm those runs used, so they are not comparable with the numbers below.

## What I changed in 2026

Every fit uses the same fixed `random_state`, so the only thing that changes between runs is the resampled data.

Two runs can return the same factors in a different order or with flipped signs. The 2022 formula compares them as they come. Here each refit is first paired with the original factors by the Hungarian algorithm on the cosine of the B columns, and signs are flipped to match. The table reports both versions.

M depends on how big B and C are, so it cannot be compared across methods or datasets. The relative M divides it by ‖B‖² + ‖C‖² from the fit on the full data. Use that column to compare methods.

For C′, the refit's values for each resampled column are compared with the original fit's values for that same column. LDA's B is normalised so each topic sums to one.

## Results

Simulated data, 6 × 100, t = 3, 1000 resamples for every method.

| method | mean M | SD of M | mean M without matching | relative M |
|---|---|---|---|---|
| LDA | 1.56 | 3.69 | 1.56 | 0.019 |
| PCA | 9.42 | 8.28 | 9.42 | 0.020 |
| NMF | 22.4 | 50.2 | 22.4 | 0.055 |
| Dictionary Learning | 426 | 628 | 2,499 | 0.180 |

PBMC 3k, 1,000 genes × 2,700 cells, t = 10.

| method | resamples | mean M | SD of M | mean M without matching | relative M |
|---|---|---|---|---|---|
| PCA | 1000 | 20,504 | 8,261 | 130,634 | 0.048 |
| NMF | 200 | 1,213 | 856 | 2,276 | 0.103 |
| LDA | 10 | 231 | 112 | 231 | 0.175 |
| Dictionary Learning | 10 | 349,536 | 125,748 | 1,027,978 | 0.192 |

On PBMC 3k one LDA fit takes about 50 seconds and one Dictionary Learning fit about 100 seconds on my laptop, so 1000 resamples was out of reach. NMF has 200 resamples and LDA and Dictionary Learning have only 10 each. Treat those three rows as rough.

## What the numbers say

PCA and LDA were the most stable on simulated data, at a relative M of about 0.02. Dictionary Learning was the least stable on both datasets, at 0.18 and 0.19. On PBMC 3k the order was PCA, then NMF, then LDA and Dictionary Learning, with the last two based on 10 resamples.

NMF on simulated data has two clusters of results. Most resamples land close to zero (median 0.85 in that group), while 140 of the 1000 land near 145. In the handful of high ones that were checked, both fits rebuild the data almost exactly (relative error about 0.0004), but one of the three factors points in a different direction, at a cosine of about 0.82 with the original. So this data has more than one perfect NMF answer and the bootstrap sometimes finds the other one. Matching cannot fix that because it is a different solution, not a reordering.

Matching matters on real data. For PCA on PBMC 3k, comparing factors as they come gives a mean M of 130,634. After pairing and sign fixing it is 20,504. Most of the raw number comes from components swapping places or flipping sign, which says nothing about the biology.

That may explain the 2022 PCA result. `pca_sign.py` computes PCA by hand from the covariance matrix, the way the 2022 note describes, and scores M = ‖L − L′‖ on the loadings. On the simulated data, with signs left as they come, the mean is 2.068 with SD 0.707. With signs fixed it is 0.148 with SD 0.075. My 2022 code may well have had this problem, but without the code I cannot confirm it.

## Limits

- The 2022 real data was the lab's 383 cell mouse blood dataset, which is not public here. PBMC 3k is a stand in with a similar shape of problem, not the same data.
- PBMC 3k uses 1000 resamples only for PCA. NMF uses 200, and LDA and Dictionary Learning use 10.
- One simulated design, one t for each dataset, and default scikit-learn settings with one fixed seed.
- M is a distance between factorizations. A method can be stable and still wrong, and a low M says nothing about whether the factors mean anything biologically.
- LDA here runs on log normalised values, not raw counts as its model assumes.

## Reproducing

```
pip install -r requirements.txt
pytest -q             # 4 tests
python run.py         # downloads PBMC 3k, writes results.json and histograms.png
python pca_sign.py    # the sign check above
```

`run.py` saves each method as soon as it finishes and skips finished methods on restart. The full run takes a few hours on a laptop, almost all of it LDA and Dictionary Learning on PBMC 3k.

| file | what it does |
|---|---|
| `bootstrap.py` | simulated data, the four factorizations, matching, and the bootstrap loop |
| `pbmc.py` | downloads PBMC 3k and keeps the 1,000 most variable genes after log normalising |
| `run.py` | runs everything and draws the figure |
| `pca_sign.py` | hand coded PCA with and without sign fixing |
| `test_bootstrap.py` | tests |

## Earlier version

Until December 2026 this repo measured stability under different random seeds on PBMC 3k. That was a different question from the one I worked on in 2022, so I replaced it. The seed study is still in the history at commit `a8af5a4`.

## How I built it

I wrote the 2022 code myself. I built this 2026 version by directing Claude Code. It checked the 2022 method against my old emails and Alex's notes first and then rebuilt it to match. Every number here comes from running the code in this repo.

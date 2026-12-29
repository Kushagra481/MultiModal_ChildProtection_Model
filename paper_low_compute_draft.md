# Draft paper text: hateful meme detection at low compute

All numbers come from Part 2 of `final_notebook_boost_plan.ipynb`. Text in [brackets] needs your input.

## Title options

- Hateful Meme Detection Below 8 GMACs with Low-Rank Adaptation
- How Far Does a Small CLIP Go? Low-Compute Hateful Meme Detection

## Abstract

Recent hateful meme detectors rely on large vision-language models, which are costly to run at moderation scale. We study how much accuracy a small encoder keeps when it is adapted efficiently. We adapt CLIP ViT-B/32 with low-rank adaptation (LoRA), add a light image-text interaction head, and process captions at their real length instead of padding them to 77 tokens. On the Hateful Memes test_seen split, the selected model reaches an AUROC of 0.827 ± 0.005 over five seeds at 7.86 GMACs per meme. This is about 1/24 of the compute of a frozen ViT-L/14-336 with a trained head, which scores 0.852. In measured time it is 23 times faster on a GPU in batches of 32 and 13 times faster on a CPU, but only 1.4 times faster for single memes on a GPU. At 224 px, the model needs 4.97 GMACs, 33% less than the same encoder with padded captions, and scores 0.825 ± 0.007. The selected model scales its image-side LoRA by the caption, but an ablation shows no gain from this gate: plain LoRA scores 0.829 ± 0.005 at 7.81 GMACs. Larger published systems remain more accurate.

## Contributions

1. A measured comparison of compute, latency and accuracy for hateful meme detection, with five seeds for each small-model setting.
2. Evidence that LoRA closes much of the gap to a far larger encoder: +0.026 test AUROC over the frozen ViT-B/32 at 288 px, at almost no extra compute.
3. Processing captions at their real length, which removes 33% of the compute at 224 px without changing the text features beyond rounding error.
4. A negative result: letting the caption gate the LoRA directions of the image encoder does not improve on plain LoRA, and adds latency because it cannot be merged into the weights.

## Results table (LaTeX, needs `booktabs`)

```latex
\begin{table}[t]
\centering
\caption{Compute and AUROC on Hateful Memes \texttt{test\_seen}. Mean $\pm$ standard deviation over five seeds; ViT-L/14-336 is a single run. The selected model, chosen on \texttt{dev\_seen}, is in bold. GMACs use the average caption length.}
\begin{tabular}{lccc}
\toprule
Model & Input & GMACs & AUROC \\
\midrule
ViT-B/32, frozen            & 224 & 4.94 & $0.799 \pm 0.007$ \\
ViT-B/32, plain LoRA        & 224 & 4.94 & $0.824 \pm 0.004$ \\
ViT-B/32, text-gated LoRA   & 224 & 4.97 & $0.825 \pm 0.007$ \\
ViT-B/32, frozen            & 288 & 7.81 & $0.801 \pm 0.006$ \\
ViT-B/32, plain LoRA        & 288 & 7.81 & $0.829 \pm 0.005$ \\
\textbf{ViT-B/32, text-gated LoRA} & \textbf{288} & \textbf{7.86} & $\mathbf{0.827 \pm 0.005}$ \\
\midrule
ViT-L/14-336, frozen        & 336 & 192.1 & $0.852$ \\
\bottomrule
\end{tabular}
\end{table}
```

## Results paragraph

LoRA gives the largest gain among the small models. At 288 px, text-gated LoRA improves dev_seen AUROC over the frozen encoder by 0.039 (95% bootstrap interval 0.015 to 0.064), and test_seen AUROC by 0.026. The selected model reaches 0.827 ± 0.005 on test_seen at 7.86 GMACs. A frozen ViT-L/14-336 scores about 0.025 higher but needs about 24 times the compute. Raising the input from 224 to 288 px costs 2.89 GMACs and gives no significant gain on dev_seen (+0.002, interval -0.009 to 0.014), so 224 px is a reasonable choice when compute matters most.

## Latency table (LaTeX)

```latex
\begin{table}[t]
\centering
\caption{Median forward-pass time per meme on real \texttt{dev\_seen} captions. GPU: Tesla T4, fp16. CPU: Xeon 2.0\,GHz, 2 threads, fp32. Image decoding and resizing (about 11\,ms on one CPU thread) is excluded.}
\begin{tabular}{lccccc}
\toprule
Model & Input & GMACs & GPU, batch 1 & GPU, batch 32 & CPU, batch 1 \\
\midrule
ViT-B/32, plain LoRA, padded text & 224 & 7.39 & 15.1\,ms & 0.97\,ms & 149\,ms \\
ViT-B/32, plain LoRA      & 224 & 4.94 & 13.3\,ms & 0.80\,ms & 122\,ms \\
ViT-B/32, text-gated LoRA & 224 & 4.97 & 19.1\,ms & 0.86\,ms & 128\,ms \\
ViT-B/32, plain LoRA      & 288 & 7.81 & 13.5\,ms & 1.20\,ms & 156\,ms \\
\textbf{ViT-B/32, text-gated LoRA} & \textbf{288} & 7.86 & 19.0\,ms & 1.32\,ms & 161\,ms \\
\midrule
ViT-L/14-336, frozen      & 336 & 192.1 & 25.8\,ms & 30.1\,ms & 2152\,ms \\
\bottomrule
\end{tabular}
\end{table}
```

## Latency paragraph

The compute saving carries over to time when the hardware is kept busy. The selected model is 22.8 times faster than ViT-L/14-336 on a T4 in batches of 32 and 13.4 times faster on a two-thread CPU. For single memes on the GPU the advantage falls to 1.4 times, or 1.9 times with plain LoRA, probably because the overhead of launching many small operations dominates. The gate adds 41% to single-meme GPU time at 288 px, 10% in batches and 3% on CPU, while merged plain LoRA adds no operations. Trimming captions at 224 px saves 12 to 18% of the time. These times exclude image decoding and resizing, about 11 ms per meme on one CPU thread, which must run in parallel for the batched speed-up to hold end to end.

## Ablation paragraph: text gate

We tested whether the caption should control the image encoder's adaptation by scaling each LoRA direction with a caption-dependent gate. The gated and plain versions perform the same: the seed-averaged difference is +0.002 on dev_seen (95% interval -0.008 to 0.011) and -0.001 on test_seen (-0.007 to 0.005). An untuned plain LoRA had looked worse in early dev_seen runs, but the gap nearly vanished once both versions used the same tuned settings.

## Limitations paragraph

We compared about 30 configurations on the 500 memes of dev_seen, so dev_seen scores are slightly optimistic; test_seen was scored once, after all settings were fixed. With 1000 test memes, the sampling uncertainty of an AUROC is about ±0.024, larger than the variation between seeds. Latency was measured on one GPU and one CPU type, for the forward pass only, and energy was not measured. We evaluate on one English dataset. Published systems with larger models report higher AUROC, from 0.858 to 0.911 [verify the values and splits, then cite].

## Before submission

- [ ] Replace 6.10 GFLOPs with 7.39 GMACs for the original setup. The old counter skipped the attention layers. Use one unit throughout: 1 GMAC is about 2 GFLOPs under the common convention.
- [ ] Remove the old ablation table, which compares trained heads with untrained ones.
- [ ] Check the published scores in the papers: Hate-CLIPper (arXiv 2210.05916), RGCL (ACL 2024 long.291), RA-HMD (EMNLP 2025 main.1215).
- [ ] Look for other low-compute Hateful Memes papers. No systematic search was done, so do not write "first" or "most efficient" yet.
- [ ] Expect a novelty question: LoRA and shorter padding are known techniques. The contribution is the measured trade-off and the negative gate result, not a new module.
- [x] Measure latency on one GPU and one CPU.
- [ ] Do not write "24 times faster". Write "1/24 of the compute" and give the measured speed-up for each setting.

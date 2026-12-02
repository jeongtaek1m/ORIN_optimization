
### all cells: AbsRel / RMSE (m) / delta<1.25 / median(pred/GT)
| model | sedan (n=14,970,601) | suv (n=14,890,349) | bus (n=15,785,482) |
|---|---|---|---|
| BEVDepth (sedan-trained), mode | 0.080 / 3.80 / 0.925 / 1.01 | 0.300 / 5.88 / 0.149 / 0.71 | 0.310 / 4.14 / 0.519 / 1.02 |
| BEVDepth (sedan-trained), mean | 0.082 / 3.42 / 0.923 / 1.01 | 0.291 / 5.34 / 0.175 / 0.71 | 0.328 / 4.36 / 0.510 / 1.04 |
| BEVDepth (oracle), mode | - | 0.082 / 4.06 / 0.917 / 1.00 | 0.039 / 0.84 / 0.981 / 1.00 |
| UniDepth ViT-S | 0.167 / 6.21 / 0.800 / 1.03 | 0.215 / 7.55 / 0.671 / 0.88 | 0.171 / 1.86 / 0.721 / 0.88 |

### object cells: AbsRel / RMSE (m) / delta<1.25 / median(pred/GT)
| model | sedan (n=1,144,587) | suv (n=1,036,317) | bus (n=859,201) |
|---|---|---|---|
| BEVDepth (sedan-trained), mode | 0.086 / 2.12 / 0.947 / 1.01 | 0.318 / 3.41 / 0.245 / 0.72 | 0.366 / 3.03 / 0.423 / 0.98 |
| BEVDepth (sedan-trained), mean | 0.102 / 2.12 / 0.931 / 1.01 | 0.319 / 3.29 / 0.283 / 0.73 | 0.404 / 3.44 / 0.412 / 1.03 |
| BEVDepth (oracle), mode | - | 0.100 / 2.64 / 0.927 / 1.01 | 0.090 / 1.32 / 0.935 / 1.01 |
| UniDepth ViT-S | 0.116 / 2.09 / 0.884 / 1.01 | 0.171 / 2.81 / 0.736 / 0.87 | 0.162 / 1.03 / 0.738 / 0.90 |

### AbsRel by label depth (all cells)
| model | vehicle | 2-10 m | 10-20 m | 20-30 m | 30-45 m | 45-58 m |
|---|---|---|---|---|---|---|
| BEVDepth (sedan-trained), mode | sedan | 0.053 | 0.112 | 0.165 | 0.169 | 0.198 |
| BEVDepth (sedan-trained), mode | suv | 0.309 | 0.303 | 0.276 | 0.260 | 0.277 |
| BEVDepth (sedan-trained), mode | bus | 0.291 | 0.427 | 0.474 | 0.335 | nan |
| UniDepth ViT-S | sedan | 0.135 | 0.205 | 0.256 | 0.279 | 0.320 |
| UniDepth ViT-S | suv | 0.199 | 0.207 | 0.245 | 0.283 | 0.331 |
| UniDepth ViT-S | bus | 0.171 | 0.174 | 0.494 | 0.590 | nan |

### UniDepth, every pixel of the rows the detector sees: AbsRel / RMSE (m) / delta<1.25
sedan: 0.160 / 5.84 / 0.794  (n=18,808,541,982)
suv: 0.206 / 6.90 / 0.660  (n=18,578,128,496)
bus: 0.173 / 2.25 / 0.714  (n=20,883,639,761)

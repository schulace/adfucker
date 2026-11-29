| N | total params (M) | dense brand | dense restricted to group | MoE oracle brand | MoE oracle brand, all crops | other-group false reject | expert reject | background ok (mean over experts) | background: some expert says a brand | train time (min) |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 3.26 | 0.546 | 0.542 | 0.546 | 0.541 | 0.076 | 0.307 | 0.849 | 0.019 | 47.7 |
| 4 | 6.43 | 0.546 | 0.535 | 0.536 | 0.524 | 0.173 | 0.264 | 0.794 | 0.015 | 95.2 |

N = 2 (held-out hand-masked crops, not-branding bias 2; data/moe/routable/groups_2.json):

| group | brands | variants | positives | dense | dense restricted | expert | other-group false reject | steps | step s |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 87 | 480 | 408 | 0.471 | 0.471 | 0.488 | 0.056 | 15980 | 0.088 |
| 1 | 46 | 285 | 299 | 0.649 | 0.639 | 0.625 | 0.104 | 15980 | 0.088 |

N = 4 (held-out hand-masked crops, not-branding bias 2; data/moe/routable/groups_4.json):

| group | brands | variants | positives | dense | dense restricted | expert | other-group false reject | steps | step s |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 36 | 200 | 204 | 0.539 | 0.534 | 0.549 | 0.191 | 15980 | 0.090 |
| 1 | 10 | 70 | 101 | 0.693 | 0.693 | 0.663 | 0.158 | 15980 | 0.090 |
| 2 | 39 | 225 | 205 | 0.527 | 0.498 | 0.498 | 0.141 | 15980 | 0.089 |
| 3 | 48 | 270 | 197 | 0.497 | 0.492 | 0.497 | 0.193 | 15980 | 0.089 |

| classifier | condition | real brand | real other-branding ok | real background ok | synthetic brand | synthetic reject |
|---|---|---|---|---|---|---|
| rotS_none_s1 | upright/direct | 0.455 | 0.860 | 0.949 | 0.699 | 0.947 |
| rotS_none_s1 | upright/deskew | 0.455 | 0.848 | 0.946 | 0.713 | 0.946 |
| rotS_none_s1 | rotated/direct | 0.106 | 0.710 | 0.950 | 0.135 | 0.855 |
| rotS_none_s1 | rotated/deskew | 0.151 | 0.750 | 0.955 | 0.183 | 0.829 |
| flowS_none_s1 | upright/direct | 0.546 | 0.866 | 0.945 | 0.713 | 0.948 |
| flowS_none_s1 | upright/deskew | 0.525 | 0.847 | 0.945 | 0.723 | 0.944 |
| flowS_none_s1 | rotated/direct | 0.124 | 0.714 | 0.942 | 0.145 | 0.851 |
| flowS_none_s1 | rotated/deskew | 0.154 | 0.766 | 0.944 | 0.180 | 0.833 |
| rotS_deskew_s1 | upright/direct | 0.379 | 0.869 | 0.958 | 0.696 | 0.942 |
| rotS_deskew_s1 | upright/deskew | 0.385 | 0.876 | 0.954 | 0.709 | 0.943 |
| rotS_deskew_s1 | rotated/direct | 0.348 | 0.856 | 0.952 | 0.661 | 0.948 |
| rotS_deskew_s1 | rotated/deskew | 0.375 | 0.869 | 0.956 | 0.689 | 0.940 |
| flowS_deskew_s1 | upright/direct | 0.451 | 0.937 | 0.939 | 0.657 | 0.942 |
| flowS_deskew_s1 | upright/deskew | 0.467 | 0.942 | 0.940 | 0.678 | 0.942 |
| flowS_deskew_s1 | rotated/direct | 0.427 | 0.916 | 0.943 | 0.668 | 0.939 |
| flowS_deskew_s1 | rotated/deskew | 0.458 | 0.928 | 0.942 | 0.696 | 0.935 |
| dino_rot_none | upright/direct | 0.597 | 0.942 | 0.991 | 0.844 | 0.985 |
| dino_rot_none | upright/deskew | 0.591 | 0.944 | 0.990 | 0.844 | 0.984 |
| dino_rot_none | rotated/direct | 0.264 | 0.905 | 0.987 | 0.318 | 0.924 |
| dino_rot_none | rotated/deskew | 0.264 | 0.918 | 0.988 | 0.322 | 0.921 |
| dino_flow_none | upright/direct | 0.666 | 0.957 | 0.987 | 0.837 | 0.989 |
| dino_flow_none | upright/deskew | 0.655 | 0.958 | 0.986 | 0.841 | 0.986 |
| dino_flow_none | rotated/direct | 0.301 | 0.932 | 0.986 | 0.304 | 0.921 |
| dino_flow_none | rotated/deskew | 0.308 | 0.934 | 0.988 | 0.311 | 0.913 |
| dino_rot_deskew | upright/direct | 0.545 | 0.945 | 0.987 | 0.817 | 0.984 |
| dino_rot_deskew | upright/deskew | 0.545 | 0.947 | 0.986 | 0.817 | 0.982 |
| dino_rot_deskew | rotated/direct | 0.518 | 0.934 | 0.988 | 0.806 | 0.988 |
| dino_rot_deskew | rotated/deskew | 0.525 | 0.935 | 0.989 | 0.827 | 0.984 |
| dino_flow_deskew | upright/direct | 0.620 | 0.973 | 0.982 | 0.813 | 0.976 |
| dino_flow_deskew | upright/deskew | 0.615 | 0.971 | 0.981 | 0.813 | 0.977 |
| dino_flow_deskew | rotated/direct | 0.594 | 0.957 | 0.982 | 0.820 | 0.982 |
| dino_flow_deskew | rotated/deskew | 0.614 | 0.952 | 0.983 | 0.817 | 0.982 |

Rotated, real brand top-1 by rotation away from upright (deg):

| classifier | prep | 0-30 | 30-60 | 60-120 | 120-150 | 150-180 |
|---|---|---|---|---|---|---|
| rotS_none_s1 | direct | 0.403 | 0.073 | 0.040 | 0.008 | 0.059 |
| rotS_none_s1 | deskew | 0.484 | 0.194 | 0.053 | 0.031 | 0.069 |
| flowS_none_s1 | direct | 0.484 | 0.081 | 0.040 | 0.008 | 0.078 |
| flowS_none_s1 | deskew | 0.524 | 0.194 | 0.040 | 0.023 | 0.078 |
| rotS_deskew_s1 | direct | 0.419 | 0.363 | 0.361 | 0.254 | 0.333 |
| rotS_deskew_s1 | deskew | 0.444 | 0.371 | 0.374 | 0.323 | 0.363 |
| flowS_deskew_s1 | direct | 0.452 | 0.419 | 0.454 | 0.346 | 0.451 |
| flowS_deskew_s1 | deskew | 0.452 | 0.484 | 0.463 | 0.415 | 0.480 |
| dino_rot_none | direct | 0.573 | 0.315 | 0.163 | 0.131 | 0.225 |
| dino_rot_none | deskew | 0.573 | 0.347 | 0.137 | 0.131 | 0.245 |
| dino_flow_none | direct | 0.629 | 0.387 | 0.154 | 0.154 | 0.314 |
| dino_flow_none | deskew | 0.653 | 0.387 | 0.172 | 0.146 | 0.304 |
| dino_rot_deskew | direct | 0.565 | 0.460 | 0.515 | 0.500 | 0.559 |
| dino_rot_deskew | deskew | 0.556 | 0.468 | 0.546 | 0.485 | 0.559 |
| dino_flow_deskew | direct | 0.621 | 0.540 | 0.617 | 0.562 | 0.618 |
| dino_flow_deskew | deskew | 0.621 | 0.556 | 0.643 | 0.592 | 0.637 |

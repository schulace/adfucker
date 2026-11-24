| classifier | condition | real brand | real other-branding ok | real background ok | synthetic brand | synthetic reject |
|---|---|---|---|---|---|---|
| c6r | upright/direct | 0.421 | 0.825 | 0.941 | 0.723 | 0.963 |
| c6r | upright/deskew | 0.417 | 0.827 | 0.943 | 0.730 | 0.961 |
| c6r | rotated/direct | 0.088 | 0.704 | 0.946 | 0.149 | 0.838 |
| c6r | rotated/deskew | 0.137 | 0.722 | 0.948 | 0.183 | 0.823 |
| dino_rot_none | upright/direct | 0.597 | 0.942 | 0.991 | 0.844 | 0.985 |
| dino_rot_none | upright/deskew | 0.591 | 0.944 | 0.990 | 0.844 | 0.984 |
| dino_rot_none | rotated/direct | 0.264 | 0.905 | 0.987 | 0.318 | 0.924 |
| dino_rot_none | rotated/deskew | 0.264 | 0.918 | 0.988 | 0.322 | 0.921 |
| dino_rot_any | upright/direct | 0.528 | 0.932 | 0.985 | 0.810 | 0.984 |
| dino_rot_any | upright/deskew | 0.539 | 0.934 | 0.985 | 0.799 | 0.982 |
| dino_rot_any | rotated/direct | 0.530 | 0.928 | 0.984 | 0.799 | 0.981 |
| dino_rot_any | rotated/deskew | 0.529 | 0.929 | 0.983 | 0.813 | 0.982 |
| dino_rot_deskew | upright/direct | 0.545 | 0.945 | 0.987 | 0.817 | 0.984 |
| dino_rot_deskew | upright/deskew | 0.545 | 0.947 | 0.986 | 0.817 | 0.982 |
| dino_rot_deskew | rotated/direct | 0.518 | 0.934 | 0.988 | 0.806 | 0.988 |
| dino_rot_deskew | rotated/deskew | 0.525 | 0.935 | 0.989 | 0.827 | 0.984 |
| rotS_deskew_s1 | upright/direct | 0.379 | 0.869 | 0.958 | 0.696 | 0.942 |
| rotS_deskew_s1 | upright/deskew | 0.385 | 0.876 | 0.954 | 0.709 | 0.943 |
| rotS_deskew_s1 | rotated/direct | 0.348 | 0.856 | 0.952 | 0.661 | 0.948 |
| rotS_deskew_s1 | rotated/deskew | 0.375 | 0.869 | 0.956 | 0.689 | 0.940 |
| rotS_any_s1 | upright/direct | 0.365 | 0.861 | 0.942 | 0.692 | 0.938 |
| rotS_any_s1 | upright/deskew | 0.371 | 0.850 | 0.943 | 0.685 | 0.947 |
| rotS_any_s1 | rotated/direct | 0.358 | 0.843 | 0.952 | 0.675 | 0.948 |
| rotS_any_s1 | rotated/deskew | 0.355 | 0.843 | 0.948 | 0.706 | 0.948 |
| rotS_none_s1 | upright/direct | 0.455 | 0.860 | 0.949 | 0.699 | 0.947 |
| rotS_none_s1 | upright/deskew | 0.455 | 0.848 | 0.946 | 0.713 | 0.946 |
| rotS_none_s1 | rotated/direct | 0.106 | 0.710 | 0.950 | 0.135 | 0.855 |
| rotS_none_s1 | rotated/deskew | 0.151 | 0.750 | 0.955 | 0.183 | 0.829 |

Rotated, real brand top-1 by rotation away from upright (deg):

| classifier | prep | 0-30 | 30-60 | 60-120 | 120-150 | 150-180 |
|---|---|---|---|---|---|---|
| c6r | direct | 0.379 | 0.048 | 0.013 | 0.008 | 0.049 |
| c6r | deskew | 0.468 | 0.161 | 0.035 | 0.038 | 0.059 |
| dino_rot_none | direct | 0.573 | 0.315 | 0.163 | 0.131 | 0.225 |
| dino_rot_none | deskew | 0.573 | 0.347 | 0.137 | 0.131 | 0.245 |
| dino_rot_any | direct | 0.573 | 0.460 | 0.546 | 0.508 | 0.559 |
| dino_rot_any | deskew | 0.532 | 0.444 | 0.568 | 0.508 | 0.569 |
| dino_rot_deskew | direct | 0.565 | 0.460 | 0.515 | 0.500 | 0.559 |
| dino_rot_deskew | deskew | 0.556 | 0.468 | 0.546 | 0.485 | 0.559 |
| rotS_deskew_s1 | direct | 0.419 | 0.363 | 0.361 | 0.254 | 0.333 |
| rotS_deskew_s1 | deskew | 0.444 | 0.371 | 0.374 | 0.323 | 0.363 |
| rotS_any_s1 | direct | 0.387 | 0.363 | 0.383 | 0.308 | 0.324 |
| rotS_any_s1 | deskew | 0.403 | 0.371 | 0.388 | 0.269 | 0.314 |
| rotS_none_s1 | direct | 0.403 | 0.073 | 0.040 | 0.008 | 0.059 |
| rotS_none_s1 | deskew | 0.484 | 0.194 | 0.053 | 0.031 | 0.069 |

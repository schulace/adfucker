| classifier | condition | real brand | real other-branding ok | real background ok | synthetic brand | synthetic reject |
|---|---|---|---|---|---|---|
| rotS_none_s1 | upright/direct | 0.458 | 0.844 | 0.946 | 0.699 | 0.947 |
| rotS_none_s1 | upright/deskew | 0.451 | 0.840 | 0.946 | 0.713 | 0.946 |
| rotS_none_s1 | rotated/direct | 0.105 | 0.693 | 0.953 | 0.135 | 0.855 |
| rotS_none_s1 | rotated/deskew | 0.144 | 0.740 | 0.946 | 0.183 | 0.829 |
| flowS_none_s1 | upright/direct | 0.540 | 0.848 | 0.942 | 0.713 | 0.948 |
| flowS_none_s1 | upright/deskew | 0.533 | 0.831 | 0.946 | 0.723 | 0.944 |
| flowS_none_s1 | rotated/direct | 0.110 | 0.727 | 0.952 | 0.145 | 0.851 |
| flowS_none_s1 | rotated/deskew | 0.151 | 0.760 | 0.948 | 0.180 | 0.833 |
| rotS_deskew_s1 | upright/direct | 0.390 | 0.872 | 0.958 | 0.696 | 0.942 |
| rotS_deskew_s1 | upright/deskew | 0.405 | 0.870 | 0.954 | 0.709 | 0.943 |
| rotS_deskew_s1 | rotated/direct | 0.354 | 0.841 | 0.951 | 0.661 | 0.948 |
| rotS_deskew_s1 | rotated/deskew | 0.385 | 0.860 | 0.956 | 0.689 | 0.940 |
| flowS_deskew_s1 | upright/direct | 0.461 | 0.935 | 0.941 | 0.657 | 0.942 |
| flowS_deskew_s1 | upright/deskew | 0.485 | 0.937 | 0.943 | 0.678 | 0.942 |
| flowS_deskew_s1 | rotated/direct | 0.443 | 0.916 | 0.945 | 0.668 | 0.939 |
| flowS_deskew_s1 | rotated/deskew | 0.468 | 0.926 | 0.944 | 0.696 | 0.935 |
| dino_rot_none | upright/direct | 0.604 | 0.947 | 0.991 | 0.844 | 0.985 |
| dino_rot_none | upright/deskew | 0.604 | 0.945 | 0.989 | 0.844 | 0.984 |
| dino_rot_none | rotated/direct | 0.280 | 0.906 | 0.984 | 0.318 | 0.924 |
| dino_rot_none | rotated/deskew | 0.286 | 0.924 | 0.984 | 0.322 | 0.921 |
| dino_flow_none | upright/direct | 0.653 | 0.961 | 0.986 | 0.837 | 0.989 |
| dino_flow_none | upright/deskew | 0.665 | 0.960 | 0.986 | 0.841 | 0.986 |
| dino_flow_none | rotated/direct | 0.313 | 0.938 | 0.979 | 0.304 | 0.921 |
| dino_flow_none | rotated/deskew | 0.322 | 0.945 | 0.979 | 0.311 | 0.913 |
| dino_rot_deskew | upright/direct | 0.552 | 0.949 | 0.989 | 0.817 | 0.984 |
| dino_rot_deskew | upright/deskew | 0.550 | 0.945 | 0.989 | 0.817 | 0.982 |
| dino_rot_deskew | rotated/direct | 0.521 | 0.934 | 0.986 | 0.806 | 0.988 |
| dino_rot_deskew | rotated/deskew | 0.547 | 0.939 | 0.985 | 0.827 | 0.984 |
| dino_flow_deskew | upright/direct | 0.621 | 0.968 | 0.987 | 0.813 | 0.976 |
| dino_flow_deskew | upright/deskew | 0.620 | 0.965 | 0.988 | 0.813 | 0.977 |
| dino_flow_deskew | rotated/direct | 0.607 | 0.954 | 0.979 | 0.820 | 0.982 |
| dino_flow_deskew | rotated/deskew | 0.610 | 0.961 | 0.979 | 0.817 | 0.982 |

Rotated, real brand top-1 by rotation away from upright (deg):

| classifier | prep | 0-30 | 30-60 | 60-120 | 120-150 | 150-180 |
|---|---|---|---|---|---|---|
| rotS_none_s1 | direct | 0.352 | 0.070 | 0.035 | 0.018 | 0.088 |
| rotS_none_s1 | deskew | 0.414 | 0.148 | 0.053 | 0.063 | 0.096 |
| flowS_none_s1 | direct | 0.383 | 0.094 | 0.027 | 0.018 | 0.079 |
| flowS_none_s1 | deskew | 0.469 | 0.164 | 0.040 | 0.063 | 0.088 |
| rotS_deskew_s1 | direct | 0.320 | 0.312 | 0.412 | 0.288 | 0.386 |
| rotS_deskew_s1 | deskew | 0.375 | 0.312 | 0.420 | 0.378 | 0.412 |
| flowS_deskew_s1 | direct | 0.422 | 0.375 | 0.491 | 0.387 | 0.500 |
| flowS_deskew_s1 | deskew | 0.430 | 0.398 | 0.513 | 0.459 | 0.509 |
| dino_rot_none | direct | 0.570 | 0.258 | 0.177 | 0.180 | 0.281 |
| dino_rot_none | deskew | 0.609 | 0.305 | 0.159 | 0.180 | 0.254 |
| dino_flow_none | direct | 0.633 | 0.289 | 0.195 | 0.189 | 0.333 |
| dino_flow_none | deskew | 0.664 | 0.336 | 0.173 | 0.198 | 0.342 |
| dino_rot_deskew | direct | 0.500 | 0.422 | 0.544 | 0.514 | 0.614 |
| dino_rot_deskew | deskew | 0.516 | 0.477 | 0.566 | 0.532 | 0.640 |
| dino_flow_deskew | direct | 0.617 | 0.531 | 0.624 | 0.577 | 0.675 |
| dino_flow_deskew | deskew | 0.609 | 0.555 | 0.615 | 0.604 | 0.667 |

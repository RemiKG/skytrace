# Frozen holdout results

Every value below comes from the 2025 held-out station panel. Temperature errors are in °C and lower is better. The archive contains every scheduled case. The primary comparison requires a thermometer reading, published NBM guidance, and an eligible model forecast. LAMP can have additional missing cases.

| Horizon | Matched | Hold temperature | Ridge | Observation transformer | Student | NOAA NBM | Sensor correction | Discussion correction | NOAA LAMP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 h | 2194 | 1.193 | 0.831 | 0.710 | 0.773 | 0.884 | 0.631 | 0.625 | 0.746 |
| 3 h | 2197 | 2.715 | 1.593 | 1.154 | 1.287 | 0.912 | 0.800 | 0.802 | 0.870 |
| 6 h | 2185 | 4.466 | 2.420 | 1.611 | 1.797 | 0.981 | 0.928 | 0.930 | 0.985 |

## Every airport and season at six hours

| Airport | Season | Matched | Observation transformer | Corrected NBM | Issued NBM |
|---|---|---:|---:|---:|---:|
| KBTV | winter | 46 | 1.723 | 1.073 | 1.060 |
| KBTV | spring | 44 | 2.086 | 1.064 | 1.225 |
| KBTV | summer | 43 | 1.987 | 0.888 | 0.910 |
| KBTV | autumn | 46 | 1.395 | 1.062 | 1.121 |
| KCLT | winter | 38 | 1.581 | 1.025 | 1.266 |
| KCLT | spring | 45 | 1.709 | 0.935 | 1.158 |
| KCLT | summer | 44 | 1.288 | 0.916 | 0.960 |
| KCLT | autumn | 47 | 1.428 | 0.684 | 0.733 |
| KIAH | winter | 47 | 1.429 | 1.117 | 1.177 |
| KIAH | spring | 48 | 1.466 | 0.816 | 0.801 |
| KIAH | summer | 46 | 1.500 | 1.112 | 1.152 |
| KIAH | autumn | 43 | 1.325 | 1.210 | 1.119 |
| KICT | winter | 43 | 1.713 | 1.097 | 1.018 |
| KICT | spring | 45 | 1.553 | 0.959 | 0.899 |
| KICT | summer | 42 | 1.196 | 0.924 | 0.873 |
| KICT | autumn | 44 | 1.479 | 0.837 | 0.937 |
| KMEI | winter | 48 | 1.550 | 1.003 | 1.169 |
| KMEI | spring | 41 | 1.915 | 0.930 | 1.092 |
| KMEI | summer | 46 | 1.433 | 0.931 | 1.031 |
| KMEI | autumn | 43 | 1.353 | 0.886 | 1.075 |
| KOMA | winter | 45 | 1.643 | 0.996 | 1.264 |
| KOMA | spring | 47 | 1.687 | 1.000 | 1.035 |
| KOMA | summer | 44 | 1.196 | 0.798 | 0.813 |
| KOMA | autumn | 41 | 1.634 | 1.085 | 1.152 |
| KORD | winter | 48 | 1.391 | 0.805 | 0.884 |
| KORD | spring | 48 | 2.152 | 1.308 | 1.264 |
| KORD | summer | 46 | 1.429 | 0.712 | 0.729 |
| KORD | autumn | 47 | 1.117 | 0.798 | 0.794 |
| KPIT | winter | 48 | 1.229 | 0.818 | 0.856 |
| KPIT | spring | 47 | 1.590 | 1.043 | 1.057 |
| KPIT | summer | 47 | 1.486 | 0.764 | 0.728 |
| KPIT | autumn | 48 | 1.363 | 1.006 | 1.076 |
| KRNO | winter | 47 | 2.006 | 1.051 | 1.258 |
| KRNO | spring | 48 | 1.864 | 0.866 | 0.845 |
| KRNO | summer | 47 | 2.216 | 0.985 | 0.927 |
| KRNO | autumn | 48 | 1.969 | 0.977 | 1.030 |
| KSLC | winter | 40 | 1.945 | 1.462 | 1.817 |
| KSLC | spring | 40 | 1.451 | 0.758 | 0.856 |
| KSLC | summer | 47 | 1.758 | 0.924 | 1.021 |
| KSLC | autumn | 48 | 1.371 | 0.848 | 0.843 |
| KSMF | winter | 48 | 1.065 | 0.866 | 0.919 |
| KSMF | spring | 48 | 1.936 | 0.727 | 0.706 |
| KSMF | summer | 47 | 2.582 | 0.900 | 0.882 |
| KSMF | autumn | 47 | 1.916 | 0.818 | 0.790 |
| KTPA | winter | 45 | 1.572 | 0.764 | 0.800 |
| KTPA | spring | 46 | 1.425 | 0.736 | 0.756 |
| KTPA | summer | 47 | 2.000 | 0.798 | 0.799 |
| KTPA | autumn | 47 | 1.225 | 0.663 | 0.645 |

## Paired effects at six hours

Positive values indicate smaller model error relative to the named reference. Calendar weeks are resampled jointly across airports. Intervals describe sampling variability within this panel.

| Model | Reference | Paired cases | MAE gain | 95% interval |
|---|---|---:|---:|---|
| obs | nbm | 2185 | -0.630 | -0.694 to -0.566 |
| obs | ridge | 2185 | 0.809 | 0.700 to 0.924 |
| obs | local | 2185 | 0.087 | 0.044 to 0.131 |
| obs | no_mask | 2185 | 0.031 | -0.009 to 0.066 |
| corrected | nbm | 2185 | 0.052 | 0.033 to 0.071 |
| corrected | sensor_correction | 2185 | -0.002 | -0.008 to 0.004 |
| corrected | ridge_correction | 2185 | 0.030 | 0.013 to 0.046 |
| student | obs | 2185 | -0.186 | -0.244 to -0.131 |
| student_int8 | student | 2185 | 0.002 | -0.001 to 0.005 |
| corrected | shuffled_text | 2185 | 0.000 | -0.001 to 0.002 |
| corrected | null_text | 2185 | -0.000 | -0.008 to 0.007 |
| corrected | lamp | 2185 | 0.056 | 0.025 to 0.086 |
| obs | lamp | 2185 | -0.626 | -0.691 to -0.561 |
| nbm | lamp | 2185 | 0.004 | -0.028 to 0.037 |

## Probability of a large forecast miss

A large miss is an original NBM forecast at least 2°C from the thermometer. Brier scores measure the squared error of the event probability. Lower is better.

| Six-hour probability source | Cases | Brier |
|---|---:|---:|
| corrected | 2185 | 0.107 |
| climatology | 2185 | 0.112 |
| sensor_correction | 2185 | 0.108 |
| null_text | 2185 | 0.107 |
| shuffled_text | 2185 | 0.107 |
| disagreement | 2185 | 0.111 |

## Uncertainty at six hours

| Source | Matched | Fraction inside 80% interval | Mean width in °C | Mean pinball loss |
|---|---:|---:|---:|---:|
| obs | 2185 | 0.803 | 5.137 | 0.512 |
| corrected | 2185 | 0.811 | 3.063 | 0.300 |
| nbm | 2185 | 0.830 | 3.111 | 0.318 |

## Large changes and upstream gradients at six hours

| Subset | Matched | Observation transformer | Local-only ablation | Corrected NBM | Issued NBM |
|---|---:|---:|---:|---:|---:|
| top-decile observed change threshold from development | 223 | 2.506 | 2.358 | 0.944 | 0.990 |
| quiet target with upwind gradient | 349 | 1.560 | 1.669 | 0.861 | 0.957 |
| all other issues | 1836 | 1.621 | 1.704 | 0.943 | 0.986 |

[Every scored method and subgroup](metrics.csv) · [All scheduled predictions](predictions.csv.gz) · [Coverage and missing cases](coverage.csv) · [Reliability bins](reliability.csv) · [Timings and weight sizes](summary.json)

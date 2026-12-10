# The zeta function on the real axis

English · [简体中文](README.zh-CN.md) · [Deutsch](README.de.md)

I plotted ζ(s) and its first derivative to see how quickly they change near the pole at s = 1. The blue curve shows the function and the orange curve shows its derivative.

- [Full view](examples/zeta-main-s-1.02-to-10.png) covers 1.02 ≤ s ≤ 10. Both vertical axes are linear. At the left endpoint the derivative is about −2499.93.
- [Closer view](examples/zeta-zoom-s-1.1-to-5.png) covers 1.1 ≤ s ≤ 5. At s = 5 the derivative is about −0.02857. To make that value easier to read, I used a derivative axis that is linear for |y| ≤ 0.01 and logarithmic beyond it. The distance from −1 to −0.1 matches the distance from −0.1 to −0.01.

## Run the script

I used Python 3.9.6 with the package versions in `requirements.txt`. With those packages installed in the active Python environment, I run these commands from the repository directory.

```sh
python3 -B generate_zeta_plots.py
python3 -B -m unittest discover -s tests -v
```

The script saves two 3600 × 2400 PNGs in `outputs/` and replaces existing images with the same names. I use the `--output-dir` option to choose a different directory.

## How I draw the curves

I combine samples spaced evenly in s with samples spaced evenly in log(s − 1). I evaluate ζ(s) and ζ′(s) with mpmath at 50 decimal digits of working precision, then convert the values to floating point for drawing. The red dashed line marks the pole at s = 1. The green dashed lines mark the limiting values of 1 for the function and 0 for its derivative.

To change the zoom interval, I edit the bounds in `make_grid(1.1, 5.0)` in `draw_views`. For example, `make_grid(1.2, 4.0)` fits the same axes. The filename, subtitle and endpoint labels follow the samples. For other ranges I also adjust the axis limits, ticks and label positions as needed. Each panel must include its samples, the pole and its horizontal asymptote.

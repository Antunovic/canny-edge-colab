# Canny edges and Hough circles

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Antunovic/canny-edge-colab/blob/main/canny_edge_colab.ipynb)

Click **Open In Colab**, then choose **Runtime → Run all**. The setup cell downloads the scripts, sample photo, and sample video automatically. No files to upload.

The six steps cover color thresholding, a 3D brightness plot, Gaussian blur, Canny edges, Hough circles, and circle detection in a video.

- Move a slider to preview a change, then click **Apply** to save it. Rerun the next cell to use the new settings.
- Drag the brightness plots to rotate them. In the blur comparison, the two views rotate together.
- Click **Run video** when ready. It uses the most recently applied settings.

The Python scripts in `canny_edge/` still run with their original desktop controls when launched without `--widgets`.

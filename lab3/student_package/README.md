# Dataset directory

Place the course-provided `student_package` contents here before running the
experiments. The image data and CSV files are not committed to Git.

Expected structure:

```text
student_package/
├── classes.csv
├── sample_submission.csv
├── train.csv
├── train/
│   └── <image_id>.png
└── test/
    └── <image_id>.png
```

The dataset contains 378 labeled training images and 378 test images. Images
are 32×32 RGB PNG files and labels are integers from 0 to 9.

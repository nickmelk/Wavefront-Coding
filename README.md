# Wavefront Coding

A Python program for simulating image formation and Wiener restoration in conventional and wavefront-coded optical systems.

## Installation

Download the source code and install Python (version 3.10 or higher).

Open a terminal or command prompt, navigate to the downloaded source directory, and run:

```
python -m pip install -r requirements.txt
```

## Usage

Create the `otf` and `otf_filter` directories, each containing `real` and `imag` subdirectories. Prepare the OTF data and place the corresponding files in these directories.

Run the program:

```
python main.py
```

## Screenshots

![OTF](images/otf.png)
![System without filter](images/system.png)
![System with filter](images/system_filter.png)

## References

USAF 1951 [Image]. Figshare  
https://doi.org/10.6084/m9.figshare.7998134

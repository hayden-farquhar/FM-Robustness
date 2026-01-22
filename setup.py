"""
Setup script for Foundation Model Robustness Study

This allows the code to be installed as a package:
    pip install -e .
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="fm-robustness-cxr",
    version="1.0.0",
    author="Hayden Farquhar",
    author_email="[email]",
    description="Foundation model robustness to technical acquisition parameters in chest X-ray AI",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/[username]/fm-robustness-cxr",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Medical Science Apps.",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
    ],
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.21.0",
        "pandas>=1.3.0",
        "torch>=1.10.0",
        "torchvision>=0.11.0",
        "scikit-learn>=1.0.0",
        "matplotlib>=3.5.0",
        "seaborn>=0.11.0",
        "tqdm>=4.62.0",
        "Pillow>=9.0.0",
        "pydicom>=2.3.0",
    ],
    extras_require={
        "full": [
            "open_clip_torch>=2.20.0",
            "transformers>=4.25.0",
            "torchxrayvision>=1.2.0",
            "ftfy>=6.1.0",
        ],
    },
)

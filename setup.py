from pathlib import Path

from setuptools import find_packages, setup

README = Path("README.md").read_text(encoding="utf-8")

setup(
    name="sk_nbp",
    version="0.1.0",
    description="sklearn-style ensemble models with AutoGluon-inspired strategies",
    long_description=README,
    long_description_content_type="text/markdown",
    url="https://github.com/niebaopeng/sk_nbp",
    author="niebaopeng",
    author_email="niebaopeng@gmail.com",
    license="MIT",
    packages=find_packages(exclude=["tests", "tests.*"]),
    python_requires=">=3.8",
    install_requires=[
        "scikit-learn>=1.0.0",
        "numpy>=1.20.0",
        "pandas>=1.3.0",
    ],
    extras_require={
        "dev": [
            "pytest>=6.0",
            "pytest-cov",
            "black",
            "flake8",
        ],
        "preprocessing": [
            "category-encoders>=2.0.0",
        ],
        "bart": [
            "jax>=0.4.0",
            "equinox>=0.11.0",
            "bartz",
        ],
        "vision": [
            "ultralytics",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)

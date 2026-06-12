from setuptools import find_packages, setup

setup(
    name="sk_nbp",
    version="0.1.0",
    description="sklearn-style ensemble models with AutoGluon-inspired strategies",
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
    }
)
